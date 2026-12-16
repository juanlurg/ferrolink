//! Scoring candidate pairs with a trained model, streaming the matches to
//! disk, and grouping them into clusters.

use std::sync::Arc;
use std::sync::mpsc;

use anyhow::{Result, bail};
use arrow_array::{ArrayRef, Float64Array, Int8Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};

use crate::blocking::{BlockIndex, IndexCache, PairScan, PairVisitor};
use crate::compare::{Comparer, Gathered};
use crate::config::{LinkType, Model, describe_rule};
use crate::data::{Dataset, Ids, NULL};
use crate::log;
use crate::sink::Sink;

pub struct PredictOptions {
    /// Where to write scored pairs (`.parquet` or `.csv`); `None` skips it.
    pub output: Option<String>,
    /// Keep pairs with at least this match probability.
    pub threshold: f64,
    /// Where to write one row per record with its cluster id.
    pub clusters: Option<String>,
    /// Pairs at or above this probability are merged into a cluster.
    pub cluster_threshold: f64,
    /// Also write each comparison's level (`gamma_<column>`, Splink numbering).
    pub gammas: bool,
}

#[derive(Default)]
pub struct PredictStats {
    pub pairs_compared: u64,
    pub pairs_kept: u64,
    pub clusters: u64,
    pub records_in_multi_record_clusters: u64,
}

fn probability_to_weight(p: f64) -> f64 {
    if p <= 0.0 {
        f64::NEG_INFINITY
    } else if p >= 1.0 {
        f64::INFINITY
    } else {
        (p / (1.0 - p)).log2()
    }
}

/// Most comparisons a model can have for the lazy scoring path (it keeps the
/// levels of a pair on the stack).
const MAX_LAZY: usize = 32;

/// Match weights (log2 Bayes factors) looked up per comparison level, plus
/// term-frequency adjustments per distinct value.
struct Scorer {
    prior: f64,
    /// `weights[k][level]`; the null level weighs nothing.
    weights: Vec<Vec<f64>>,
    /// `tf[k][value id]`: extra weight for an exact match on that value.
    tf: Vec<Option<Vec<f32>>>,
    mults: Vec<u64>,
    /// Pairs whose weight cannot reach this are dropped without finishing
    /// their comparisons. Sits a little below the weight the caller keeps
    /// pairs at, so rounding can never drop a pair the full sum would keep.
    /// `None` turns lazy scoring off.
    cut: Option<f64>,
    /// `best_distinct[k]`: the most comparison `k` can weigh when both values
    /// are present and differ.
    best_distinct: Vec<f64>,
    /// `best_from[k][i]`: the most comparison `k` can weigh at level `i` or
    /// later (ignoring `exact` levels, which different values cannot hit).
    best_from: Vec<Vec<f64>>,
    /// Comparisons settled by integer compares alone, in order.
    cheap: Vec<usize>,
    /// Comparisons that may need a string metric, most decisive first.
    costly: Vec<usize>,
}

impl Scorer {
    fn new(ds: &Dataset, cmp: &Comparer, model: &Model, keep_weight: f32) -> Scorer {
        let mut weights: Vec<Vec<f64>> = Vec::new();
        let mut tf: Vec<Option<Vec<f32>>> = Vec::new();
        let mut mults = Vec::new();
        let mut mult = 1u64;
        for (k, (params, cfg)) in model.comparisons.iter().zip(&model.settings.comparisons).enumerate() {
            let mut w: Vec<f64> = params.levels.iter().map(|l| (l.m / l.u).log2()).collect();
            w.push(0.0);
            weights.push(w);
            mults.push(mult);
            mult *= cmp.radices[k];

            tf.push(cfg.term_frequency.then(|| {
                // An exact match on a value held by a share `f` of records is
                // evidence m/f rather than the column-wide average m/u.
                let col = &ds.columns[cmp.column(k)];
                let u_exact = params.levels[0].u;
                let floor = cfg.tf_minimum_u_value.unwrap_or(0.0);
                col.counts
                    .iter()
                    .map(|&c| {
                        let freq = (c as f64 / col.non_null as f64).max(floor);
                        (u_exact / freq).log2() as f32
                    })
                    .collect()
            }));
        }
        let prior = probability_to_weight(model.probability_two_random_records_match);

        // Lazy scoring needs finite numbers to reason about bounds.
        let finite = prior.is_finite()
            && weights.iter().flatten().all(|w: &f64| w.is_finite())
            && tf.iter().flatten().flatten().all(|t: &f32| t.is_finite())
            && keep_weight.is_finite()
            && weights.len() <= MAX_LAZY;
        let keep = keep_weight as f64;
        let cut = finite.then(|| keep - (1e-3 + keep.abs() * 1e-5));

        let mut best_from: Vec<Vec<f64>> = Vec::new();
        let mut best_distinct: Vec<f64> = Vec::new();
        for (w, cfg) in weights.iter().zip(&model.settings.comparisons) {
            let n = cfg.levels.len();
            // `w[n]` is "else"; `w[n + 1]` (null) plays no part here.
            let mut best = vec![f64::NEG_INFINITY; n + 1];
            let mut running = f64::NEG_INFINITY;
            for i in (0..=n).rev() {
                let reachable = i == n || cfg.levels[i] != crate::config::Level::Exact;
                if reachable {
                    running = running.max(w[i]);
                }
                best[i] = running;
            }
            best_distinct.push(best[0]);
            best_from.push(best);
        }
        let cheap: Vec<usize> = (0..weights.len()).filter(|&k| cmp.is_cheap(k)).collect();
        let mut costly: Vec<usize> = (0..weights.len()).filter(|&k| !cmp.is_cheap(k)).collect();
        // Settle first the comparison whose outcome moves the weight most: a
        // miss there is the likeliest to rule the pair out.
        let swing = |k: usize| best_distinct[k] - weights[k][weights[k].len() - 2];
        costly.sort_by(|&x, &y| swing(y).total_cmp(&swing(x)).then(x.cmp(&y)));
        Scorer { prior, weights, tf, mults, cut, best_distinct, best_from, cheap, costly }
    }

    /// Returns `(match weight, pattern)` for records `i` and `j` of a gathered block.
    #[inline(always)]
    fn score(&self, cmp: &Comparer, local: &Gathered, i: usize, j: usize) -> (f64, u64) {
        let mut weight = self.prior;
        let mut pattern = 0u64;
        for k in 0..self.weights.len() {
            let level = cmp.level_local(k, local, i, j);
            weight += self.weights[k][level as usize];
            pattern += level as u64 * self.mults[k];
            if level == 0 {
                if let Some(tf) = &self.tf[k] {
                    weight += tf[cmp.local_value(k, local, i) as usize] as f64;
                }
            }
        }
        (weight, pattern)
    }

    /// Like `score`, but `None` for a pair whose weight is certain to fall
    /// short of `cut`, found out with as few string comparisons as possible.
    ///
    /// The cheap part of every comparison (null? same value?) is done first.
    /// What is left open is then bounded from above by each comparison's best
    /// remaining level; a pair that cannot reach the cut even so is dropped,
    /// and each costly comparison is only resolved as far as needed to tell
    /// whether the pair can still make it. A pair that survives has every
    /// level resolved exactly and gets the same weight as `score` gives it.
    #[inline(always)]
    fn score_lazy(&self, cut: f64, cmp: &Comparer, local: &Gathered, i: usize, j: usize) -> Option<(f64, u64)> {
        const OPEN: u8 = u8::MAX;
        let n_cmp = self.weights.len();
        let mut levels = [0u8; MAX_LAZY];
        // Upper bound on the pair's weight given what is known so far.
        let mut bound = self.prior;
        for &k in &self.cheap {
            let level = cmp.level_local(k, local, i, j);
            levels[k] = level;
            bound += self.weights[k][level as usize];
            if level == 0 {
                if let Some(tf) = &self.tf[k] {
                    bound += tf[cmp.local_value(k, local, i) as usize] as f64;
                }
            }
        }
        let mut open = 0usize;
        for &k in &self.costly {
            let (a, b) = cmp.local_values(k, local, i, j);
            if a == NULL || b == NULL {
                levels[k] = self.weights[k].len() as u8 - 1;
            } else if a == b {
                levels[k] = 0;
                bound += self.weights[k][0];
                if let Some(tf) = &self.tf[k] {
                    bound += tf[a as usize] as f64;
                }
            } else {
                levels[k] = OPEN;
                bound += self.best_distinct[k];
                open += 1;
            }
        }
        if bound < cut {
            return None;
        }
        if open > 0 {
            for &k in &self.costly {
                if levels[k] != OPEN {
                    continue;
                }
                // What this comparison must contribute for the pair to make
                // the cut if every other open comparison does its best.
                let needed = cut - (bound - self.best_distinct[k]);
                let best_from = &self.best_from[k];
                let level = cmp.level_local_distinct(k, local, i, j, |level| best_from[level] < needed)?;
                levels[k] = level;
                bound += self.weights[k][level as usize] - self.best_distinct[k];
            }
        }
        // Everything is known: add up in the same order as `score` does, so
        // the result is bit-for-bit the same.
        let mut weight = self.prior;
        let mut pattern = 0u64;
        for k in 0..n_cmp {
            let level = levels[k];
            weight += self.weights[k][level as usize];
            pattern += level as u64 * self.mults[k];
            if level == 0 {
                if let Some(tf) = &self.tf[k] {
                    weight += tf[cmp.local_value(k, local, i) as usize] as f64;
                }
            }
        }
        Some((weight, pattern))
    }
}

/// One kept pair: record indices, match weight, comparison pattern.
type Scored = (u32, u32, f32, u64);

/// Per-task buffer of kept pairs, flushed to the writer in chunks.
struct Buffer {
    rows: Vec<Scored>,
    compared: u64,
    tx: mpsc::SyncSender<Vec<Scored>>,
}

impl Buffer {
    fn flush(&mut self) {
        if !self.rows.is_empty() {
            // The receiver only disappears if the writer failed; that error is reported there.
            let _ = self.tx.send(std::mem::take(&mut self.rows));
        }
    }
}

/// Scores every pair of a scan and buffers the ones worth keeping.
struct ScorePairs<'a> {
    cmp: &'a Comparer<'a>,
    scorer: &'a Scorer,
    keep_weight: f32,
    tx: &'a mpsc::SyncSender<Vec<Scored>>,
}

impl PairVisitor<Gathered> for ScorePairs<'_> {
    type State = Buffer;

    fn init(&self) -> Buffer {
        Buffer { rows: Vec::new(), compared: 0, tx: self.tx.clone() }
    }

    #[inline(always)]
    fn visit(&self, buf: &mut Buffer, local: &Gathered, i: usize, j: usize, a: u32, b: u32) {
        buf.compared += 1;
        let scored = match self.scorer.cut {
            Some(cut) => self.scorer.score_lazy(cut, self.cmp, local, i, j),
            None => Some(self.scorer.score(self.cmp, local, i, j)),
        };
        let Some((weight, pattern)) = scored else { return };
        if weight as f32 >= self.keep_weight {
            buf.rows.push((a, b, weight as f32, pattern));
            if buf.rows.len() >= 16_384 {
                buf.flush();
            }
        }
    }
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let grandparent = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = grandparent;
            x = grandparent;
        }
        x
    }

    /// The smaller record index becomes the root, so a cluster is named after
    /// its first record.
    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            self.parent[hi as usize] = lo;
        }
    }
}

fn id_field(name: &str, ids: &Ids) -> Field {
    let dtype = match ids {
        Ids::Int(_) => DataType::Int64,
        Ids::Str(_) => DataType::Utf8,
    };
    Field::new(name, dtype, false)
}

fn id_array(ids: &Ids, records: impl Iterator<Item = u32>) -> ArrayRef {
    match ids {
        Ids::Int(v) => Arc::new(Int64Array::from_iter_values(records.map(|r| v[r as usize]))),
        Ids::Str(a) => Arc::new(StringArray::from_iter_values(records.map(|r| a.get(r)))),
    }
}

pub fn predict(ds: &Dataset, model: &Model, opts: &PredictOptions, cache: &mut IndexCache) -> Result<PredictStats> {
    let settings = &model.settings;
    let cmp = Comparer::new(ds, settings)?;
    let write_weight = probability_to_weight(opts.threshold) as f32;
    let cluster_weight = probability_to_weight(opts.cluster_threshold) as f32;
    // Workers pass on every pair the writer or the clustering needs.
    let keep_weight = match (&opts.output, &opts.clusters) {
        (Some(_), Some(_)) => write_weight.min(cluster_weight),
        (None, Some(_)) => cluster_weight,
        _ => write_weight,
    };
    let mut scorer = Scorer::new(ds, &cmp, model, keep_weight);
    if scorer.prior.is_nan() || scorer.weights.iter().flatten().any(|w| w.is_nan()) {
        bail!("the model contains invalid probabilities");
    }
    if std::env::var_os("FERROLINK_NO_LAZY").is_some() {
        scorer.cut = None;
    }
    let with_sources = settings.link_type != LinkType::DedupeOnly && ds.source_names.len() > 1;

    let mut fields = vec![id_field("unique_id_l", &ds.ids), id_field("unique_id_r", &ds.ids)];
    if with_sources {
        fields.push(Field::new("source_dataset_l", DataType::Utf8, false));
        fields.push(Field::new("source_dataset_r", DataType::Utf8, false));
    }
    fields.push(Field::new("match_weight", DataType::Float64, false));
    fields.push(Field::new("match_probability", DataType::Float64, false));
    if opts.gammas {
        for c in &settings.comparisons {
            fields.push(Field::new(format!("gamma_{}", c.column), DataType::Int8, false));
        }
    }
    let schema = Arc::new(Schema::new(fields));

    let mut indexes: Vec<Arc<BlockIndex>> = Vec::new();
    for rule in &settings.blocking_rules {
        let index = cache.get(rule)?;
        let stats = index.stats(settings.max_block_size);
        log!(
            "blocking on [{}]: {} pairs, largest block {} records{}",
            describe_rule(rule),
            stats.pairs,
            stats.largest_block,
            if stats.skipped_blocks > 0 {
                format!(", {} oversized blocks skipped", stats.skipped_blocks)
            } else {
                String::new()
            }
        );
        indexes.push(index);
    }

    let mut sink = match &opts.output {
        Some(path) => Some(Sink::create(path, schema.clone())?),
        None => None,
    };
    let (tx, rx) = mpsc::sync_channel::<Vec<Scored>>(64);
    let mut stats = PredictStats::default();

    let (kept, uf) = std::thread::scope(|scope| -> Result<(u64, Option<UnionFind>)> {
        // A single writer thread turns kept pairs into output batches and
        // cluster merges while the worker threads keep comparing.
        let cmp_ref = &cmp;
        let schema = schema.clone();
        let writer = scope.spawn(move || -> Result<(u64, Option<UnionFind>)> {
            let mut uf = opts.clusters.as_ref().map(|_| UnionFind { parent: (0..ds.n as u32).collect() });
            let mut kept = 0u64;
            let mut levels = vec![0u8; cmp_ref.len()];
            for mut rows in rx {
                if let Some(uf) = &mut uf {
                    for &(a, b, w, _) in &rows {
                        if w >= cluster_weight {
                            uf.union(a, b);
                        }
                    }
                }
                rows.retain(|r| r.2 >= write_weight);
                kept += rows.len() as u64;
                let Some(sink) = &mut sink else { continue };
                if rows.is_empty() {
                    continue;
                }
                let mut columns: Vec<ArrayRef> =
                    vec![id_array(&ds.ids, rows.iter().map(|r| r.0)), id_array(&ds.ids, rows.iter().map(|r| r.1))];
                if with_sources {
                    for side in 0..2 {
                        columns.push(Arc::new(StringArray::from_iter_values(rows.iter().map(|r| {
                            let record = if side == 0 { r.0 } else { r.1 };
                            ds.source_names[ds.source[record as usize] as usize].as_str()
                        }))));
                    }
                }
                columns.push(Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.2 as f64))));
                columns.push(Arc::new(Float64Array::from_iter_values(
                    rows.iter().map(|r| 1.0 / (1.0 + (-(r.2 as f64)).exp2())),
                )));
                if opts.gammas {
                    let mut gammas: Vec<Vec<i8>> = vec![Vec::with_capacity(rows.len()); cmp_ref.len()];
                    for r in &rows {
                        cmp_ref.decode(r.3, &mut levels);
                        for (k, &level) in levels.iter().enumerate() {
                            // Splink numbering: -1 null, 0 else, higher is a closer match.
                            let n = cmp_ref.radices[k] as i8 - 2;
                            gammas[k].push(if level as i8 > n { -1 } else { n - level as i8 });
                        }
                    }
                    for g in gammas {
                        columns.push(Arc::new(Int8Array::from(g)));
                    }
                }
                sink.write(&RecordBatch::try_new(schema.clone(), columns)?)?;
            }
            if let Some(sink) = sink {
                sink.finish()?;
            }
            Ok((kept, uf))
        });

        for (i, index) in indexes.iter().enumerate() {
            let scan = PairScan {
                ds,
                index,
                earlier: &indexes[..i],
                link_type: settings.link_type,
                max_block: settings.max_block_size,
                sample: None,
            };
            let visitor = ScorePairs { cmp: &cmp, scorer: &scorer, keep_weight, tx: &tx };
            let last = scan.fold_with(&cmp, &visitor, |mut x, mut y| {
                y.flush();
                x.compared += y.compared;
                x
            });
            if let Some(mut last) = last {
                last.flush();
                stats.pairs_compared += last.compared;
            }
        }
        drop(tx);
        writer.join().expect("writer thread panicked")
    })?;
    stats.pairs_kept = kept;

    if let (Some(path), Some(mut uf)) = (&opts.clusters, uf) {
        let roots: Vec<u32> = (0..ds.n as u32).map(|r| uf.find(r)).collect();
        let mut sizes = vec![0u32; ds.n];
        for &r in &roots {
            sizes[r as usize] += 1;
        }
        stats.clusters = sizes.iter().filter(|&&s| s > 0).count() as u64;
        stats.records_in_multi_record_clusters = sizes.iter().filter(|&&s| s > 1).map(|&s| s as u64).sum();

        let schema = Arc::new(Schema::new(vec![id_field("unique_id", &ds.ids), id_field("cluster_id", &ds.ids)]));
        let mut sink = Sink::create(path, schema.clone())?;
        for start in (0..ds.n).step_by(1 << 20) {
            let end = (start + (1 << 20)).min(ds.n);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    id_array(&ds.ids, start as u32..end as u32),
                    id_array(&ds.ids, roots[start..end].iter().copied()),
                ],
            )?;
            sink.write(&batch)?;
        }
        sink.finish()?;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocking::{Gather, mix64};
    use crate::config::{ComparisonParams, LevelParams, Settings};

    /// Lazy scoring is an optimisation only: for every keep weight, every pair
    /// the full score keeps must come out with the same weight and pattern,
    /// and no other pair may be kept.
    #[test]
    fn lazy_scoring_keeps_exactly_the_same_pairs() {
        let mut seed = 11u64;
        let mut next = move |n: u64| {
            seed = mix64(seed);
            seed % n
        };
        let alphabet = ['a', 'b', 'c', 'd', 'e', '1', '2'];
        let word = |next: &mut dyn FnMut(u64) -> u64| -> Option<String> {
            (next(7) != 0).then(|| (0..1 + next(6)).map(|_| alphabet[next(7) as usize]).collect())
        };
        let names = ["a", "b", "c", "d"];
        let table: Vec<Vec<Option<String>>> = (0..260)
            .map(|_| {
                let w = word(&mut next);
                // Columns share values so exact agreement is common.
                vec![w.clone(), if next(2) == 0 { w.clone() } else { word(&mut next) }, word(&mut next), Some(format!("{}", next(40)))]
            })
            .collect();
        let ds = Dataset::from_table(&names, &table, &vec![0; table.len()]);
        let settings: Settings = serde_json::from_value(serde_json::json!({
            "blocking_rules": [["a"]],
            "comparisons": [
                {"column": "a", "term_frequency": true, "levels": ["exact", {"jaro_winkler": 0.9}, {"jaro_winkler": 0.7}]},
                {"column": "b", "levels": [{"levenshtein": 1}, {"levenshtein": 2}, {"jaro": 0.6}]},
                {"column": "c", "term_frequency": true, "levels": ["exact", {"damerau_levenshtein": 1}, {"levenshtein": 3}]},
                {"column": "d", "levels": ["exact", {"abs_diff": 3.0}]},
            ],
        }))
        .unwrap();
        let cmp = Comparer::new(&ds, &settings).unwrap();
        let everyone: Vec<u32> = (0..ds.n as u32).collect();
        let mut local = Gathered::default();
        cmp.gather(&everyone, &mut local);

        let (mut total_kept, mut total_dropped_early, mut both) = (0u64, 0u64, 0u32);
        for round in 0..12 {
            // Random parameters; weights need not fall with the level index.
            let comparisons = settings
                .comparisons
                .iter()
                .map(|c| ComparisonParams {
                    column: c.column.clone(),
                    levels: (0..=c.levels.len())
                        .map(|_| LevelParams {
                            label: String::new(),
                            m: (1 + next(1000)) as f64 / 1000.0,
                            u: (1 + next(1000)) as f64 / 1000.0,
                        })
                        .collect(),
                })
                .collect();
            let model = Model {
                probability_two_random_records_match: [1e-6, 1e-3, 0.3][round % 3],
                comparisons,
                settings: settings.clone(),
            };
            for keep in [-30.0f32, -8.0, -2.5, 0.0, 3.17, 9.0, 25.0] {
                let scorer = Scorer::new(&ds, &cmp, &model, keep);
                let cut = scorer.cut.expect("finite model");
                let (mut kept, mut dropped_early) = (0u64, 0u64);
                for i in 0..ds.n {
                    for j in i + 1..ds.n {
                        let (weight, pattern) = scorer.score(&cmp, &local, i, j);
                        let lazy = scorer.score_lazy(cut, &cmp, &local, i, j);
                        if weight as f32 >= keep {
                            kept += 1;
                            let (lazy_weight, lazy_pattern) = lazy.expect("a kept pair was dropped");
                            assert_eq!(lazy_weight.to_bits(), weight.to_bits());
                            assert_eq!(lazy_pattern, pattern);
                        } else if let Some((lazy_weight, lazy_pattern)) = lazy {
                            assert_eq!(lazy_weight.to_bits(), weight.to_bits());
                            assert_eq!(lazy_pattern, pattern);
                        } else {
                            dropped_early += 1;
                        }
                    }
                }
                total_kept += kept;
                total_dropped_early += dropped_early;
                both += (kept > 0 && dropped_early > 0) as u32;
            }
        }
        // Guard against a vacuous test.
        assert!(total_kept > 10_000 && total_dropped_early > 10_000, "{total_kept} kept, {total_dropped_early} dropped early");
        assert!(both >= 20, "only {both} cases both kept and dropped pairs");
    }

    /// Infinite weights (a level with m or u of zero) switch lazy scoring off.
    #[test]
    fn lazy_scoring_is_off_for_infinite_weights() {
        let ds = Dataset::from_values("v", &["a".to_string(), "b".to_string()]);
        let settings: Settings =
            serde_json::from_value(serde_json::json!({"blocking_rules": [["v"]], "comparisons": [{"column": "v", "levels": ["exact"]}]}))
                .unwrap();
        let cmp = Comparer::new(&ds, &settings).unwrap();
        let level = |m: f64, u: f64| LevelParams { label: String::new(), m, u };
        let model = |m: f64| Model {
            probability_two_random_records_match: 0.01,
            comparisons: vec![ComparisonParams { column: "v".into(), levels: vec![level(m, 0.1), level(0.1, 0.9)] }],
            settings: settings.clone(),
        };
        assert!(Scorer::new(&ds, &cmp, &model(0.9), 0.0).cut.is_some());
        assert!(Scorer::new(&ds, &cmp, &model(0.0), 0.0).cut.is_none());
        assert!(Scorer::new(&ds, &cmp, &model(0.9), f32::NEG_INFINITY).cut.is_none());
    }
}

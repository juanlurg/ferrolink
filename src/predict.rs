//! Scoring candidate pairs with a trained model, streaming the matches to
//! disk, and grouping them into clusters.

use std::sync::Arc;
use std::sync::mpsc;

use anyhow::{Result, bail};
use arrow_array::{ArrayRef, Float64Array, Int8Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::blocking::{BlockIndex, IndexCache, PairScan, PairVisitor};
use crate::compare::{Comparer, Gathered};
use crate::config::{LinkType, Model, describe_rule};
use crate::data::{Dataset, Ids, NULL};
use crate::log;
use crate::sink::{ROW_GROUP_ROWS, Sink};

pub struct PredictOptions {
    /// Where to write scored pairs (`.parquet` or `.csv`); `None` skips it.
    pub output: Option<String>,
    /// Keep pairs with at least this match probability.
    pub threshold: f64,
    /// Where to write one row per record with its cluster id.
    pub clusters: Option<String>,
    /// Pairs at or above this probability are merged into a cluster.
    pub cluster_threshold: f64,
    /// Also write each comparison's level (`gamma_<name>`, Splink numbering).
    pub gammas: bool,
    /// Size-aware linking: a pair merges two groups A and B only if its match
    /// weight reaches the cluster threshold's weight plus this many bits
    /// times log2(|A| * |B|) (the number of record pairs the merge asserts).
    /// 0 is plain connected components.
    pub size_penalty: f64,
}

#[derive(Default)]
pub struct PredictStats {
    pub pairs_compared: u64,
    pub pairs_kept: u64,
    pub clusters: u64,
    pub records_in_multi_record_clusters: u64,
    /// Size-aware linking only: links at or above the cluster threshold, and
    /// how many of them were too weak for the groups they would have joined.
    pub cluster_links: Option<(u64, u64)>,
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

/// Rows with fewer pairs than this skip the signature sweep of `score_row`.
const SWEEP_MIN: usize = 8;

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
    tf: Vec<Option<Vec<f64>>>,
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
    /// `exact_only[k]`: two different values can only land on "else".
    exact_only: Vec<bool>,
    /// Comparisons whose level is open when the values differ: those with
    /// numeric levels first (they are cheap to settle), then the ones that
    /// may need a string metric, most decisive first.
    open: Vec<usize>,
    /// `sweepable[k]`: signatures can rule out every level of comparison `k`.
    sweepable: Vec<bool>,
}

impl Scorer {
    fn new(ds: &Dataset, cmp: &Comparer, model: &Model, keep_weight: f64) -> Scorer {
        let mut weights: Vec<Vec<f64>> = Vec::new();
        let mut tf: Vec<Option<Vec<f64>>> = Vec::new();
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
                let scale = cfg.tf_adjustment_weight.unwrap_or(1.0);
                col.counts
                    .iter()
                    .map(|&c| {
                        let freq = (c as f64 / col.non_null as f64).max(floor);
                        scale * (u_exact / freq).log2()
                    })
                    .collect()
            }));
        }
        let prior = probability_to_weight(model.probability_two_random_records_match);

        // Lazy scoring needs finite numbers to reason about bounds.
        let finite = prior.is_finite()
            && weights.iter().flatten().all(|w: &f64| w.is_finite())
            && tf.iter().flatten().flatten().all(|t: &f64| t.is_finite())
            && keep_weight.is_finite()
            && weights.len() <= MAX_LAZY;
        let cut = finite.then(|| keep_weight - (1e-3 + keep_weight.abs() * 1e-5));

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
        let exact_only: Vec<bool> = (0..weights.len()).map(|k| cmp.is_exact_only(k)).collect();
        let mut open: Vec<usize> = (0..weights.len()).filter(|&k| !exact_only[k]).collect();
        // Settle first the comparison whose outcome moves the weight most: a
        // miss there is the likeliest to rule the pair out.
        let swing = |k: usize| best_distinct[k] - weights[k][weights[k].len() - 2];
        open.sort_by(|&x, &y| {
            (cmp.is_cheap(y).cmp(&cmp.is_cheap(x))).then(swing(y).total_cmp(&swing(x))).then(x.cmp(&y))
        });
        let sweepable = (0..weights.len()).map(|k| !exact_only[k] && cmp.can_rule_out(k)).collect();
        Scorer { prior, weights, tf, mults, cut, best_distinct, best_from, exact_only, open, sweepable }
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
                    weight += tf[cmp.local_value(k, local, i) as usize];
                }
            }
        }
        (weight, pattern)
    }

    /// Scores gathered record `i` against every record after it and before `end`,
    /// pushing the pairs that reach `keep_weight` to `buf`. Pairs whose weight
    /// is certain to fall short of `cut` are dropped with as few string
    /// comparisons as possible:
    ///
    /// 1. One sweep per comparison adds up an upper bound on each pair's
    ///    weight from integer compares alone: the true weight where the
    ///    values are equal or missing, the best level still possible where
    ///    they differ.
    /// 2. For pairs whose bound still reaches the cut, one more sweep per
    ///    open comparison, most decisive first, lowers the bound wherever
    ///    the signatures prove the values are too different for any level.
    /// 3. The few pairs left have their remaining open comparisons resolved
    ///    one by one, each only as far as needed to tell whether the pair can
    ///    still make it.
    ///
    /// A pair that survives has every level resolved exactly and gets the
    /// same weight as `score` gives it.
    #[inline(always)]
    fn score_row(
        &self,
        cut: f64,
        keep_weight: f64,
        cmp: &Comparer,
        local: &Gathered,
        records: &[u32],
        i: usize,
        end: usize,
        skip: Option<&[u8]>,
        buf: &mut Buffer,
    ) {
        let candidates = end - i - 1;
        let n_cmp = self.weights.len();
        let bounds = &mut buf.bounds;
        bounds.clear();
        bounds.resize(candidates, self.prior);
        for k in 0..n_cmp {
            let a = cmp.local_value(k, local, i);
            if a == NULL {
                continue;
            }
            let mut same = self.weights[k][0];
            if let Some(tf) = &self.tf[k] {
                same += tf[a as usize];
            }
            cmp.add_weights_row(k, local, i, end, same, self.best_distinct[k], bounds);
        }
        let known = &mut buf.known;
        known.clear();
        known.resize(candidates, 0);
        for &k in &self.open {
            // Short rows are quicker pair by pair.
            if candidates >= SWEEP_MIN && self.sweepable[k] && cmp.local_value(k, local, i) != NULL {
                let n = self.weights[k].len() - 2;
                let delta = self.weights[k][n] - self.best_distinct[k];
                cmp.rule_out_row(k, local, i, end, cut, delta, 1 << k, bounds, known);
            }
        }
        for t in 0..candidates {
            if skip.is_some_and(|s| s[t] != 0) {
                continue;
            }
            buf.compared += 1;
            let bound = buf.bounds[t];
            if bound < cut {
                continue;
            }
            let j = i + 1 + t;
            let Some((weight, pattern)) = self.resolve(cut, bound, buf.known[t], cmp, local, i, j) else { continue };
            if weight >= keep_weight {
                buf.rows.push((records[i], records[j], weight, pattern));
                if buf.rows.len() >= 16_384 {
                    buf.flush();
                }
            }
        }
    }

    /// Last step of `score_row` for one pair: `bound` is the upper bound on
    /// its weight from the sweeps, and bit `k` of `known_else` is set where
    /// they found comparison `k` to be "else".
    #[inline(always)]
    fn resolve(
        &self,
        cut: f64,
        mut bound: f64,
        known_else: u32,
        cmp: &Comparer,
        local: &Gathered,
        i: usize,
        j: usize,
    ) -> Option<(f64, u64)> {
        let mut levels = [0u8; MAX_LAZY];
        for &k in &self.open {
            if known_else >> k & 1 != 0 {
                levels[k] = self.weights[k].len() as u8 - 2;
                continue;
            }
            let (a, b) = cmp.local_values(k, local, i, j);
            if a == NULL || b == NULL || a == b {
                continue;
            }
            // What this comparison must contribute for the pair to make the
            // cut if every other open comparison does its best.
            let needed = cut - (bound - self.best_distinct[k]);
            let best_from = &self.best_from[k];
            let level = cmp.level_local_distinct(k, local, i, j, |level| best_from[level] < needed)?;
            levels[k] = level;
            bound += self.weights[k][level as usize] - self.best_distinct[k];
        }
        // Everything is known: add up in the same order as `score` does, so
        // the result is bit-for-bit the same.
        let mut weight = self.prior;
        let mut pattern = 0u64;
        for k in 0..self.weights.len() {
            let (a, b) = cmp.local_values(k, local, i, j);
            let n = self.weights[k].len() as u8 - 2;
            let level = if a == NULL || b == NULL {
                n + 1
            } else if a == b {
                0
            } else if self.exact_only[k] {
                n
            } else {
                levels[k]
            };
            weight += self.weights[k][level as usize];
            pattern += level as u64 * self.mults[k];
            if level == 0 {
                if let Some(tf) = &self.tf[k] {
                    weight += tf[a as usize];
                }
            }
        }
        Some((weight, pattern))
    }

    /// Like `score`, but `None` for a pair whose weight is certain to fall
    /// short of `cut`. Slow reference for `score_row`, pair by pair.
    #[cfg(test)]
    fn score_lazy(&self, cut: f64, cmp: &Comparer, local: &Gathered, i: usize, j: usize) -> Option<(f64, u64)> {
        let mut bound = self.prior;
        for k in 0..self.weights.len() {
            let (a, b) = cmp.local_values(k, local, i, j);
            if a == NULL || b == NULL {
                continue;
            }
            bound += if a == b {
                self.weights[k][0] + self.tf[k].as_ref().map_or(0.0, |tf| tf[a as usize])
            } else {
                self.best_distinct[k]
            };
        }
        if bound < cut {
            return None;
        }
        self.resolve(cut, bound, 0, cmp, local, i, j)
    }
}

/// One kept pair: record indices, match weight, comparison pattern.
type Scored = (u32, u32, f64, u64);

/// Per-task buffer of kept pairs, flushed to the writer in chunks.
struct Buffer {
    rows: Vec<Scored>,
    compared: u64,
    tx: mpsc::SyncSender<Vec<Scored>>,
    /// Upper bounds on the weights of the row being scored.
    bounds: Vec<f64>,
    /// Per pair of the row: bit `k` set when comparison `k` is known to be "else".
    known: Vec<u32>,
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
    keep_weight: f64,
    tx: &'a mpsc::SyncSender<Vec<Scored>>,
}

impl PairVisitor<Gathered> for ScorePairs<'_> {
    type State = Buffer;

    fn init(&self) -> Buffer {
        Buffer { rows: Vec::new(), compared: 0, tx: self.tx.clone(), bounds: Vec::new(), known: Vec::new() }
    }

    #[inline(always)]
    fn visit_row(&self, buf: &mut Buffer, local: &Gathered, records: &[u32], i: usize, end: usize, skip: Option<&[u8]>) {
        if let Some(cut) = self.scorer.cut {
            return self.scorer.score_row(cut, self.keep_weight, self.cmp, local, records, i, end, skip, buf);
        }
        for j in i + 1..end {
            if skip.is_some_and(|s| s[j - i - 1] != 0) {
                continue;
            }
            buf.compared += 1;
            let (weight, pattern) = self.scorer.score(self.cmp, local, i, j);
            if weight >= self.keep_weight {
                buf.rows.push((records[i], records[j], weight, pattern));
                if buf.rows.len() >= 16_384 {
                    buf.flush();
                }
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

/// A scored pair at or above the cluster threshold.
type Link = (u32, u32, f64);

/// Size-aware linking: `links` are applied strongest first, and a link
/// between two groups A and B is accepted only if its weight is at least
/// `cluster_weight + penalty * log2(|A| * |B|)`, so the more record pairs a
/// merge would assert, the stronger the link has to be and one borderline
/// pair cannot chain two established groups together. Returns the groups and
/// the number of links refused. With `penalty` 0 every link is accepted: the
/// groups are the connected components.
fn link_by_size(n: usize, links: &mut [Link], cluster_weight: f64, penalty: f64) -> (UnionFind, u64) {
    // Ties in weight go by record pair, so the result does not depend on the
    // order the worker threads delivered the links in.
    links.par_sort_unstable_by(|x, y| y.2.total_cmp(&x.2).then((x.0, x.1).cmp(&(y.0, y.1))));
    let mut uf = UnionFind { parent: (0..n as u32).collect() };
    let mut size = vec![1u32; n];
    let mut refused = 0u64;
    for &(a, b, weight) in links.iter() {
        let (ra, rb) = (uf.find(a), uf.find(b));
        if ra == rb {
            continue;
        }
        let asserted = size[ra as usize] as f64 * size[rb as usize] as f64;
        if weight >= cluster_weight + penalty * asserted.log2() {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            uf.parent[hi as usize] = lo;
            size[lo as usize] += size[hi as usize];
        } else {
            refused += 1;
        }
    }
    (uf, refused)
}

/// True when some unique id occurs on more than one record.
fn ids_repeat(ids: &Ids) -> bool {
    match ids {
        Ids::Int(v) => {
            let mut sorted = v.clone();
            sorted.par_sort_unstable();
            sorted.windows(2).any(|w| w[0] == w[1])
        }
        Ids::Str(a) => {
            let mut sorted: Vec<&str> = a.iter().collect();
            sorted.par_sort_unstable();
            sorted.windows(2).any(|w| w[0] == w[1])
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

/// Which record of a kept pair is written as `_l`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftRecord {
    /// The record that comes first in the input (native settings).
    FirstInInput,
    /// Splink, `dedupe_only`: the record with the smaller unique id, compared
    /// in the id column's own type.
    SmallerId,
    /// Splink, `link_only` with two sources: the record of the source whose
    /// name sorts first.
    SmallerSource,
    /// Splink, other links: the smaller `source || '-__-' || id`, as text.
    SmallerKey,
}

impl LeftRecord {
    /// With `raw_values` the output is meant to equal Splink's, row for row,
    /// so pairs are oriented by Splink's rule. The scan yields each pair in
    /// input order, which is Splink's order only when ids ascend with it.
    fn of(ds: &Dataset, settings: &crate::config::Settings) -> LeftRecord {
        if !settings.raw_values {
            return LeftRecord::FirstInInput;
        }
        match settings.link_type {
            LinkType::DedupeOnly => LeftRecord::SmallerId,
            LinkType::LinkOnly if ds.source_names.len() == 2 && ds.source_names[0] != ds.source_names[1] => {
                LeftRecord::SmallerSource
            }
            _ => LeftRecord::SmallerKey,
        }
    }

    /// True when the pair `(a, b)` must be written as `(b, a)`.
    fn swaps(self, ds: &Dataset, a: u32, b: u32) -> bool {
        use std::cmp::Ordering::Greater;
        let source = |r: u32| ds.source_names[ds.source[r as usize] as usize].as_bytes();
        match self {
            LeftRecord::FirstInInput => false,
            LeftRecord::SmallerId => match &ds.ids {
                Ids::Int(v) => v[a as usize] > v[b as usize],
                Ids::Str(ids) => ids.get(a) > ids.get(b),
            },
            LeftRecord::SmallerSource => source(a) > source(b),
            LeftRecord::SmallerKey => {
                let (mut buf_a, mut buf_b) = ([0u8; 20], [0u8; 20]);
                let (id_a, id_b) = (id_text(&ds.ids, a, &mut buf_a), id_text(&ds.ids, b, &mut buf_b));
                let (sa, sb) = (source(a), source(b));
                let ordering = if sa == sb {
                    id_a.cmp(id_b)
                } else {
                    sa.iter().chain(b"-__-").chain(id_a).cmp(sb.iter().chain(b"-__-").chain(id_b))
                };
                ordering == Greater
            }
        }
    }
}

/// The unique id of `record` as the text SQL's `concat` gives it.
fn id_text<'a>(ids: &'a Ids, record: u32, buf: &'a mut [u8; 20]) -> &'a [u8] {
    match ids {
        Ids::Str(ids) => ids.get(record).as_bytes(),
        Ids::Int(v) => {
            use std::io::Write;
            let mut rest = &mut buf[..];
            // An i64 has at most 20 characters, sign included.
            write!(rest, "{}", v[record as usize]).expect("an i64 fits in 20 bytes");
            let written = 20 - rest.len();
            &buf[..written]
        }
    }
}

pub fn predict(ds: &Dataset, model: &Model, opts: &PredictOptions, cache: &mut IndexCache) -> Result<PredictStats> {
    let settings = &model.settings;
    let cmp = cache.comparer(settings)?;
    let cmp = &*cmp;
    let write_weight = probability_to_weight(opts.threshold);
    let cluster_weight = probability_to_weight(opts.cluster_threshold);
    // Workers pass on every pair the writer or the clustering needs.
    let keep_weight = match (&opts.output, &opts.clusters) {
        (Some(_), Some(_)) => write_weight.min(cluster_weight),
        (None, Some(_)) => cluster_weight,
        _ => write_weight,
    };
    let span = crate::timing::span("predict.scorer");
    let mut scorer = Scorer::new(ds, cmp, model, keep_weight);
    drop(span);
    if scorer.prior.is_nan() || scorer.weights.iter().flatten().any(|w| w.is_nan()) {
        bail!("the model contains invalid probabilities");
    }
    if std::env::var_os("FERROLINK_NO_LAZY").is_some() {
        scorer.cut = None;
    }
    let with_sources = settings.link_type != LinkType::DedupeOnly && ds.source_names.len() > 1;
    let left_record = LeftRecord::of(ds, settings);

    let mut fields = vec![id_field("unique_id_l", &ds.ids), id_field("unique_id_r", &ds.ids)];
    if with_sources {
        fields.push(Field::new("source_dataset_l", DataType::Utf8, false));
        fields.push(Field::new("source_dataset_r", DataType::Utf8, false));
    }
    fields.push(Field::new("match_weight", DataType::Float64, false));
    fields.push(Field::new("match_probability", DataType::Float64, false));
    if opts.gammas {
        // Two comparisons of one column must not share a column name.
        for name in settings.output_names() {
            fields.push(Field::new(format!("gamma_{name}"), DataType::Int8, false));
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

    // Size-aware linking needs every link before it merges anything; plain
    // connected components are merged as the pairs arrive.
    let collect_links = opts.size_penalty > 0.0 && opts.clusters.is_some();
    let (kept, uf, mut links) = std::thread::scope(|scope| -> Result<(u64, Option<UnionFind>, Vec<Link>)> {
        // A single writer thread turns kept pairs into output batches and
        // cluster merges while the worker threads keep comparing.
        let cmp_ref = cmp;
        let schema = schema.clone();
        let writer = scope.spawn(move || -> Result<(u64, Option<UnionFind>, Vec<Link>)> {
            let mut uf = opts.clusters.as_ref().map(|_| UnionFind { parent: (0..ds.n as u32).collect() });
            let mut links: Vec<Link> = Vec::new();
            let mut kept = 0u64;
            let mut levels = vec![0u8; cmp_ref.len()];
            let thread_cpu = crate::timing::thread_cpu_seconds;
            let (mut t_union, mut t_batch, mut t_write) = (0.0, 0.0, 0.0);
            let cpu_start = thread_cpu();
            for mut rows in rx {
                let t0 = thread_cpu();
                if collect_links {
                    links.extend(rows.iter().filter(|r| r.2 >= cluster_weight).map(|&(a, b, w, _)| (a, b, w)));
                } else if let Some(uf) = &mut uf {
                    for &(a, b, w, _) in &rows {
                        if w >= cluster_weight {
                            uf.union(a, b);
                        }
                    }
                }
                t_union += thread_cpu() - t0;
                let t0 = thread_cpu();
                rows.retain(|r| r.2 >= write_weight);
                kept += rows.len() as u64;
                let Some(sink) = &mut sink else { continue };
                if rows.is_empty() {
                    continue;
                }
                // Every comparison is symmetric, so orienting a pair only
                // makes its two ids (and sources) trade places.
                let mut columns: Vec<ArrayRef> = match (left_record, &ds.ids) {
                    // The common Splink case in one pass over the ids: the smaller on the left.
                    (LeftRecord::SmallerId, Ids::Int(v)) => {
                        let (mut left, mut right) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
                        for r in &rows {
                            let (a, b) = (v[r.0 as usize], v[r.1 as usize]);
                            left.push(a.min(b));
                            right.push(a.max(b));
                        }
                        vec![Arc::new(Int64Array::from(left)), Arc::new(Int64Array::from(right))]
                    }
                    _ => {
                        if left_record != LeftRecord::FirstInInput {
                            for r in &mut rows {
                                if left_record.swaps(ds, r.0, r.1) {
                                    std::mem::swap(&mut r.0, &mut r.1);
                                }
                            }
                        }
                        vec![id_array(&ds.ids, rows.iter().map(|r| r.0)), id_array(&ds.ids, rows.iter().map(|r| r.1))]
                    }
                };
                if with_sources {
                    for side in 0..2 {
                        columns.push(Arc::new(StringArray::from_iter_values(rows.iter().map(|r| {
                            let record = if side == 0 { r.0 } else { r.1 };
                            ds.source_names[ds.source[record as usize] as usize].as_str()
                        }))));
                    }
                }
                columns.push(Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.2))));
                columns.push(Arc::new(Float64Array::from_iter_values(
                    rows.iter().map(|r| 1.0 / (1.0 + (-r.2).exp2())),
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
                let batch = RecordBatch::try_new(schema.clone(), columns)?;
                t_batch += thread_cpu() - t0;
                let t0 = thread_cpu();
                sink.write(&batch)?;
                t_write += thread_cpu() - t0;
            }
            let t0 = thread_cpu();
            if let Some(sink) = sink {
                sink.finish()?;
            }
            crate::timing::add("predict.writer_thread.union", 0.0, t_union);
            crate::timing::add("predict.writer_thread.batch", 0.0, t_batch);
            crate::timing::add("predict.writer_thread.encode", 0.0, t_write);
            crate::timing::add("predict.writer_thread.finish", 0.0, thread_cpu() - t0);
            crate::timing::add("predict.writer_thread.total", 0.0, thread_cpu() - cpu_start);
            Ok((kept, uf, links))
        });

        let span = crate::timing::span("predict.scan");
        for (i, index) in indexes.iter().enumerate() {
            let scan = PairScan {
                ds,
                index,
                earlier: &indexes[..i],
                link_type: settings.link_type,
                max_block: settings.max_block_size,
                sample: None,
            };
            let visitor = ScorePairs { cmp, scorer: &scorer, keep_weight, tx: &tx };
            let last = {
                scan.fold_with(cmp, &visitor, |mut x, mut y| {
                    y.flush();
                    x.compared += y.compared;
                    x
                })
            };
            if let Some(mut last) = last {
                last.flush();
                stats.pairs_compared += last.compared;
            }
        }
        drop(tx);
        drop(span);
        let _span = crate::timing::span("predict.writer_drain");
        writer.join().expect("writer thread panicked")
    })?;
    stats.pairs_kept = kept;

    if let (Some(path), Some(mut uf)) = (&opts.clusters, uf) {
        if collect_links {
            let _span = crate::timing::span("predict.cluster_links");
            let (linked, refused) = link_by_size(ds.n, &mut links, cluster_weight, opts.size_penalty);
            log!(
                "size-aware linking: {} links at or above the cluster threshold, {refused} too weak for the groups they would join",
                links.len()
            );
            stats.cluster_links = Some((links.len() as u64, refused));
            uf = linked;
        }
        drop(links);
        let span = crate::timing::span("predict.cluster_roots");
        // A record's parent never has a larger index, so one forward pass
        // resolves every root.
        let mut roots = uf.parent;
        for r in 0..ds.n {
            let parent = roots[r] as usize;
            if parent != r {
                roots[r] = roots[parent];
            }
        }
        let mut sizes = vec![0u32; ds.n];
        for &r in &roots {
            sizes[r as usize] += 1;
        }
        stats.clusters = sizes.par_iter().filter(|&&s| s > 0).count() as u64;
        stats.records_in_multi_record_clusters = sizes.par_iter().filter(|&&s| s > 1).map(|&s| s as u64).sum();
        drop(sizes);

        drop(span);
        let _span = crate::timing::span("predict.cluster_write");
        // When records are linked across sources, an id only identifies a
        // record together with its source; and if the sources reuse each
        // other's ids, a cluster is named after its first record's source
        // and id (as Splink does), since the id alone would be ambiguous.
        let qualified_ids = with_sources && ids_repeat(&ds.ids);
        let source_name = |record: u32| ds.source_names[ds.source[record as usize] as usize].as_str();
        let mut fields = vec![id_field("unique_id", &ds.ids)];
        if with_sources {
            fields.push(Field::new("source_dataset", DataType::Utf8, false));
        }
        fields.push(if qualified_ids { Field::new("cluster_id", DataType::Utf8, false) } else { id_field("cluster_id", &ds.ids) });
        let schema = Arc::new(Schema::new(fields));
        let mut sink = Sink::create(path, schema.clone())?;
        sink.write_groups(ds.n.div_ceil(ROW_GROUP_ROWS), |group| {
            let start = group * ROW_GROUP_ROWS;
            let end = (start + ROW_GROUP_ROWS).min(ds.n);
            let mut columns = vec![id_array(&ds.ids, start as u32..end as u32)];
            if with_sources {
                columns.push(Arc::new(StringArray::from_iter_values((start as u32..end as u32).map(source_name))));
            }
            columns.push(if qualified_ids {
                Arc::new(StringArray::from_iter_values(roots[start..end].iter().map(|&root| {
                    let id = match &ds.ids {
                        Ids::Int(v) => v[root as usize].to_string(),
                        Ids::Str(a) => a.get(root).to_string(),
                    };
                    format!("{}-__-{id}", source_name(root))
                })))
            } else {
                id_array(&ds.ids, roots[start..end].iter().copied())
            });
            Ok(RecordBatch::try_new(schema.clone(), columns)?)
        })?;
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
        let names = ["a", "b", "c", "d", "e"];
        // Dates and things that are not dates, for a comparison that reads
        // the latter as missing.
        let dates = ["1990-01-01", "1990-01-20", "1990-02-30", "nope", "1990-03-01", "1990-1-1", "1991-01-01x"];
        let table: Vec<Vec<Option<String>>> = (0..260)
            .map(|_| {
                let w = word(&mut next);
                // Columns share values so exact agreement is common.
                vec![
                    w.clone(),
                    if next(2) == 0 { w.clone() } else { word(&mut next) },
                    word(&mut next),
                    Some(format!("{}", next(40))),
                    (next(9) != 0).then(|| dates[next(dates.len() as u64) as usize].to_string()),
                ]
            })
            .collect();
        let ds = Dataset::from_table(&names, &table, &vec![0; table.len()]);
        let settings: Settings = serde_json::from_value(serde_json::json!({
            "blocking_rules": [["a"]],
            "comparisons": [
                {"column": "a", "term_frequency": true, "tf_adjustment_weight": -1.5, "levels": ["exact", {"jaro_winkler": 0.9}, {"jaro_winkler": 0.7}]},
                {"column": "b", "levels": [{"levenshtein": 1}, {"levenshtein": 2}, {"jaro": 0.6}]},
                {"column": "c", "term_frequency": true, "levels": ["exact", {"damerau_levenshtein": 1}, {"levenshtein": 3}]},
                {"column": "d", "levels": ["exact", {"abs_diff": 3.0}]},
                {"column": "e", "strict_dates": true, "invalid_dates_as_null": true, "term_frequency": true, "tf_adjustment_weight": 0.5,
                 "levels": ["exact", {"days_within": 30}]},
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
            for keep in [-30.0f64, -8.0, -2.5, 0.0, 3.17, 9.0, 25.0] {
                let scorer = Scorer::new(&ds, &cmp, &model, keep);
                let cut = scorer.cut.expect("finite model");
                let (tx, rx) = mpsc::sync_channel(1024);
                let mut buf = Buffer { rows: Vec::new(), compared: 0, tx, bounds: Vec::new(), known: Vec::new() };
                let (mut kept, mut dropped_early) = (0u64, 0u64);
                for i in 0..ds.n {
                    // Every third row also leaves some pairs out, as a scan does
                    // for pairs an earlier rule produced.
                    let skip: Option<Vec<u8>> =
                        (i % 3 == 0).then(|| (i + 1..ds.n).map(|j| (mix64((i * 1000 + j) as u64) % 4 == 0) as u8).collect());
                    let before = buf.compared;
                    scorer.score_row(cut, keep, &cmp, &local, &everyone, i, ds.n, skip.as_deref(), &mut buf);
                    buf.flush();
                    let mut got: Vec<Scored> = rx.try_iter().flatten().collect();
                    got.sort_by_key(|r| r.1);
                    let mut expected: Vec<Scored> = Vec::new();
                    let mut compared = 0;
                    for j in i + 1..ds.n {
                        if skip.as_ref().is_some_and(|s| s[j - i - 1] != 0) {
                            continue;
                        }
                        compared += 1;
                        let (weight, pattern) = scorer.score(&cmp, &local, i, j);
                        let lazy = scorer.score_lazy(cut, &cmp, &local, i, j);
                        if weight >= keep {
                            expected.push((i as u32, j as u32, weight, pattern));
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
                    assert_eq!(buf.compared - before, compared);
                    assert_eq!(got.len(), expected.len(), "row {i} keep {keep}");
                    for (g, e) in got.iter().zip(&expected) {
                        assert_eq!((g.0, g.1, g.2.to_bits(), g.3), (e.0, e.1, e.2.to_bits(), e.3));
                    }
                    kept += expected.len() as u64;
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
        assert!(Scorer::new(&ds, &cmp, &model(0.9), f64::NEG_INFINITY).cut.is_none());
    }

    /// The groups as sorted lists of members, sorted.
    fn groups(mut uf: UnionFind) -> Vec<Vec<u32>> {
        let n = uf.parent.len() as u32;
        let mut by_root: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
        for r in 0..n {
            by_root.entry(uf.find(r)).or_default().push(r);
        }
        by_root.into_values().collect()
    }

    #[test]
    fn size_aware_linking_refuses_weak_bridges() {
        // Two tight triangles {0,1,2} and {3,4,5} joined by one borderline
        // pair (2,3); record 6 hangs off record 5 by a moderate link.
        let links: Vec<Link> = vec![
            (0, 1, 20.0),
            (1, 2, 18.0),
            (0, 2, 19.0),
            (3, 4, 20.0),
            (4, 5, 17.0),
            (3, 5, 21.0),
            (2, 3, 2.5),
            (5, 6, 2.0),
        ];
        // Threshold weight 0 (probability 0.5), 1 bit per doubling: the
        // bridge needs log2(3 * 3) = 3.17 bits and has 2.5; record 6 needs
        // log2(3 * 1) = 1.58 bits and has 2.
        let (uf, refused) = link_by_size(7, &mut links.clone(), 0.0, 1.0);
        assert_eq!(groups(uf), [vec![0, 1, 2], vec![3, 4, 5, 6]]);
        assert_eq!(refused, 1);
        // The order the links arrive in does not matter.
        let mut reversed: Vec<Link> = links.iter().rev().copied().collect();
        let (uf, _) = link_by_size(7, &mut reversed, 0.0, 1.0);
        assert_eq!(groups(uf), [vec![0, 1, 2], vec![3, 4, 5, 6]]);
        // A smaller penalty lets the bridge through: 0.5 * 3.17 = 1.58 <= 2.5.
        let (uf, refused) = link_by_size(7, &mut links.clone(), 0.0, 0.5);
        assert_eq!(groups(uf), [vec![0, 1, 2, 3, 4, 5, 6]]);
        assert_eq!(refused, 0);
        // A heavier one also drops record 6: 1.5 * 1.58 = 2.38 > 2.
        let (uf, refused) = link_by_size(7, &mut links.clone(), 0.0, 1.5);
        assert_eq!(groups(uf), [vec![0, 1, 2], vec![3, 4, 5], vec![6]]);
        assert_eq!(refused, 2);
        // The threshold weight is added to the bar: (4, 5) has 17 and now needs 16 + log2(2) = 17.
        let (uf, _) = link_by_size(7, &mut links.clone(), 16.0, 1.0);
        assert_eq!(groups(uf), [vec![0, 1, 2], vec![3, 4, 5], vec![6]]);
    }

    #[test]
    fn size_aware_linking_with_no_penalty_is_connected_components() {
        let mut seed = 99u64;
        let mut next = move |n: u64| {
            seed = crate::blocking::mix64(seed);
            seed % n
        };
        for round in 0..20 {
            let n = 50 + round * 40;
            let links: Vec<Link> = (0..n * 2 / 3)
                .map(|_| (next(n as u64) as u32, next(n as u64) as u32, next(4000) as f64 / 100.0 - 5.0))
                .filter(|l| l.0 != l.1)
                .collect();
            let cluster_weight = 3.0;
            let mut plain = UnionFind { parent: (0..n as u32).collect() };
            for &(a, b, w) in &links {
                if w >= cluster_weight {
                    plain.union(a, b);
                }
            }
            let mut strong: Vec<Link> = links.iter().copied().filter(|l| l.2 >= cluster_weight).collect();
            let (sized, refused) = link_by_size(n, &mut strong, cluster_weight, 0.0);
            assert_eq!(refused, 0);
            // Same groups and the same representative (the smallest record) for each.
            let (mut plain, mut sized) = (plain, sized);
            for r in 0..n as u32 {
                assert_eq!(plain.find(r), sized.find(r));
            }
            // With a penalty the groups only ever get finer.
            let (mut finer, _) = link_by_size(n, &mut strong, cluster_weight, 2.0);
            for r in 0..n as u32 {
                assert_eq!(plain.find(finer.find(r)), plain.find(r));
            }
        }
    }

    #[test]
    fn repeated_ids_are_detected() {
        assert!(!ids_repeat(&Ids::Int(vec![3, 1, 2])));
        assert!(ids_repeat(&Ids::Int(vec![3, 1, 3])));
        let mut arena = crate::data::StrArena::default();
        for id in ["a", "b", "a"] {
            arena.push(id);
        }
        assert!(ids_repeat(&Ids::Str(arena)));
    }
}

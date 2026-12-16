//! Scoring candidate pairs with a trained model, streaming the matches to
//! disk, and grouping them into clusters.

use std::sync::Arc;
use std::sync::mpsc;

use anyhow::{Result, bail};
use arrow_array::{ArrayRef, Float64Array, Int8Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::blocking::{BlockIndex, IndexCache, PairScan};
use crate::compare::{Comparer, Gathered};
use crate::config::{LinkType, Model, describe_rule};
use crate::data::{Dataset, Ids};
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

/// Match weights (log2 Bayes factors) looked up per comparison level, plus
/// term-frequency adjustments per distinct value.
struct Scorer {
    prior: f64,
    /// `weights[k][level]`; the null level weighs nothing.
    weights: Vec<Vec<f64>>,
    /// `tf[k][value id]`: extra weight for an exact match on that value.
    tf: Vec<Option<Vec<f32>>>,
    mults: Vec<u64>,
}

impl Scorer {
    fn new(ds: &Dataset, cmp: &Comparer, model: &Model) -> Scorer {
        let mut weights = Vec::new();
        let mut tf = Vec::new();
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
        Scorer { prior: probability_to_weight(model.probability_two_random_records_match), weights, tf, mults }
    }

    /// Returns `(match weight, pattern)` for records `i` and `j` of a gathered block.
    #[inline]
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
    let cmp = cache.comparer(settings)?;
    let cmp = &*cmp;
    let span = crate::timing::span("predict.scorer");
    let scorer = Scorer::new(ds, cmp, model);
    drop(span);
    if scorer.prior.is_nan() || scorer.weights.iter().flatten().any(|w| w.is_nan()) {
        bail!("the model contains invalid probabilities");
    }
    let write_weight = probability_to_weight(opts.threshold) as f32;
    let cluster_weight = probability_to_weight(opts.cluster_threshold) as f32;
    // Workers pass on every pair the writer or the clustering needs.
    let keep_weight = match (&opts.output, &opts.clusters) {
        (Some(_), Some(_)) => write_weight.min(cluster_weight),
        (None, Some(_)) => cluster_weight,
        _ => write_weight,
    };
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
        let cmp_ref = cmp;
        let schema = schema.clone();
        let writer = scope.spawn(move || -> Result<(u64, Option<UnionFind>)> {
            let mut uf = opts.clusters.as_ref().map(|_| UnionFind { parent: (0..ds.n as u32).collect() });
            let mut kept = 0u64;
            let mut levels = vec![0u8; cmp_ref.len()];
            let thread_cpu = crate::timing::thread_cpu_seconds;
            let (mut t_union, mut t_batch, mut t_write) = (0.0, 0.0, 0.0);
            let cpu_start = thread_cpu();
            for mut rows in rx {
                let t0 = thread_cpu();
                if let Some(uf) = &mut uf {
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
            Ok((kept, uf))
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
            let last = scan.fold(
                cmp,
                || Buffer { rows: Vec::new(), compared: 0, tx: tx.clone() },
                |buf, local, i, j, a, b| {
                    buf.compared += 1;
                    let (weight, pattern) = scorer.score(cmp, local, i, j);
                    if weight as f32 >= keep_weight {
                        buf.rows.push((a, b, weight as f32, pattern));
                        if buf.rows.len() >= 16_384 {
                            buf.flush();
                        }
                    }
                },
                |mut x, mut y| {
                    y.flush();
                    x.compared += y.compared;
                    x
                },
            );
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

    if let (Some(path), Some(uf)) = (&opts.clusters, uf) {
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
        let schema = Arc::new(Schema::new(vec![id_field("unique_id", &ds.ids), id_field("cluster_id", &ds.ids)]));
        let mut sink = Sink::create(path, schema.clone())?;
        sink.write_groups(ds.n.div_ceil(ROW_GROUP_ROWS), |group| {
            let start = group * ROW_GROUP_ROWS;
            let end = (start + ROW_GROUP_ROWS).min(ds.n);
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    id_array(&ds.ids, start as u32..end as u32),
                    id_array(&ds.ids, roots[start..end].iter().copied()),
                ],
            )?)
        })?;
        sink.finish()?;
    }
    Ok(stats)
}

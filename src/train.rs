//! Estimating the Fellegi-Sunter parameters, following Splink's recipe:
//!
//! 1. u probabilities from random pairs (almost all of which are non-matches);
//! 2. m probabilities by expectation-maximisation inside blocks, one session
//!    per blocking rule, with the comparisons on the blocked columns left out
//!    of that session and u held fixed;
//! 3. the prior from deterministic rules, or failing that from the sessions.
//!
//! All of it runs on pattern histograms: pairs are compared once, in parallel,
//! and counted; EM then iterates over a few thousand distinct patterns.

use std::sync::Arc;

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::blocking::{BlockIndex, IndexCache, NoGather, PairScan, PairVisitor, mix64, total_pairs};
use crate::compare::{Comparer, Gathered, PatternCounts};
use crate::config::{ComparisonParams, Level, LevelParams, LinkType, Model, Settings, describe_rule};
use crate::data::Dataset;
use crate::log;

/// Smallest probability a level is allowed to have, so weights stay finite.
const M_FLOOR: f64 = 1e-6;

/// A pattern histogram unpacked for EM: one count and one level index per
/// comparison for every distinct pattern.
struct Hist {
    counts: Vec<f64>,
    levels: Vec<u8>,
    width: usize,
}

impl Hist {
    fn new(cmp: &Comparer, counts: &PatternCounts) -> Hist {
        let width = cmp.len();
        let nonzero = counts.nonzero();
        let mut levels = vec![0u8; nonzero.len() * width];
        for (chunk, &(pattern, _)) in levels.chunks_mut(width).zip(&nonzero) {
            cmp.decode(pattern, chunk);
        }
        Hist { counts: nonzero.iter().map(|&(_, c)| c as f64).collect(), levels, width }
    }

    fn total(&self) -> f64 {
        self.counts.iter().sum()
    }

    fn rows(&self) -> impl Iterator<Item = (f64, &[u8])> {
        self.counts.iter().copied().zip(self.levels.chunks(self.width))
    }
}

/// `sample_pairs` compiled for CPUs with a population-count instruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn sample_pairs_popcnt(ds: &Dataset, cmp: &Comparer, settings: &Settings, h: PatternCounts, chunk: u64, pairs: u64) -> PatternCounts {
    sample_pairs(ds, cmp, settings, h, chunk, pairs)
}

/// Adds the patterns of one chunk of random record pairs to `h`.
///
/// The pairs are drawn a few hundred at a time and compared one comparison
/// at a time: fetch the column's values for the whole batch, then sweep over
/// them. Random records are scattered all over memory; in loops this simple
/// the CPU overlaps the cache misses instead of taking them one by one.
#[inline(always)]
fn sample_pairs(ds: &Dataset, cmp: &Comparer, settings: &Settings, mut h: PatternCounts, chunk: u64, pairs: u64) -> PatternCounts {
    const BATCH: u64 = 256;
    let n = ds.n as u64;
    let cross_source_only = settings.link_type == LinkType::LinkOnly;
    let mut state = mix64(settings.training.seed.wrapping_mul(0x9E37_79B9).wrapping_add(chunk));
    let mut records: Vec<u32> = Vec::with_capacity(2 * BATCH as usize);
    let mut values: Vec<u32> = Vec::with_capacity(2 * BATCH as usize);
    let mut patterns: Vec<u64> = Vec::with_capacity(BATCH as usize);
    let mut left = pairs;
    while left > 0 {
        let take = left.min(BATCH);
        left -= take;
        records.clear();
        for _ in 0..take {
            state = mix64(state);
            let a = ((state >> 32) * n >> 32) as u32;
            let b = ((state & 0xFFFF_FFFF) * n >> 32) as u32;
            if a != b && !(cross_source_only && ds.source[a as usize] == ds.source[b as usize]) {
                records.extend([a.min(b), a.max(b)]);
            }
        }
        patterns.clear();
        patterns.resize(records.len() / 2, 0);
        for k in 0..cmp.len() {
            values.clear();
            cmp.gather_values(k, &records, &mut values);
            cmp.add_levels_pairs(k, &values, &mut patterns);
        }
        h.add_all(&patterns, None);
    }
    h
}

/// Compares random record pairs and counts the patterns. Enumerates every pair
/// instead when the dataset is small enough.
fn random_pair_counts(ds: &Dataset, cmp: &Comparer, settings: &Settings) -> PatternCounts {
    let cross_source_only = settings.link_type == LinkType::LinkOnly;
    let allowed = |a: u32, b: u32| a != b && !(cross_source_only && ds.source[a as usize] == ds.source[b as usize]);
    let target = settings.training.u_max_pairs;
    let merge = |mut x: PatternCounts, y: PatternCounts| {
        x.merge(y);
        x
    };
    let empty = || PatternCounts::new(cmp.n_patterns);

    let counts = if total_pairs(ds, settings.link_type) <= target {
        (0..ds.n as u32)
            .into_par_iter()
            .fold(empty, |mut h, a| {
                for b in a + 1..ds.n as u32 {
                    if allowed(a, b) {
                        h.add(cmp.pattern(a, b), 1);
                    }
                }
                h
            })
            .reduce_with(merge)
    } else {
        const CHUNK: u64 = 1 << 16;
        let sample_chunk = |h: PatternCounts, chunk: u64| sample_pairs(ds, cmp, settings, h, chunk, CHUNK);
        (0..target.div_ceil(CHUNK))
            .into_par_iter()
            .fold(empty, |h, chunk| {
                #[cfg(target_arch = "x86_64")]
                if crate::blocking::use_popcnt() {
                    // SAFETY: `use_popcnt` is only true when the CPU has the feature.
                    return unsafe { sample_pairs_popcnt(ds, cmp, settings, h, chunk, CHUNK) };
                }
                sample_chunk(h, chunk)
            })
            .reduce_with(merge)
    };
    counts.unwrap_or_else(empty)
}

/// Share of each non-null level among the pairs of a histogram.
fn level_shares(hist: &Hist, cmp: &Comparer) -> Vec<Vec<f64>> {
    let mut tallies: Vec<Vec<f64>> = cmp.radices.iter().map(|&r| vec![0.0; r as usize - 1]).collect();
    for (count, levels) in hist.rows() {
        for (tally, &g) in tallies.iter_mut().zip(levels) {
            if (g as usize) < tally.len() {
                tally[g as usize] += count;
            }
        }
    }
    for tally in &mut tallies {
        let sum: f64 = tally.iter().sum();
        if sum > 0.0 {
            // A level never seen gets half an observation rather than zero.
            tally.iter_mut().for_each(|t| *t = t.max(0.5) / sum);
        } else {
            let n = tally.len() as f64;
            tally.iter_mut().for_each(|t| *t = 1.0 / n);
        }
    }
    tallies
}

/// Counts the comparison pattern of every pair of a scan. Comparisons that
/// are not `active` are not evaluated and count as their first level.
struct CountPatterns<'a> {
    cmp: &'a Comparer<'a>,
    active: &'a [bool],
}

/// A batch's pattern counts plus a buffer for the patterns of one row.
struct RowCounts {
    counts: PatternCounts,
    row: Vec<u64>,
}

impl PairVisitor<Gathered> for CountPatterns<'_> {
    type State = RowCounts;

    fn init(&self) -> RowCounts {
        RowCounts { counts: PatternCounts::new(self.cmp.n_patterns), row: Vec::new() }
    }

    #[inline(always)]
    fn visit_row(&self, state: &mut RowCounts, local: &Gathered, _: &[u32], i: usize, end: usize, skip: Option<&[u8]>) {
        // One sweep over the row per comparison builds up the patterns.
        state.row.clear();
        state.row.resize(end - i - 1, 0);
        for k in 0..self.cmp.len() {
            if self.active[k] {
                self.cmp.add_levels_row(k, local, i, end, skip, &mut state.row);
            }
        }
        state.counts.add_all(&state.row, skip);
    }
}

struct EmOutcome {
    lambda: f64,
    iterations: usize,
    converged: bool,
}

/// Expectation-maximisation over a pattern histogram. Updates `m` for the
/// `active` comparisons; `u` stays fixed.
fn em(
    hist: &Hist,
    active: &[bool],
    m: &mut [Vec<f64>],
    u: &[Vec<f64>],
    mut lambda: f64,
    max_iterations: usize,
    tolerance: f64,
) -> EmOutcome {
    let total = hist.total();
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iterations {
        iterations += 1;
        let mut tallies: Vec<Vec<f64>> = m.iter().map(|v| vec![0.0; v.len()]).collect();
        let mut match_mass = 0.0;
        for (count, levels) in hist.rows() {
            let (mut pm, mut pu) = (lambda, 1.0 - lambda);
            for (k, &g) in levels.iter().enumerate() {
                let g = g as usize;
                if active[k] && g < m[k].len() {
                    pm *= m[k][g];
                    pu *= u[k][g];
                }
            }
            let w = if pm + pu > 0.0 { count * pm / (pm + pu) } else { 0.0 };
            match_mass += w;
            for (k, &g) in levels.iter().enumerate() {
                let g = g as usize;
                if active[k] && g < m[k].len() {
                    tallies[k][g] += w;
                }
            }
        }
        let mut change: f64 = 0.0;
        for (k, tally) in tallies.iter().enumerate() {
            let sum: f64 = tally.iter().sum();
            if !active[k] || sum <= 0.0 {
                continue;
            }
            for (old, t) in m[k].iter_mut().zip(tally) {
                let new = t / sum;
                change = change.max((new - *old).abs());
                *old = new;
            }
        }
        lambda = (match_mass / total).clamp(1e-12, 1.0 - 1e-12);
        if change < tolerance {
            converged = true;
            break;
        }
    }
    EmOutcome { lambda, iterations, converged }
}

struct Session {
    rule: String,
    active: Vec<bool>,
    m: Vec<Vec<f64>>,
    lambda: f64,
    /// Estimated number of pairs in the session's blocks.
    pairs: f64,
    /// Dataset columns of the rule when every key part is a whole column.
    plain_columns: Option<Vec<usize>>,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 { values[n / 2] } else { (values[n / 2 - 1] + values[n / 2]) / 2.0 }
}

pub fn train(ds: &Dataset, settings: &Settings, indexes: &mut IndexCache) -> Result<Model> {
    let cmp = indexes.comparer(settings)?;
    let cmp = &*cmp;
    let n_cmp = cmp.len();
    let cfg = &settings.training;
    let all_pairs = total_pairs(ds, settings.link_type);
    if all_pairs == 0 {
        bail!("nothing to compare: the input has {} record(s)", ds.n);
    }

    // --- u: random pairs -------------------------------------------------
    let span = crate::timing::span("train.u_scan");
    let hist = Hist::new(cmp, &random_pair_counts(ds, cmp, settings));
    drop(span);
    let u = level_shares(&hist, cmp);
    log!("estimated u from {} random pairs", hist.total() as u64);

    // --- m: one EM session per blocking rule -------------------------------
    let em_rules = cfg.em_blocking_rules.as_ref().unwrap_or(&settings.blocking_rules);
    // Splink's starting point: most of the match mass on the top level.
    let m_start: Vec<Vec<f64>> = cmp
        .radices
        .iter()
        .map(|&r| {
            let n = r as usize - 1;
            (0..n).map(|i| if i == 0 { 0.95 } else { 0.05 / (n - 1) as f64 }).collect()
        })
        .collect();
    let lambda_guess = cfg.probability_two_random_records_match.unwrap_or(2.0 / ds.n as f64);

    let mut sessions: Vec<Session> = Vec::new();
    for rule in em_rules {
        let name = describe_rule(rule);
        let index = indexes.get(rule)?;
        let stats = index.stats(settings.max_block_size);
        let active: Vec<bool> = (0..n_cmp).map(|k| !index.columns.contains(&cmp.column(k))).collect();
        if !active.iter().any(|&a| a) {
            log!("EM on [{name}]: skipped, the rule blocks on every compared column");
            continue;
        }
        if stats.pairs == 0 {
            log!("EM on [{name}]: skipped, no pairs");
            continue;
        }
        let rate = (cfg.em_max_pairs as f64 / stats.pairs as f64).min(1.0);
        let scan = PairScan {
            ds,
            index: &index,
            earlier: &[],
            link_type: settings.link_type,
            max_block: settings.max_block_size,
            sample: (rate < 1.0).then_some((rate, cfg.seed)),
        };
        let span = crate::timing::span("train.em_scan");
        // A session ignores the comparisons on the columns it blocks on,
        // so their levels are not worked out at all.
        let counts = scan
            .fold_with(cmp, &CountPatterns { cmp, active: &active }, |mut x, y| {
                x.counts.merge(y.counts);
                x
            })
            .map_or_else(|| PatternCounts::new(cmp.n_patterns), |state| state.counts);
        drop(span);
        let _span = crate::timing::span("train.em_iterate");
        let hist = Hist::new(cmp, &counts);
        let seen = hist.total();
        if seen == 0.0 {
            log!("EM on [{name}]: skipped, no pairs");
            continue;
        }
        let pairs = seen / rate;
        let start = (lambda_guess * all_pairs as f64 / pairs).clamp(1e-4, 0.95);
        let mut m = m_start.clone();
        let out = em(&hist, &active, &mut m, &u, start, cfg.em_max_iterations, cfg.em_convergence);
        log!(
            "EM on [{name}]: {} pairs{}, {} iterations{}, {:.1}% of pairs in block are matches",
            seen as u64,
            if rate < 1.0 { format!(" (sampled from ~{})", stats.pairs) } else { String::new() },
            out.iterations,
            if out.converged { "" } else { " (not converged)" },
            out.lambda * 100.0
        );
        let plain_columns = rule.iter().all(|p| p.is_plain_column()).then(|| index.columns.clone());
        sessions.push(Session { rule: name, active, m, lambda: out.lambda, pairs, plain_columns });
    }

    // Average each comparison's m over the sessions that estimated it.
    let mut m = m_start.clone();
    for k in 0..n_cmp {
        let trained: Vec<&Session> = sessions.iter().filter(|s| s.active[k]).collect();
        if trained.is_empty() {
            log!(
                "warning: m for {:?} was not trained (every EM rule blocks on it); using defaults",
                settings.comparisons[k].column
            );
            continue;
        }
        for (g, slot) in m[k].iter_mut().enumerate() {
            *slot = trained.iter().map(|s| s.m[k][g]).sum::<f64>() / trained.len() as f64;
        }
        let floored: Vec<f64> = m[k].iter().map(|p| p.max(M_FLOOR)).collect();
        let sum: f64 = floored.iter().sum();
        m[k] = floored.iter().map(|p| p / sum).collect();
    }

    // --- prior -------------------------------------------------------------
    let lambda = if let Some(p) = cfg.probability_two_random_records_match {
        p
    } else if let (Some(rules), Some(recall)) = (&cfg.deterministic_rules, cfg.recall) {
        let mut earlier: Vec<Arc<BlockIndex>> = Vec::new();
        let mut found = 0u64;
        for rule in rules {
            let index = indexes.get(rule)?;
            let scan = PairScan {
                ds,
                index: &index,
                earlier: &earlier,
                link_type: settings.link_type,
                max_block: settings.max_block_size,
                sample: None,
            };
            found += scan.fold(&NoGather, || 0u64, |c, _, _, _, _, _| *c += 1, |x, y| x + y).unwrap_or(0);
            earlier.push(index);
        }
        log!("prior: deterministic rules find {found} pairs, assumed recall {recall}");
        found as f64 / recall / all_pairs as f64
    } else {
        // Each session saw `lambda * pairs` matches; scale up by the share of
        // matches the rule can reach (both sides non-null and exactly equal).
        let mut estimates: Vec<f64> = Vec::new();
        for s in &sessions {
            let Some(cols) = &s.plain_columns else { continue };
            let mut reach = 1.0;
            for &col in cols {
                let k = (0..n_cmp).find(|&k| {
                    cmp.column(k) == col
                        && settings.comparisons[k].levels[0] == Level::Exact
                        && sessions.iter().any(|t| t.active[k])
                });
                let Some(k) = k else {
                    reach = f64::NAN;
                    break;
                };
                let non_null = ds.columns[col].non_null as f64 / ds.n as f64;
                reach *= m[k][0] * non_null * non_null;
            }
            if reach.is_finite() && reach > 0.0 {
                let matches = s.lambda * s.pairs / reach;
                log!("prior: [{}] implies ~{} matching pairs", s.rule, matches as u64);
                estimates.push(matches);
            }
        }
        if estimates.is_empty() {
            bail!(
                "cannot estimate the prior automatically: set training.probability_two_random_records_match, \
                 or training.deterministic_rules + training.recall"
            );
        }
        median(&mut estimates) / all_pairs as f64
    };
    let lambda = lambda.clamp(1e-15, 1.0 - 1e-9);
    log!(
        "prior: probability two random records match = {lambda:.3e} (about 1 in {:.0})",
        1.0 / lambda
    );

    let comparisons = settings
        .comparisons
        .iter()
        .enumerate()
        .map(|(k, c)| ComparisonParams {
            column: c.column.clone(),
            levels: (c.levels.iter().map(Level::label))
                .chain(["else".to_string()])
                .enumerate()
                .map(|(g, label)| LevelParams { label, m: m[k][g], u: u[k][g] })
                .collect(),
        })
        .collect();
    Ok(Model { probability_two_random_records_match: lambda, comparisons, settings: settings.clone() })
}

/// Human-readable parameter table.
pub fn describe(model: &Model) -> String {
    let mut out = String::new();
    out.push_str(&format!("{:<16} {:<28} {:>10} {:>12} {:>9}\n", "comparison", "level", "m", "u", "weight"));
    for c in &model.comparisons {
        for l in &c.levels {
            out.push_str(&format!(
                "{:<16} {:<28} {:>10.6} {:>12.3e} {:>+9.2}\n",
                c.column,
                l.label,
                l.m,
                l.u,
                (l.m / l.u).log2()
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// EM must recover m (and the match rate) from data generated by the model.
    #[test]
    fn em_recovers_known_parameters() {
        let true_m = [vec![0.8, 0.15, 0.05], vec![0.9, 0.1], vec![0.7, 0.2, 0.1]];
        let u = [vec![0.01, 0.04, 0.95], vec![0.05, 0.95], vec![0.02, 0.08, 0.9]];
        let true_lambda = 0.3;
        let mut counts = Vec::new();
        let mut levels = Vec::new();
        for a in 0..3u8 {
            for b in 0..2u8 {
                for c in 0..3u8 {
                    let g = [a as usize, b as usize, c as usize];
                    let pm: f64 = (0..3).map(|k| true_m[k][g[k]]).product();
                    let pu: f64 = (0..3).map(|k| u[k][g[k]]).product();
                    counts.push(1e9 * (true_lambda * pm + (1.0 - true_lambda) * pu));
                    levels.extend([a, b, c]);
                }
            }
        }
        let hist = Hist { counts, levels, width: 3 };
        let mut m = vec![vec![0.95, 0.025, 0.025], vec![0.95, 0.05], vec![0.95, 0.025, 0.025]];
        let out = em(&hist, &[true, true, true], &mut m, &u, 0.5, 500, 1e-10);
        assert!(out.converged);
        assert!((out.lambda - true_lambda).abs() < 1e-4, "lambda {}", out.lambda);
        for k in 0..3 {
            for g in 0..m[k].len() {
                assert!((m[k][g] - true_m[k][g]).abs() < 1e-4, "m[{k}][{g}] = {}", m[k][g]);
            }
        }
    }
}

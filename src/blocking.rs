//! Blocking: turning "records that agree on these keys" into candidate pairs
//! without ever materialising the pairs.
//!
//! Each rule is compiled to one integer key per record plus a CSR-style index
//! (records grouped by key). Pairs are then enumerated in parallel straight
//! from the index and handed to a callback.

use std::sync::Arc;

use ahash::AHashMap;
use anyhow::Result;
use rayon::prelude::*;

use crate::config::{BlockingRule, LinkType};
use crate::data::{Dataset, NULL};

/// SplitMix64: a tiny, high-quality mixer used for all deterministic sampling.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct BlockIndex {
    /// Key id per record (`NULL` when any key part is missing).
    pub key: Vec<u32>,
    /// `members[offsets[k]..offsets[k + 1]]` are the records with key `k`,
    /// in ascending record order.
    pub offsets: Vec<u32>,
    pub members: Vec<u32>,
    /// Dataset columns the rule reads.
    pub columns: Vec<usize>,
}

pub struct BlockStats {
    /// Pairs inside blocks (before removing pairs an earlier rule produced).
    pub pairs: u64,
    pub largest_block: u64,
    pub skipped_blocks: u64,
}

impl BlockIndex {
    pub fn build(ds: &Dataset, rule: &BlockingRule) -> Result<BlockIndex> {
        let stride = ds.columns.len();
        let mut key: Vec<u32> = Vec::new();
        let mut n_keys = 0usize;
        let mut columns = Vec::new();

        for (i, part) in rule.iter().enumerate() {
            let col = ds.column_index(part.column())?;
            columns.push(col);
            let values = &ds.columns[col].values;

            // Map each distinct value to the id of its (possibly substringed) key part.
            let (map, n_part): (Option<Vec<u32>>, usize) = match part.range()? {
                None => (None, values.len()),
                Some((start, len)) => {
                    let mut seen: AHashMap<&str, u32> = AHashMap::new();
                    let map = values
                        .iter()
                        .map(|v| {
                            let mut bounds = v.char_indices().map(|(b, _)| b).chain([v.len()]);
                            let Some(from) = bounds.nth(start) else { return NULL };
                            if from == v.len() {
                                return NULL;
                            }
                            let to = bounds.nth(len - 1).unwrap_or(v.len());
                            let next = seen.len() as u32;
                            *seen.entry(&v[from..to]).or_insert(next)
                        })
                        .collect();
                    (Some(map), seen.len())
                }
            };
            let part_id = |record: usize| -> u32 {
                let v = ds.rows[record * stride + col];
                match &map {
                    Some(m) if v != NULL => m[v as usize],
                    _ => v,
                }
            };

            if i == 0 {
                key = (0..ds.n).into_par_iter().map(part_id).collect();
                n_keys = n_part;
            } else {
                // Combine with the key so far: sort the (key, part) pairs so
                // equal combinations sit together, then number the runs.
                let mut combos: Vec<(u64, u32)> = key
                    .par_iter()
                    .enumerate()
                    .filter_map(|(record, &k)| {
                        let p = part_id(record);
                        (k != NULL && p != NULL).then(|| ((k as u64) << 32 | p as u64, record as u32))
                    })
                    .collect();
                combos.par_sort_unstable();
                key.par_iter_mut().for_each(|k| *k = NULL);
                n_keys = 0;
                let mut previous = None;
                for &(combo, record) in &combos {
                    if previous != Some(combo) {
                        previous = Some(combo);
                        n_keys += 1;
                    }
                    key[record as usize] = n_keys as u32 - 1;
                }
            }
        }

        // Counting sort of records by key.
        let mut offsets = vec![0u32; n_keys + 1];
        for &k in &key {
            if k != NULL {
                offsets[k as usize + 1] += 1;
            }
        }
        for k in 0..n_keys {
            offsets[k + 1] += offsets[k];
        }
        let mut cursor = offsets.clone();
        let mut members = vec![0u32; offsets[n_keys] as usize];
        for (record, &k) in key.iter().enumerate() {
            if k != NULL {
                members[cursor[k as usize] as usize] = record as u32;
                cursor[k as usize] += 1;
            }
        }
        Ok(BlockIndex { key, offsets, members, columns })
    }

    pub fn stats(&self, max_block: Option<u64>) -> BlockStats {
        let mut stats = BlockStats { pairs: 0, largest_block: 0, skipped_blocks: 0 };
        for w in self.offsets.windows(2) {
            let size = (w[1] - w[0]) as u64;
            stats.largest_block = stats.largest_block.max(size);
            if max_block.is_some_and(|m| size > m) {
                stats.skipped_blocks += 1;
            } else {
                stats.pairs += size * size.saturating_sub(1) / 2;
            }
        }
        stats
    }
}

/// Block indexes built so far, so training and prediction share them.
pub struct IndexCache<'a> {
    ds: &'a Dataset,
    built: AHashMap<String, Arc<BlockIndex>>,
}

impl<'a> IndexCache<'a> {
    pub fn new(ds: &'a Dataset) -> IndexCache<'a> {
        IndexCache { ds, built: AHashMap::new() }
    }

    pub fn get(&mut self, rule: &BlockingRule) -> Result<Arc<BlockIndex>> {
        let name = serde_json::to_string(rule)?;
        if let Some(index) = self.built.get(&name) {
            return Ok(index.clone());
        }
        let index = Arc::new(BlockIndex::build(self.ds, rule)?);
        self.built.insert(name, index.clone());
        Ok(index)
    }
}

/// Copies whatever a pair callback needs to know about a block's records into
/// contiguous memory.
///
/// Comparing all pairs of a block reads each of its records many times. Read
/// in place they are scattered across the whole dataset and every access is a
/// cache miss; gathered into a small local buffer they stay in cache.
pub trait Gather: Sync {
    type Local: Default + Send;

    /// Fills `local` so that entry `i` describes `records[i]`.
    fn gather(&self, records: &[u32], local: &mut Self::Local);
}

/// For callbacks that only need the record indices.
pub struct NoGather;

impl Gather for NoGather {
    type Local = ();

    fn gather(&self, _: &[u32], _: &mut ()) {}
}

/// What a scan does with its candidate pairs. Pairs are handed over a row at
/// a time (one record against all the records after it in its block) so the
/// work can be organised per column rather than per pair. A trait rather than
/// a closure so that `visit_row` can be forced inline into the scan loop,
/// which is compiled once per supported CPU feature level.
pub trait PairVisitor<L>: Sync {
    type State: Send;

    /// A fresh state for one batch of work.
    fn init(&self) -> Self::State;

    /// Called for the pairs of `records[i]` with each of `records[i + 1..end]`
    /// (`local` describes `records`, position for position). When `skip` is
    /// given, `skip[t] != 0` means the pair with `records[i + 1 + t]` is not a
    /// candidate and must be left out.
    fn visit_row(&self, state: &mut Self::State, local: &L, records: &[u32], i: usize, end: usize, skip: Option<&[u8]>);
}

/// Adapts a pair of closures to `PairVisitor`.
struct FnVisitor<I, F> {
    init: I,
    visit: F,
}

impl<L, S, I, F> PairVisitor<L> for FnVisitor<I, F>
where
    S: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, &L, usize, usize, u32, u32) + Sync,
{
    type State = S;

    fn init(&self) -> S {
        (self.init)()
    }

    #[inline(always)]
    fn visit_row(&self, state: &mut S, local: &L, records: &[u32], i: usize, end: usize, skip: Option<&[u8]>) {
        for j in i + 1..end {
            if skip.is_some_and(|s| s[j - i - 1] != 0) {
                continue;
            }
            (self.visit)(state, local, i, j, records[i], records[j])
        }
    }
}

/// A parallel scan over the candidate pairs of one blocking rule.
pub struct PairScan<'a> {
    pub ds: &'a Dataset,
    pub index: &'a BlockIndex,
    /// Pairs already produced by these rules are skipped, so the union over
    /// all rules contains each pair exactly once.
    pub earlier: &'a [Arc<BlockIndex>],
    pub link_type: LinkType,
    pub max_block: Option<u64>,
    /// Keep roughly this fraction of the pairs (`(rate, seed)`).
    pub sample: Option<(f64, u64)>,
}

/// A slice of one block's pairs: those whose first record is at position
/// `from..to` within the block. Small blocks are one unit; big blocks are cut
/// into many so they can be shared between threads.
struct Unit {
    block: u32,
    from: u32,
    to: u32,
}

/// Per-thread buffers reused from unit to unit.
#[derive(Default)]
struct Scratch<L> {
    local: L,
    /// The records `local` describes: those of a few consecutive units.
    records: Vec<u32>,
    /// Per gathered unit: where its records start and end in `records`, and
    /// how many of them are first records of the unit's pairs.
    spans: Vec<(usize, usize, usize)>,
    /// `earlier_keys[e][i]`: key of local record `i` under earlier rule `e`.
    earlier_keys: Vec<Vec<u32>>,
    sources: Vec<u8>,
    /// Per candidate of the current row: non-zero when the pair is not one.
    skip: Vec<u8>,
}

impl PairScan<'_> {
    /// The scan's units, plus the boundaries of batches holding roughly equal
    /// numbers of pairs. Block sizes are wildly skewed (a few common values
    /// produce most of the pairs), so the work is balanced explicitly here
    /// rather than left to chance.
    fn units(&self) -> (Vec<Unit>, Vec<usize>) {
        const BATCH_PAIRS: u64 = 200_000;
        const BATCH_UNITS: usize = 2_048;
        let cutoff = self.sample.map(|(rate, seed)| ((rate.clamp(0.0, 1.0) * u64::MAX as f64) as u64, seed));
        let mut units = Vec::new();
        let mut batch_starts = vec![0];
        let mut batch_pairs = 0u64;
        let mut candidates = 0u64;
        for (block, w) in self.index.offsets.windows(2).enumerate() {
            let size = w[1] - w[0];
            if size < 2 || self.max_block.is_some_and(|m| size as u64 > m) {
                continue;
            }
            // Enough first-records per unit that gathering the block is cheap
            // next to comparing the unit's pairs.
            let step = (65_536 / size).max(32);
            for from in (0..size - 1).step_by(step as usize) {
                candidates += 1;
                if cutoff.is_some_and(|(cutoff, seed)| mix64(seed ^ candidates) > cutoff) {
                    continue;
                }
                let to = (from + step).min(size - 1);
                units.push(Unit { block: block as u32, from, to });
                // Record at position p pairs with the `size - 1 - p` records after it.
                batch_pairs += (to - from) as u64 * (2 * size as u64 - from as u64 - to as u64 - 1) / 2;
                if batch_pairs >= BATCH_PAIRS || units.len() - batch_starts[batch_starts.len() - 1] >= BATCH_UNITS {
                    batch_starts.push(units.len());
                    batch_pairs = 0;
                }
            }
        }
        if batch_starts[batch_starts.len() - 1] != units.len() {
            batch_starts.push(units.len());
        }
        (units, batch_starts)
    }

    /// Calls `visit(state, local, i, j, a, b)` for every candidate pair, where
    /// `a < b` are the record indices and `i`, `j` their positions in `local`
    /// (as filled by `gather`). There is one `state` per batch of work; the
    /// states are combined with `merge`. `None` when there was nothing to scan.
    pub fn fold<G, S, I, F, M>(&self, gather: &G, init: I, visit: F, merge: M) -> Option<S>
    where
        G: Gather,
        S: Send,
        I: Fn() -> S + Sync + Send,
        F: Fn(&mut S, &G::Local, usize, usize, u32, u32) + Sync + Send,
        M: Fn(S, S) -> S + Sync + Send,
    {
        self.fold_with(gather, &FnVisitor { init, visit }, merge)
    }

    /// Like `fold`, with the per-pair work given as a `PairVisitor`.
    pub fn fold_with<G, V, M>(&self, gather: &G, visitor: &V, merge: M) -> Option<V::State>
    where
        G: Gather,
        V: PairVisitor<G::Local>,
        M: Fn(V::State, V::State) -> V::State + Sync + Send,
    {
        let (units, batch_starts) = self.units();
        batch_starts
            .par_windows(2)
            .with_max_len(1)
            .map(|batch| {
                let units = &units[batch[0]..batch[1]];
                // One portable binary, two copies of the hot loop: the second
                // is compiled for CPUs with a population-count instruction
                // (every x86-64 CPU since about 2008) and picked at run time.
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("popcnt") {
                    // SAFETY: the CPU was just checked for the feature.
                    return unsafe { self.scan_batch_popcnt(units, gather, visitor) };
                }
                self.scan_batch(units, gather, visitor)
            })
            .reduce_with(merge)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "popcnt")]
    unsafe fn scan_batch_popcnt<G, V>(&self, units: &[Unit], gather: &G, visitor: &V) -> V::State
    where
        G: Gather,
        V: PairVisitor<G::Local>,
    {
        self.scan_batch(units, gather, visitor)
    }

    #[inline(always)]
    fn scan_batch<G, V>(&self, units: &[Unit], gather: &G, visitor: &V) -> V::State
    where
        G: Gather,
        V: PairVisitor<G::Local>,
    {
        let index = self.index;
        let cross_source_only = self.link_type == LinkType::LinkOnly;
        let n_earlier = self.earlier.len();
        let mut state = visitor.init();
        let mut scratch = Scratch::<G::Local>::default();
        // Units are taken a few at a time and their records gathered in one
        // go. Small blocks are scattered all over the dataset; fetching the
        // records of many of them in one independent run of loads lets the
        // CPU overlap the cache misses instead of taking them block by block.
        const GATHER_RECORDS: usize = 256;
        let Scratch { local, records, spans, earlier_keys, sources, skip } = &mut scratch;
        let mut next = 0;
        while next < units.len() {
            records.clear();
            spans.clear();
            while next < units.len() && (spans.is_empty() || records.len() < GATHER_RECORDS) {
                let unit = &units[next];
                let block = unit.block as usize;
                // Records from the unit's first one to the end of the block.
                let members = &index.members[(index.offsets[block] + unit.from) as usize..index.offsets[block + 1] as usize];
                spans.push((records.len(), records.len() + members.len(), (unit.to - unit.from) as usize));
                records.extend_from_slice(members);
                next += 1;
            }
            gather.gather(records, local);
            if n_earlier > 0 {
                earlier_keys.resize_with(n_earlier, Vec::new);
                for (keys, earlier) in earlier_keys.iter_mut().zip(self.earlier) {
                    keys.clear();
                    keys.extend(records.iter().map(|&r| earlier.key[r as usize]));
                }
            }
            if cross_source_only {
                sources.clear();
                sources.extend(records.iter().map(|&r| self.ds.source[r as usize]));
            }

            // `start..end` are a unit's records; its first `rows` are paired
            // with everything after them up to `end`.
            for &(start, end, rows) in spans.iter() {
                for i in start..start + rows {
                    let skip = if n_earlier > 0 || cross_source_only {
                        skip.clear();
                        skip.resize(end - i - 1, 0);
                        for keys in &earlier_keys[..n_earlier] {
                            let key = keys[i];
                            if key != NULL {
                                for (s, &other) in skip.iter_mut().zip(&keys[i + 1..end]) {
                                    *s |= (other == key) as u8;
                                }
                            }
                        }
                        if cross_source_only {
                            let source = sources[i];
                            for (s, &other) in skip.iter_mut().zip(&sources[i + 1..end]) {
                                *s |= (other == source) as u8;
                            }
                        }
                        Some(&skip[..])
                    } else {
                        None
                    };
                    visitor.visit_row(&mut state, local, records, i, end, skip);
                }
            }
        }
        state
    }
}

/// Number of record pairs the link type allows in total.
pub fn total_pairs(ds: &Dataset, link_type: LinkType) -> u64 {
    let n = ds.n as u64;
    let all = n * n.saturating_sub(1) / 2;
    if link_type != LinkType::LinkOnly {
        return all;
    }
    let mut per_source = vec![0u64; ds.source_names.len()];
    for &s in &ds.source {
        per_source[s as usize] += 1;
    }
    all - per_source.iter().map(|c| c * c.saturating_sub(1) / 2).sum::<u64>()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::config::KeyPart;

    fn random_table(rows: usize, seed: u64) -> (Vec<Vec<Option<String>>>, Vec<u8>) {
        let mut state = seed;
        let mut next = move |n: u64| {
            state = mix64(state);
            state % n
        };
        let mut cell = |cardinality: u64| -> Option<String> {
            // One in eight is missing; values are skewed so some blocks are big.
            (next(8) != 0).then(|| format!("v{:02}", next(cardinality).min(next(cardinality))))
        };
        let table = (0..rows).map(|_| vec![cell(6), cell(40), cell(40)]).collect();
        let sources = (0..rows).map(|i| (mix64(seed ^ i as u64) % 3) as u8).collect();
        (table, sources)
    }

    /// What the rule's key is for one row, computed the slow, obvious way.
    fn key_of(rule: &BlockingRule, names: &[&str], row: &[Option<String>]) -> Option<Vec<String>> {
        rule.iter()
            .map(|part| {
                let value = row[names.iter().position(|n| *n == part.column()).unwrap()].as_ref()?;
                match part.range().unwrap() {
                    None => Some(value.clone()),
                    Some((start, len)) => {
                        let sub: String = value.chars().skip(start).take(len).collect();
                        (!sub.is_empty()).then_some(sub)
                    }
                }
            })
            .collect()
    }

    /// The scan must visit exactly the pairs a brute-force double loop finds:
    /// each qualifying pair once, attributed to the first rule that matches.
    #[test]
    fn scan_matches_brute_force() {
        let names = ["a", "b", "c"];
        let rules: Vec<BlockingRule> = vec![
            vec![KeyPart::Column("a".into()), KeyPart::Column("b".into())],
            vec![KeyPart::Expr { column: "c".into(), prefix: None, substr: Some((1, 1)) }],
            vec![KeyPart::Column("b".into()), KeyPart::Expr { column: "a".into(), prefix: Some(2), substr: None }],
            vec![KeyPart::Expr { column: "c".into(), prefix: None, substr: Some((2, 5)) }],
            vec![KeyPart::Column("a".into())],
        ];
        for (seed, link_type, max_block) in [
            (1, LinkType::DedupeOnly, None),
            (2, LinkType::LinkOnly, None),
            (3, LinkType::LinkAndDedupe, None),
            (4, LinkType::DedupeOnly, Some(40)),
        ] {
            let (table, sources) = random_table(700, seed);
            let ds = Dataset::from_table(&names, &table, &sources);
            let indexes: Vec<Arc<BlockIndex>> = rules.iter().map(|r| Arc::new(BlockIndex::build(&ds, r).unwrap())).collect();
            let keys: Vec<Vec<Option<Vec<String>>>> =
                rules.iter().map(|r| table.iter().map(|row| key_of(r, &names, row)).collect()).collect();
            let block_size = |rule: usize, record: usize| {
                keys[rule].iter().filter(|k| k.is_some() && **k == keys[rule][record]).count() as u64
            };

            for rule in 0..rules.len() {
                let mut expected = BTreeSet::new();
                for a in 0..ds.n {
                    for b in a + 1..ds.n {
                        let same = |r: usize| keys[r][a].is_some() && keys[r][a] == keys[r][b];
                        let allowed = link_type != LinkType::LinkOnly || sources[a] != sources[b];
                        let too_big = max_block.is_some_and(|m| block_size(rule, a) > m);
                        if same(rule) && allowed && !too_big && !(0..rule).any(same) {
                            expected.insert((a as u32, b as u32));
                        }
                    }
                }
                let scan = PairScan {
                    ds: &ds,
                    index: &indexes[rule],
                    earlier: &indexes[..rule],
                    link_type,
                    max_block,
                    sample: None,
                };
                let visited = scan
                    .fold(
                        &NoGather,
                        Vec::new,
                        |v, _, _, _, a, b| v.push((a, b)),
                        |mut x, y| {
                            x.extend(y);
                            x
                        },
                    )
                    .unwrap_or_default();
                let unique: BTreeSet<(u32, u32)> = visited.iter().copied().collect();
                assert_eq!(unique.len(), visited.len(), "a pair was visited twice");
                assert_eq!(unique, expected, "rule {rule}, {link_type:?}");
                // Guard against a vacuous test: without a block-size cap, every
                // rule but the last (which earlier rules can exhaust) finds pairs.
                assert!(!expected.is_empty() || max_block.is_some() || rule == rules.len() - 1);
            }
        }
    }

    /// Sampling keeps about the requested share of pairs.
    #[test]
    fn sampling_rate_is_respected() {
        let (table, sources) = random_table(3000, 9);
        let ds = Dataset::from_table(&["a", "b", "c"], &table, &sources);
        let index = BlockIndex::build(&ds, &vec![KeyPart::Column("b".into())]).unwrap();
        let count = |sample| {
            let scan = PairScan { ds: &ds, index: &index, earlier: &[], link_type: LinkType::DedupeOnly, max_block: None, sample };
            scan.fold(&NoGather, || 0u64, |c, _, _, _, _, _| *c += 1, |x, y| x + y).unwrap_or(0)
        };
        let all = count(None);
        assert_eq!(all, index.stats(None).pairs);
        let sampled = count(Some((0.25, 5)));
        assert!((sampled as f64 / all as f64 - 0.25).abs() < 0.08, "{sampled} of {all}");
    }
}

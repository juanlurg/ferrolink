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

use crate::compare::Comparer;
use crate::config::{BlockingRule, LinkType, Settings};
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

/// A slice several threads write at positions no two of them share.
pub struct Scatter<'a, T>(&'a [std::cell::UnsafeCell<T>]);

unsafe impl<T: Send> Sync for Scatter<'_, T> {}

impl<'a, T> Scatter<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        // UnsafeCell<T> has the same layout as T.
        Scatter(unsafe { &*(slice as *mut [T] as *const [std::cell::UnsafeCell<T>]) })
    }

    /// Safety: no other thread may read or write position `at` meanwhile.
    #[inline]
    pub unsafe fn set(&self, at: usize, value: T) {
        unsafe { *self.0[at].get() = value };
    }

    /// Safety: no other thread may write position `at` meanwhile.
    #[inline]
    pub unsafe fn get(&self, at: usize) -> T
    where
        T: Copy,
    {
        unsafe { *self.0[at].get() }
    }
}

/// Bits needed to tell `n` values apart.
fn bits_for(n: usize) -> u32 {
    if n <= 1 { 0 } else { usize::BITS - (n - 1).leading_zeros() }
}

/// One part of a rule: a column and, for substrings, the part id of each of its values.
struct Part {
    col: usize,
    map: Option<Vec<u32>>,
    /// Number of distinct part ids.
    n: usize,
}

impl BlockIndex {
    pub fn build(ds: &Dataset, rule: &BlockingRule) -> Result<BlockIndex> {
        Self::build_within(ds, rule, 63)
    }

    /// `build`, packing key parts and the record index into at most `max_bits`
    /// bits per sort.
    fn build_within(ds: &Dataset, rule: &BlockingRule, max_bits: u32) -> Result<BlockIndex> {
        let stride = ds.columns.len();
        let mut parts: Vec<Part> = Vec::new();
        for part in rule.iter() {
            let col = ds.column_index(part.column())?;
            let values = &ds.columns[col].values;
            // Map each distinct value to the id of its (possibly substringed) key part.
            let (map, n): (Option<Vec<u32>>, usize) = match part.range()? {
                None => (None, values.len()),
                Some((start, len)) => {
                    let mut seen: AHashMap<&str, u32> = AHashMap::new();
                    let map = values
                        .iter()
                        .map(|v| {
                            let mut bounds = v.char_indices().map(|(b, _)| b).chain([v.len()]);
                            let from = bounds.nth(start).unwrap_or(v.len());
                            if from == v.len() && !ds.raw {
                                return NULL;
                            }
                            let to = if from == v.len() { from } else { bounds.nth(len - 1).unwrap_or(v.len()) };
                            let next = seen.len() as u32;
                            *seen.entry(&v[from..to]).or_insert(next)
                        })
                        .collect();
                    (Some(map), seen.len())
                }
            };
            parts.push(Part { col, map, n });
        }
        let columns: Vec<usize> = parts.iter().map(|p| p.col).collect();
        let part_id = |part: &Part, record: usize| -> u32 {
            let v = ds.rows[record * stride + part.col];
            match &part.map {
                Some(m) if v != NULL => m[v as usize],
                _ => v,
            }
        };

        if parts.len() == 1 {
            let key: Vec<u32> = (0..ds.n).into_par_iter().map(|r| part_id(&parts[0], r)).collect();
            let (offsets, members) = group_by_key(&key, parts[0].n);
            return Ok(BlockIndex { key, offsets, members, columns });
        }

        // Several parts: sort `(key so far, next parts..., record)` packed into
        // one integer and number the runs, taking as many parts per sort as fit.
        let budget = max_bits.saturating_sub(bits_for(ds.n));
        let mut key: Option<(Vec<u32>, usize)> = None;
        let mut next = 0;
        while next < parts.len() {
            let mut bits = key.as_ref().map_or(0, |(_, n_keys)| bits_for(*n_keys));
            let mut upto = next;
            while upto < parts.len() && bits + bits_for(parts[upto].n) <= budget {
                bits += bits_for(parts[upto].n);
                upto += 1;
            }
            if upto == next {
                break;
            }
            let last = upto == parts.len();
            let sorted = sort_packed(ds.n, key.as_ref().map(|(k, n_keys)| (k.as_slice(), *n_keys)), &parts[next..upto], &part_id);
            let (new_key, offsets, members) = number_runs(ds.n, &sorted, bits_for(ds.n), last);
            if last {
                return Ok(BlockIndex { key: new_key, offsets, members, columns });
            }
            key = Some((new_key, offsets.len() - 1));
            next = upto;
        }

        // Too many bits to pack: fold the remaining parts in one at a time.
        let (mut key, mut n_keys) = match key {
            Some(done) => done,
            None => {
                next = 1;
                ((0..ds.n).into_par_iter().map(|r| part_id(&parts[0], r)).collect(), parts[0].n)
            }
        };
        for part in &parts[next..] {
            // Combine with the key so far: sort the (key, part) pairs so
            // equal combinations sit together, then number the runs.
            let mut combos: Vec<(u64, u32)> = key
                .par_iter()
                .enumerate()
                .filter_map(|(record, &k)| {
                    let p = part_id(part, record);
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
        let (offsets, members) = group_by_key(&key, n_keys);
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

/// `(key so far, parts..., record)` packed into one integer per record that
/// has all of them, sorted. The caller guarantees at most 63 bits are needed.
fn sort_packed(
    n: usize,
    key: Option<(&[u32], usize)>,
    parts: &[Part],
    part_id: &(impl Fn(&Part, usize) -> u32 + Sync),
) -> Vec<u64> {
    const MISSING: u64 = u64::MAX;
    let record_bits = bits_for(n);
    let mut packed: Vec<u64> = (0..n)
        .into_par_iter()
        .map(|record| {
            let mut combo = 0u64;
            if let Some((key, _)) = key {
                if key[record] == NULL {
                    return MISSING;
                }
                combo = key[record] as u64;
            }
            for part in parts {
                let p = part_id(part, record);
                if p == NULL {
                    return MISSING;
                }
                combo = combo << bits_for(part.n) | p as u64;
            }
            // At most 63 bits are in use, so this is never MISSING.
            combo << record_bits | record as u64
        })
        .collect();
    packed.par_sort_unstable();
    // Records with something missing sort last.
    let present = packed.partition_point(|&x| x != MISSING);
    packed.truncate(present);
    packed
}

/// Numbers the runs of equal keys in `sorted` (see `sort_packed`): returns
/// each record's run number (`NULL` for records not in `sorted`), the start
/// of each run and, when `with_members`, the records in sorted order.
fn number_runs(n: usize, sorted: &[u64], record_bits: u32, with_members: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let record_mask = (1u64 << record_bits) - 1;
    let starts_run = |i: usize| i == 0 || sorted[i] >> record_bits != sorted[i - 1] >> record_bits;
    let chunk = sorted.len().div_ceil(rayon::current_num_threads().max(1) * 4).max(1);
    let ranges: Vec<std::ops::Range<usize>> =
        (0..sorted.len()).step_by(chunk).map(|from| from..(from + chunk).min(sorted.len())).collect();
    // Number of runs starting in each chunk, then the run number each chunk starts at.
    let runs: Vec<usize> = ranges.par_iter().map(|r| r.clone().filter(|&i| starts_run(i)).count()).collect();
    let n_keys: usize = runs.iter().sum();
    let mut first_run = Vec::with_capacity(runs.len());
    let mut total = 0usize;
    for r in &runs {
        first_run.push(total);
        total += r;
    }

    let mut key: Vec<u32> = (0..n).into_par_iter().map(|_| NULL).collect();
    let mut offsets = vec![0u32; n_keys + 1];
    let mut members = vec![0u32; if with_members { sorted.len() } else { 0 }];
    offsets[n_keys] = sorted.len() as u32;
    {
        let (key, offsets, members) = (Scatter::new(&mut key), Scatter::new(&mut offsets), Scatter::new(&mut members));
        ranges.par_iter().zip(&first_run).for_each(|(range, &first)| {
            // A run already under way at the start of the chunk has number `first - 1`.
            let mut next = first;
            for i in range.clone() {
                if starts_run(i) {
                    // Safety: each run start, position and record is visited by one chunk only.
                    unsafe { offsets.set(next, i as u32) };
                    next += 1;
                }
                let record = (sorted[i] & record_mask) as usize;
                unsafe {
                    key.set(record, next as u32 - 1);
                    if with_members {
                        members.set(i, record as u32);
                    }
                }
            }
        });
    }
    (key, offsets, members)
}

/// Groups records by key: `members[offsets[k]..offsets[k + 1]]` are the
/// records with key `k`, ascending. A counting sort, with the scatter split
/// between threads by key range so each writes its own part of `members`.
fn group_by_key(key: &[u32], n_keys: usize) -> (Vec<u32>, Vec<u32>) {
    let threads = rayon::current_num_threads().max(1);
    // Per-thread counts would cost threads * n_keys memory; count in key ranges instead.
    let mut offsets = vec![0u32; n_keys + 1];
    let range = n_keys.div_ceil(threads).max(1);
    let ranges: Vec<std::ops::Range<usize>> = (0..n_keys).step_by(range).map(|from| from..(from + range).min(n_keys)).collect();
    // Counts land in offsets[k + 1].
    offsets[1..].par_chunks_mut(range).zip(&ranges).for_each(|(counts, keys)| {
        for &k in key {
            let k = k as usize;
            if k >= keys.start && k < keys.end {
                counts[k - keys.start] += 1;
            }
        }
    });
    for k in 0..n_keys {
        offsets[k + 1] += offsets[k];
    }
    let mut members = vec![0u32; offsets[n_keys] as usize];
    {
        let members = Scatter::new(&mut members);
        let offsets = &offsets;
        ranges.par_iter().for_each(|keys| {
            let mut cursor: Vec<u32> = offsets[keys.start..keys.end].to_vec();
            for (record, &k) in key.iter().enumerate() {
                let k = k as usize;
                if k >= keys.start && k < keys.end {
                    // Safety: positions of different keys never overlap, and each key belongs to one thread.
                    unsafe { members.set(cursor[k - keys.start] as usize, record as u32) };
                    cursor[k - keys.start] += 1;
                }
            }
        });
    }
    (offsets, members)
}

/// Whether to run the copies of the hot loops compiled for CPUs with a
/// population-count instruction: the CPU must have it, and setting the
/// environment variable `FERROLINK_NO_POPCNT` forces the portable copies
/// (same results, slower; there to exercise the path old CPUs take).
#[cfg(target_arch = "x86_64")]
pub fn use_popcnt() -> bool {
    static USE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE.get_or_init(|| std::is_x86_feature_detected!("popcnt") && std::env::var_os("FERROLINK_NO_POPCNT").is_none())
}

/// Block indexes (and the compiled comparisons) built so far, so training
/// and prediction share them.
pub struct IndexCache<'a> {
    ds: &'a Dataset,
    built: AHashMap<String, Arc<BlockIndex>>,
    comparer: Option<(String, Arc<Comparer<'a>>)>,
}

impl<'a> IndexCache<'a> {
    pub fn new(ds: &'a Dataset) -> IndexCache<'a> {
        IndexCache { ds, built: AHashMap::new(), comparer: None }
    }

    /// The compiled comparisons of `settings`, built on first use.
    pub fn comparer(&mut self, settings: &Settings) -> Result<Arc<Comparer<'a>>> {
        let name = serde_json::to_string(&settings.comparisons)?;
        if let Some((built, comparer)) = &self.comparer {
            if *built == name {
                return Ok(comparer.clone());
            }
        }
        let span = crate::timing::span("comparer.build");
        let comparer = Arc::new(Comparer::new(self.ds, settings)?);
        drop(span);
        self.comparer = Some((name, comparer.clone()));
        Ok(comparer)
    }

    pub fn get(&mut self, rule: &BlockingRule) -> Result<Arc<BlockIndex>> {
        let name = serde_json::to_string(rule)?;
        if let Some(index) = self.built.get(&name) {
            return Ok(index.clone());
        }
        let span = crate::timing::span("index.build");
        let index = Arc::new(BlockIndex::build(self.ds, rule)?);
        drop(span);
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
                if use_popcnt() {
                    // SAFETY: `use_popcnt` is only true when the CPU has the feature.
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

    /// The index must be exactly what the obvious construction gives: keys
    /// numbered in order of their part ids, blocks holding their records in
    /// ascending order, whichever way the keys are sorted internally.
    #[test]
    fn index_matches_reference_construction() {
        let names = ["a", "b", "c"];
        let rules: Vec<BlockingRule> = vec![
            vec![KeyPart::Column("b".into())],
            vec![KeyPart::Expr { column: "c".into(), prefix: None, substr: Some((1, 1)) }],
            vec![KeyPart::Column("a".into()), KeyPart::Column("b".into())],
            vec![KeyPart::Column("b".into()), KeyPart::Expr { column: "a".into(), prefix: Some(2), substr: None }, KeyPart::Column("c".into())],
        ];
        let (table, sources) = random_table(5000, 21);
        let ds = Dataset::from_table(&names, &table, &sources);
        for rule in &rules {
            // Part ids per record, the slow way: ids in order of first appearance among the column's values.
            let part_ids: Vec<Vec<u32>> = rule
                .iter()
                .map(|part| {
                    let col = ds.column_index(part.column()).unwrap();
                    let mut seen: Vec<String> = Vec::new();
                    let of_value: Vec<u32> = ds.columns[col]
                        .values
                        .iter()
                        .map(|v| match part.range().unwrap() {
                            None => {
                                seen.push(v.to_string());
                                seen.len() as u32 - 1
                            }
                            Some((start, len)) => {
                                let sub: String = v.chars().skip(start).take(len).collect();
                                if sub.is_empty() {
                                    return NULL;
                                }
                                match seen.iter().position(|s| *s == sub) {
                                    Some(i) => i as u32,
                                    None => {
                                        seen.push(sub);
                                        seen.len() as u32 - 1
                                    }
                                }
                            }
                        })
                        .collect();
                    (0..ds.n).map(|r| match ds.row(r as u32)[col] { NULL => NULL, v => of_value[v as usize] }).collect()
                })
                .collect();
            let tuple = |r: usize| -> Option<Vec<u32>> {
                let t: Vec<u32> = part_ids.iter().map(|p| p[r]).collect();
                (!t.contains(&NULL)).then_some(t)
            };
            let mut blocks: std::collections::BTreeMap<Vec<u32>, Vec<u32>> = Default::default();
            for r in 0..ds.n {
                if let Some(t) = tuple(r) {
                    blocks.entry(t).or_default().push(r as u32);
                }
            }
            for max_bits in [63, 24, 21, 0] {
                let index = BlockIndex::build_within(&ds, rule, max_bits).unwrap();
                if rule.len() == 1 {
                    // Single-part keys are the part ids themselves.
                    assert_eq!(index.key, part_ids[0]);
                } else {
                    let rank: std::collections::BTreeMap<&Vec<u32>, u32> = blocks.keys().zip(0..).collect();
                    let expected: Vec<u32> = (0..ds.n).map(|r| tuple(r).map_or(NULL, |t| rank[&t])).collect();
                    assert_eq!(index.key, expected);
                    assert_eq!(index.offsets.len(), blocks.len() + 1);
                }
                for (r, &k) in index.key.iter().enumerate() {
                    if k != NULL {
                        let block = &index.members[index.offsets[k as usize] as usize..index.offsets[k as usize + 1] as usize];
                        assert_eq!(block, blocks[&tuple(r).unwrap()].as_slice());
                    }
                }
                assert_eq!(*index.offsets.last().unwrap() as usize, index.members.len());
                assert_eq!(index.members.len(), blocks.values().map(Vec::len).sum::<usize>());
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

    /// With values kept as stored (`raw`), a substring that starts past the
    /// end of a value is an empty string and such records block together, as
    /// in SQL; otherwise it is missing. Both ways of building an index
    /// (one key part, several packed parts) must agree.
    #[test]
    fn raw_substring_past_the_end_is_a_key() {
        let names = ["a", "b"];
        let a = [Some("abcd"), Some("ab"), Some("x"), Some("abzz"), Some("ab"), Some("q"), None, Some("yycd")];
        let table: Vec<Vec<Option<String>>> = a.iter().map(|v| vec![v.map(str::to_string), Some("k".to_string())]).collect();
        let substr = || KeyPart::Expr { column: "a".into(), prefix: None, substr: Some((2, 2)) };
        let rules: [BlockingRule; 2] = [vec![substr()], vec![KeyPart::Column("b".into()), substr()]];
        for raw in [false, true] {
            let mut ds = Dataset::from_table(&names, &table, &vec![0; table.len()]);
            ds.raw = raw;
            for rule in &rules {
                for max_bits in [63, 8] {
                    let index = BlockIndex::build_within(&ds, rule, max_bits).unwrap();
                    let scan = PairScan { ds: &ds, index: &index, earlier: &[], link_type: LinkType::DedupeOnly, max_block: None, sample: None };
                    let mut pairs = scan
                        .fold(
                            &NoGather,
                            Vec::new,
                            |v, _, _, _, a, b| v.push((a.min(b), a.max(b))),
                            |mut x, y| {
                                x.extend(y);
                                x
                            },
                        )
                        .unwrap_or_default();
                    pairs.sort_unstable();
                    // "cd" is shared by records 0 and 7 either way; the values
                    // of two characters or fewer share '' only when raw.
                    let expected: Vec<(u32, u32)> =
                        if raw { vec![(0, 7), (1, 2), (1, 4), (1, 5), (2, 4), (2, 5), (4, 5)] } else { vec![(0, 7)] };
                    assert_eq!(pairs, expected, "raw {raw}, rule {rule:?}, {max_bits} bits");
                }
            }
        }
    }
}

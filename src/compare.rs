//! Comparing a pair of records: one small integer (the level) per comparison.
//!
//! Internally a level index is `0..L` for the configured levels in order, `L`
//! for "else" and `L + 1` for "either side is null". The levels of all
//! comparisons pack into a single mixed-radix `pattern` number, so training
//! only has to keep a histogram of patterns rather than the pairs themselves.

use ahash::AHashMap;
use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::blocking::Gather;
use crate::config::{Level, Settings};
use crate::data::{ByteArena, Dataset, NULL};
use crate::metrics;

/// Cheap summary of one distinct value, enough to prove most non-matching
/// pairs dissimilar without looking at the strings themselves.
#[derive(Clone, Copy)]
struct Signature {
    /// How many of each character the value has, in unary ("thermometer")
    /// fields: ANDing two signatures and counting bits gives the number of
    /// characters the two values have in common, counted with multiplicity.
    counts: [u64; 4],
    /// First four characters, zero padded.
    prefix: u32,
    /// Length in characters.
    len: u8,
    /// False when the value is too long or overflowed a `counts` field; such
    /// values are never filtered.
    usable: bool,
}

impl Signature {
    /// Placeholder for a missing value; never filters anything.
    const NONE: Signature = Signature { counts: [0; 4], prefix: 0, len: 0, usable: false };

    /// Word, bit offset and capacity of the `counts` field for a character:
    /// letters hold up to 5, digits up to 8, and everything else shares four
    /// fields of 8. Sharing a field between characters only loosens the bounds.
    #[inline]
    fn field(c: u8) -> (usize, u32, u32) {
        let letter = |i: u8| match i {
            0..=11 => (0, i as u32 * 5, 5),
            12..=23 => (1, (i as u32 - 12) * 5, 5),
            _ => (2, (i as u32 - 24) * 5, 5),
        };
        match c {
            b'a'..=b'z' => letter(c - b'a'),
            b'A'..=b'Z' => letter(c - b'A'),
            b'0'..=b'5' => (2, 10 + (c - b'0') as u32 * 8, 8),
            b'6'..=b'9' => (3, (c - b'6') as u32 * 8, 8),
            _ => (3, 32 + (c & 3) as u32 * 8, 8),
        }
    }

    /// `text` holds one character per byte.
    fn new(text: &[u8]) -> Signature {
        let mut counts = [0u64; 4];
        let mut usable = text.len() < 255;
        for &c in text {
            let (word, offset, capacity) = Self::field(c);
            let mask = (1u64 << capacity) - 1;
            let field = (counts[word] >> offset) & mask;
            if field == mask {
                usable = false;
            }
            counts[word] |= ((field << 1) | 1) << offset;
        }
        let mut prefix = [0u8; 4];
        for (slot, &c) in prefix.iter_mut().zip(text) {
            *slot = c;
        }
        Signature { counts, prefix: u32::from_le_bytes(prefix), len: text.len().min(255) as u8, usable }
    }
}

/// What a pair's signatures prove about its strings.
struct Bounds {
    /// Any edit distance is at least this.
    min_edits: u32,
    /// Jaro similarity is at most this.
    max_jaro: f64,
    /// Jaro-Winkler similarity is at most this.
    max_jaro_winkler: f64,
}

impl Bounds {
    const NONE: Bounds = Bounds { min_edits: 0, max_jaro: 1.0, max_jaro_winkler: 1.0 };

    #[inline(always)]
    fn new(a: Signature, b: Signature) -> Bounds {
        if !(a.usable && b.usable) {
            return Bounds::NONE;
        }
        let common: u32 = a.counts.iter().zip(&b.counts).map(|(x, y)| (x & y).count_ones()).sum();
        let (la, lb) = (a.len as u32, b.len as u32);
        // Every character of the longer value without a partner costs an edit.
        let min_edits = la.max(lb) - common;
        // Jaro with every common character matched and none out of order.
        let m = common as f64;
        let max_jaro = if common == 0 { 0.0 } else { (m / la as f64 + m / lb as f64 + 1.0) / 3.0 };
        // Distinct values cannot agree on padding, so this is the true common prefix (capped at 4).
        let prefix = ((a.prefix ^ b.prefix).trailing_zeros() / 8).min(4);
        let max_jaro_winkler =
            if max_jaro <= 0.7 { max_jaro } else { max_jaro + prefix as f64 * 0.1 * (1.0 - max_jaro) };
        Bounds { min_edits, max_jaro, max_jaro_winkler }
    }
}

/// Slack when comparing a similarity bound with a threshold, so rounding in
/// the bound can never reject a pair the exact computation would accept.
const BOUND_SLACK: f64 = 1e-9;

/// How a comparison's fuzzy levels read their strings.
enum Text {
    /// No fuzzy levels.
    Unused,
    /// Every value is ASCII: the column's own bytes are one character each.
    Ascii,
    /// Every value fits Latin-1 (Western European accents): a transcoded copy
    /// with one character per byte.
    Latin1(ByteArena),
    /// Anything else goes through the slower `char`-based metrics.
    Wide,
}

struct Compiled {
    col: usize,
    levels: Vec<Level>,
    /// Largest Levenshtein threshold among the levels (distance is computed once, capped here).
    lev_max: u32,
    /// Numeric reading of each distinct value (NaN when it does not parse);
    /// empty unless a level needs it.
    numeric: Vec<f64>,
    text: Text,
    /// One per distinct value; empty when `text` is `Unused` or `Wide`.
    signatures: Vec<Signature>,
}

pub struct Comparer<'a> {
    ds: &'a Dataset,
    comps: Vec<Compiled>,
    /// Number of level indices per comparison, including else and null.
    pub radices: Vec<u64>,
    mults: Vec<u64>,
    pub n_patterns: u64,
    /// Turns the signature filter off (tests compare both paths).
    filter: bool,
    /// Position of each comparison's signature within a gathered record, if it has one.
    signature_slot: Vec<Option<usize>>,
    n_signatures: usize,
}

/// A block's records copied side by side: their rows and their signatures.
#[derive(Default)]
pub struct Gathered {
    rows: Vec<u32>,
    signatures: Vec<Signature>,
}

impl Gather for Comparer<'_> {
    type Local = Gathered;

    fn gather(&self, records: &[u32], local: &mut Gathered) {
        local.rows.clear();
        local.signatures.clear();
        for &r in records {
            let row = self.ds.row(r);
            local.rows.extend_from_slice(row);
            for (c, slot) in self.comps.iter().zip(&self.signature_slot) {
                if slot.is_some() {
                    let id = row[c.col];
                    local.signatures.push(if id == NULL { Signature::NONE } else { c.signatures[id as usize] });
                }
            }
        }
    }
}

/// Days since 1970-01-01 for a `YYYY-MM-DD` prefix.
fn parse_days(s: &str) -> f64 {
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return f64::NAN;
    }
    let num = |r: std::ops::Range<usize>| s.get(r).and_then(|t| t.parse::<i64>().ok());
    let (Some(y), Some(m), Some(d)) = (num(0..4), num(5..7), num(8..10)) else {
        return f64::NAN;
    };
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return f64::NAN;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) as f64
}

impl<'a> Comparer<'a> {
    pub fn new(ds: &'a Dataset, settings: &Settings) -> Result<Comparer<'a>> {
        let mut comps = Vec::new();
        for c in &settings.comparisons {
            let col = ds.column_index(&c.column)?;
            let wants_number = c.levels.iter().any(|l| matches!(l, Level::AbsDiff(_)));
            let wants_date = c.levels.iter().any(|l| matches!(l, Level::DaysWithin(_)));
            if wants_number && wants_date {
                bail!("comparison on {:?} mixes abs_diff and days_within", c.column);
            }
            let values = &ds.columns[col].values;
            let numeric = if wants_date {
                values.iter().map(parse_days).collect()
            } else if wants_number {
                values.iter().map(|v| v.parse::<f64>().unwrap_or(f64::NAN)).collect()
            } else {
                Vec::new()
            };
            let lev_max = c.levels.iter().filter_map(|l| if let Level::Levenshtein(n) = l { Some(*n) } else { None });

            let fuzzy = c.levels.iter().any(|l| {
                matches!(l, Level::Levenshtein(_) | Level::DamerauLevenshtein(_) | Level::Jaro(_) | Level::JaroWinkler(_))
            });
            let ids = 0..values.len() as u32;
            let text = if !fuzzy {
                Text::Unused
            } else if ids.clone().into_par_iter().all(|id| values.get(id).is_ascii()) {
                Text::Ascii
            } else if ids.clone().into_par_iter().all(|id| values.get(id).chars().all(|ch| (ch as u32) < 256)) {
                let mut latin1 = ByteArena::default();
                let mut buf = Vec::new();
                for v in values.iter() {
                    buf.clear();
                    buf.extend(v.chars().map(|ch| ch as u8));
                    latin1.push(&buf);
                }
                Text::Latin1(latin1)
            } else {
                Text::Wide
            };
            let signatures = match &text {
                Text::Ascii => ids.into_par_iter().map(|id| Signature::new(values.get(id).as_bytes())).collect(),
                Text::Latin1(arena) => ids.into_par_iter().map(|id| Signature::new(arena.get(id))).collect(),
                Text::Unused | Text::Wide => Vec::new(),
            };
            comps.push(Compiled {
                col,
                levels: c.levels.clone(),
                lev_max: lev_max.max().unwrap_or(0),
                numeric,
                text,
                signatures,
            });
        }
        let radices: Vec<u64> = comps.iter().map(|c| c.levels.len() as u64 + 2).collect();
        let mut mults = Vec::with_capacity(radices.len());
        let mut n_patterns = 1u64;
        for &r in &radices {
            mults.push(n_patterns);
            n_patterns = match n_patterns.checked_mul(r) {
                Some(n) => n,
                None => bail!("too many comparisons/levels: the pattern space overflows 64 bits"),
            };
        }
        let mut n_signatures = 0;
        let signature_slot = comps
            .iter()
            .map(|c| {
                (!c.signatures.is_empty()).then(|| {
                    n_signatures += 1;
                    n_signatures - 1
                })
            })
            .collect();
        Ok(Comparer { ds, comps, radices, mults, n_patterns, filter: true, signature_slot, n_signatures })
    }

    pub fn len(&self) -> usize {
        self.comps.len()
    }

    /// Dataset column read by comparison `k`.
    pub fn column(&self, k: usize) -> usize {
        self.comps[k].col
    }

    /// Level index of comparison `k` for two records' rows.
    #[inline(always)]
    pub fn level(&self, k: usize, row_a: &[u32], row_b: &[u32]) -> u8 {
        let c = &self.comps[k];
        let (a, b) = (row_a[c.col], row_b[c.col]);
        self.level_of(c, a, b, || {
            if c.signatures.is_empty() {
                Bounds::NONE
            } else {
                Bounds::new(c.signatures[a as usize], c.signatures[b as usize])
            }
        })
    }

    /// Like `level`, for records `i` and `j` of a gathered block.
    #[inline(always)]
    pub fn level_local(&self, k: usize, local: &Gathered, i: usize, j: usize) -> u8 {
        let c = &self.comps[k];
        let stride = self.ds.columns.len();
        let (a, b) = (local.rows[i * stride + c.col], local.rows[j * stride + c.col]);
        self.level_of(c, a, b, || match self.signature_slot[k] {
            Some(slot) => Bounds::new(
                local.signatures[i * self.n_signatures + slot],
                local.signatures[j * self.n_signatures + slot],
            ),
            None => Bounds::NONE,
        })
    }

    /// Level for two value ids; `bounds` is only consulted when the values
    /// are both present and differ.
    #[inline(always)]
    fn level_of(&self, c: &Compiled, a: u32, b: u32, bounds: impl FnOnce() -> Bounds) -> u8 {
        let n = c.levels.len() as u8;
        if a == NULL || b == NULL {
            return n + 1;
        }
        if a == b {
            // Identical values satisfy whatever the first level is.
            return 0;
        }
        self.level_of_distinct(c, a, b, bounds, |_| false).unwrap_or(n)
    }

    /// Level for two present, different values. `give_up(i)` is asked before
    /// level `i` is tested (and before settling on "else", `i == levels.len()`):
    /// when it says that neither level `i` nor any later one is of interest,
    /// the answer is `None` and the remaining metrics are not computed.
    #[inline(always)]
    fn level_of_distinct(
        &self,
        c: &Compiled,
        a: u32,
        b: u32,
        bounds: impl FnOnce() -> Bounds,
        give_up: impl Fn(usize) -> bool,
    ) -> Option<u8> {
        let n = c.levels.len() as u8;
        let bounds = if self.filter { bounds() } else { Bounds::NONE };
        let (mut jaro, mut jw) = (f64::NAN, f64::NAN);
        let (mut lev, mut dl) = (u32::MAX, u32::MAX);
        for (i, level) in c.levels.iter().enumerate() {
            if give_up(i) {
                return None;
            }
            let hit = match *level {
                Level::Exact => false,
                Level::Levenshtein(max) => {
                    bounds.min_edits <= max && {
                        if lev == u32::MAX {
                            lev = self.levenshtein(c, a, b);
                        }
                        lev <= max
                    }
                }
                Level::DamerauLevenshtein(max) => {
                    bounds.min_edits <= max && {
                        if dl == u32::MAX {
                            dl = self.damerau_levenshtein(c, a, b);
                        }
                        dl <= max
                    }
                }
                Level::Jaro(t) => {
                    bounds.max_jaro >= t - BOUND_SLACK && {
                        if jaro.is_nan() {
                            jaro = self.jaro(c, a, b);
                        }
                        jaro >= t
                    }
                }
                Level::JaroWinkler(t) => {
                    bounds.max_jaro_winkler >= t - BOUND_SLACK && {
                        if jw.is_nan() {
                            jw = self.jaro_winkler(c, a, b);
                        }
                        jw >= t
                    }
                }
                Level::AbsDiff(x) | Level::DaysWithin(x) => {
                    (c.numeric[a as usize] - c.numeric[b as usize]).abs() <= x
                }
            };
            if hit {
                return Some(i as u8);
            }
        }
        if give_up(n as usize) { None } else { Some(n) }
    }

    /// True when comparison `k` never runs a string metric: its level is
    /// settled by a few integer or float compares.
    pub fn is_cheap(&self, k: usize) -> bool {
        matches!(self.comps[k].text, Text::Unused)
    }

    /// Value ids of gathered records `i` and `j` in the column of comparison `k`.
    #[inline(always)]
    pub fn local_values(&self, k: usize, local: &Gathered, i: usize, j: usize) -> (u32, u32) {
        let stride = self.ds.columns.len();
        let col = self.comps[k].col;
        (local.rows[i * stride + col], local.rows[j * stride + col])
    }

    /// Like `level_local` for two present, different values, but gives up
    /// (returns `None`) as soon as `give_up` rules out every remaining level;
    /// see `level_of_distinct`.
    #[inline(always)]
    pub fn level_local_distinct(
        &self,
        k: usize,
        local: &Gathered,
        i: usize,
        j: usize,
        give_up: impl Fn(usize) -> bool,
    ) -> Option<u8> {
        let c = &self.comps[k];
        let (a, b) = self.local_values(k, local, i, j);
        self.level_of_distinct(
            c,
            a,
            b,
            || match self.signature_slot[k] {
                Some(slot) => Bounds::new(
                    local.signatures[i * self.n_signatures + slot],
                    local.signatures[j * self.n_signatures + slot],
                ),
                None => Bounds::NONE,
            },
            give_up,
        )
    }

    /// The two values as one-character-per-byte strings, when the column allows it.
    #[inline]
    fn bytes<'s>(&'s self, c: &'s Compiled, a: u32, b: u32) -> Option<(&'s [u8], &'s [u8])> {
        match &c.text {
            Text::Ascii => {
                let values = &self.ds.columns[c.col].values;
                Some((values.get(a).as_bytes(), values.get(b).as_bytes()))
            }
            Text::Latin1(arena) => Some((arena.get(a), arena.get(b))),
            Text::Unused | Text::Wide => None,
        }
    }

    #[inline]
    fn strs(&self, c: &Compiled, a: u32, b: u32) -> (&str, &str) {
        let values = &self.ds.columns[c.col].values;
        (values.get(a), values.get(b))
    }

    fn levenshtein(&self, c: &Compiled, a: u32, b: u32) -> u32 {
        match self.bytes(c, a, b) {
            Some((x, y)) => metrics::levenshtein_bounded_bytes(x, y, c.lev_max),
            None => {
                let (x, y) = self.strs(c, a, b);
                metrics::levenshtein_bounded_str(x, y, c.lev_max)
            }
        }
    }

    fn damerau_levenshtein(&self, c: &Compiled, a: u32, b: u32) -> u32 {
        match self.bytes(c, a, b) {
            Some((x, y)) => metrics::damerau_levenshtein_bytes(x, y),
            None => {
                let (x, y) = self.strs(c, a, b);
                metrics::damerau_levenshtein_str(x, y)
            }
        }
    }

    fn jaro(&self, c: &Compiled, a: u32, b: u32) -> f64 {
        match self.bytes(c, a, b) {
            Some((x, y)) => metrics::jaro_bytes(x, y),
            None => {
                let (x, y) = self.strs(c, a, b);
                metrics::jaro_str(x, y)
            }
        }
    }

    fn jaro_winkler(&self, c: &Compiled, a: u32, b: u32) -> f64 {
        match self.bytes(c, a, b) {
            Some((x, y)) => metrics::jaro_winkler_bytes(x, y),
            None => {
                let (x, y) = self.strs(c, a, b);
                metrics::jaro_winkler_str(x, y)
            }
        }
    }

    /// All comparisons' levels packed into one number.
    #[inline(always)]
    pub fn pattern(&self, a: u32, b: u32) -> u64 {
        let (row_a, row_b) = (self.ds.row(a), self.ds.row(b));
        let mut pattern = 0u64;
        for k in 0..self.comps.len() {
            pattern += self.level(k, row_a, row_b) as u64 * self.mults[k];
        }
        pattern
    }

    /// Like `pattern`, for records `i` and `j` of a gathered block.
    #[inline(always)]
    pub fn pattern_local(&self, local: &Gathered, i: usize, j: usize) -> u64 {
        let mut pattern = 0u64;
        for k in 0..self.comps.len() {
            pattern += self.level_local(k, local, i, j) as u64 * self.mults[k];
        }
        pattern
    }

    /// Value id of gathered record `i` in the column of comparison `k`.
    #[inline]
    pub fn local_value(&self, k: usize, local: &Gathered, i: usize) -> u32 {
        local.rows[i * self.ds.columns.len() + self.comps[k].col]
    }

    /// Unpacks a pattern into one level index per comparison.
    pub fn decode(&self, mut pattern: u64, out: &mut [u8]) {
        for (slot, &r) in out.iter_mut().zip(&self.radices) {
            *slot = (pattern % r) as u8;
            pattern /= r;
        }
    }
}

/// Histogram of comparison patterns.
pub enum PatternCounts {
    Dense(Vec<u64>),
    Sparse(AHashMap<u64, u64>),
}

impl PatternCounts {
    pub fn new(n_patterns: u64) -> PatternCounts {
        if n_patterns <= 1 << 20 {
            PatternCounts::Dense(vec![0; n_patterns as usize])
        } else {
            PatternCounts::Sparse(AHashMap::new())
        }
    }

    #[inline]
    pub fn add(&mut self, pattern: u64, count: u64) {
        match self {
            PatternCounts::Dense(v) => v[pattern as usize] += count,
            PatternCounts::Sparse(m) => *m.entry(pattern).or_insert(0) += count,
        }
    }

    pub fn merge(&mut self, other: PatternCounts) {
        match other {
            PatternCounts::Dense(v) => {
                for (p, c) in v.into_iter().enumerate() {
                    if c > 0 {
                        self.add(p as u64, c);
                    }
                }
            }
            PatternCounts::Sparse(m) => {
                for (p, c) in m {
                    self.add(p, c);
                }
            }
        }
    }

    /// `(pattern, count)` for every pattern seen at least once.
    pub fn nonzero(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = match self {
            PatternCounts::Dense(v) => {
                v.iter().enumerate().filter(|(_, c)| **c > 0).map(|(p, &c)| (p as u64, c)).collect()
            }
            PatternCounts::Sparse(m) => m.iter().map(|(&p, &c)| (p, c)).collect(),
        };
        out.sort_unstable();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Settings;

    /// The signature filter is an optimisation only: with it on, every pair
    /// must land on exactly the level it gets with it off.
    #[test]
    fn filter_never_changes_a_level() {
        let alphabets: [&[char]; 5] = [
            &['a', 'b', 'c', 'd', 'e', 'n', 'r', 's'],
            &['a', 'e', 'n', 'o', 'ñ', 'é', 'ü', 's'], // Latin-1
            &['a', 'b', '1', '2', '3', '-', '@', '.'],
            &['0', '1', '9', '-'],
            &['a', 'b', 'ł', '日', 'e', 'n'], // beyond Latin-1
        ];
        let mut seed = 7u64;
        let mut next = move |n: u64| {
            seed = crate::blocking::mix64(seed);
            seed % n
        };
        for alphabet in alphabets {
            let values: Vec<String> = (0..400)
                .map(|_| {
                    let max_len = if next(10) == 0 { 30 } else { 9 };
                    let len = 1 + next(max_len);
                    (0..len).map(|_| alphabet[next(alphabet.len() as u64) as usize]).collect()
                })
                .collect();
            let ds = Dataset::from_values("v", &values);
            let settings: Settings = serde_json::from_value(serde_json::json!({
                "blocking_rules": [["v"]],
                "comparisons": [
                    {"column": "v", "levels": ["exact", {"jaro_winkler": 0.92}, {"jaro_winkler": 0.8}, {"levenshtein": 3}]},
                    {"column": "v", "levels": [{"levenshtein": 1}, {"levenshtein": 2}, {"jaro": 0.75}, {"damerau_levenshtein": 3}]},
                    {"column": "v", "levels": [{"damerau_levenshtein": 1}, {"jaro": 0.9}, {"jaro_winkler": 0.7}]},
                ],
            }))
            .unwrap();
            let fast = Comparer::new(&ds, &settings).unwrap();
            let mut slow = Comparer::new(&ds, &settings).unwrap();
            slow.filter = false;
            // The gathered-block path must agree with the direct path too.
            let everyone: Vec<u32> = (0..ds.n as u32).collect();
            let mut local = Gathered::default();
            fast.gather(&everyone, &mut local);
            let mut filtered_out = 0;
            for a in 0..ds.n as u32 {
                for b in a + 1..ds.n as u32 {
                    let (ra, rb) = (ds.row(a), ds.row(b));
                    for k in 0..fast.len() {
                        let level = fast.level(k, ra, rb);
                        assert_eq!(level, slow.level(k, ra, rb), "{:?} vs {:?}", values[a as usize], values[b as usize]);
                        assert_eq!(level, fast.level_local(k, &local, a as usize, b as usize));
                        filtered_out += (level as usize == settings.comparisons[k].levels.len()) as u32;
                    }
                    assert_eq!(fast.pattern(a, b), fast.pattern_local(&local, a as usize, b as usize));
                }
            }
            assert!(filtered_out > 0);
        }
    }

    #[test]
    fn dates_to_days() {
        assert_eq!(parse_days("1970-01-01"), 0.0);
        assert_eq!(parse_days("1970-01-02"), 1.0);
        assert_eq!(parse_days("2000-03-01"), 11017.0);
        assert_eq!(parse_days("1969-12-31"), -1.0);
        assert_eq!(parse_days("2024-02-29 10:00:00"), 19782.0);
        assert!(parse_days("12/01/1990").is_nan());
        assert!(parse_days("1990-13-01").is_nan());
    }
}

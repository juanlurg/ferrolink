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
use crate::config::{Level, LinkType, Settings};
use crate::data::{ByteArena, Dataset, NULL, Stored};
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

/// What a pair's signatures prove about its strings. The bounds themselves
/// are worked out on demand: most comparisons only ever ask for one of them.
struct Bounds {
    /// False when either signature is unusable; nothing is ruled out then.
    usable: bool,
    /// Characters the two values have in common, counted with multiplicity.
    common: u32,
    la: u32,
    lb: u32,
    /// Bytes where the two prefixes differ.
    prefix_diff: u32,
}

impl Bounds {
    const NONE: Bounds = Bounds { usable: false, common: 0, la: 0, lb: 0, prefix_diff: 0 };

    #[inline(always)]
    fn new(a: &Signature, b: &Signature) -> Bounds {
        if !(a.usable && b.usable) {
            return Bounds::NONE;
        }
        let common: u32 = a.counts.iter().zip(&b.counts).map(|(x, y)| (x & y).count_ones()).sum();
        Bounds { usable: true, common, la: a.len as u32, lb: b.len as u32, prefix_diff: a.prefix ^ b.prefix }
    }

    /// Any edit distance is at least this: every character of the longer
    /// value without a partner costs an edit.
    #[inline(always)]
    fn min_edits(&self) -> u32 {
        if self.usable { self.la.max(self.lb) - self.common } else { 0 }
    }

    /// Jaro similarity is at most this: every common character matched and
    /// none out of order.
    #[inline(always)]
    fn max_jaro(&self) -> f64 {
        if !self.usable {
            return 1.0;
        }
        let m = self.common as f64;
        if self.common == 0 { 0.0 } else { (m / self.la as f64 + m / self.lb as f64 + 1.0) / 3.0 }
    }

    /// Jaro-Winkler similarity is at most this.
    #[inline(always)]
    fn max_jaro_winkler(&self) -> f64 {
        if !self.usable {
            return 1.0;
        }
        let max_jaro = self.max_jaro();
        // Distinct values cannot agree on padding, so this is the true common prefix (capped at 4).
        let prefix = (self.prefix_diff.trailing_zeros() / 8).min(4);
        if max_jaro <= 0.7 { max_jaro } else { max_jaro + prefix as f64 * 0.1 * (1.0 - max_jaro) }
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
    /// Per distinct value: counts as missing for this comparison. Empty when unused.
    invalid: Vec<bool>,
    text: Text,
    /// One per distinct value; empty when `text` is `Unused` or `Wide`.
    signatures: Vec<Signature>,
    /// Every level is `exact`: two different values always land on "else".
    exact_only: bool,
    /// What a pair's bounds must allow for any level to be possible at all.
    loosest: Loosest,
}

impl Compiled {
    /// `id`, or `NULL` when that value counts as missing for this comparison.
    /// Every path that compares in bulk reads its values through this, so a
    /// value that is not a date is treated exactly like an absent one.
    #[inline(always)]
    fn present(&self, id: u32) -> u32 {
        if id != NULL && !self.invalid.is_empty() && self.invalid[id as usize] { NULL } else { id }
    }
}

/// The most lenient threshold of each kind among a comparison's levels. A
/// pair whose bounds fall short of all of them is "else" without looking at
/// the levels one by one.
struct Loosest {
    /// False when some level cannot be ruled out by bounds (numeric levels).
    bounded: bool,
    /// Largest edit-distance threshold, if any level has one.
    edits: Option<u32>,
    /// Smallest Jaro threshold.
    jaro: Option<f64>,
    /// Smallest Jaro-Winkler threshold.
    jaro_winkler: Option<f64>,
}

impl Loosest {
    fn new(levels: &[Level]) -> Loosest {
        let mut loosest = Loosest { bounded: true, edits: None, jaro: None, jaro_winkler: None };
        for level in levels {
            match *level {
                Level::Exact => {}
                Level::Levenshtein(max) | Level::DamerauLevenshtein(max) => {
                    loosest.edits = Some(loosest.edits.map_or(max, |m| m.max(max)));
                }
                Level::Jaro(t) => loosest.jaro = Some(loosest.jaro.map_or(t, |m| m.min(t))),
                Level::JaroWinkler(t) => loosest.jaro_winkler = Some(loosest.jaro_winkler.map_or(t, |m| m.min(t))),
                Level::AbsDiff(_) | Level::DaysWithin(_) => loosest.bounded = false,
            }
        }
        loosest
    }

    /// True when `bounds` rule out every level.
    #[inline(always)]
    fn rules_out(&self, bounds: &Bounds) -> bool {
        self.bounded
            && bounds.usable
            && self.edits.is_none_or(|max| bounds.min_edits() > max)
            && self.jaro.is_none_or(|t| bounds.max_jaro() < t - BOUND_SLACK)
            && self.jaro_winkler.is_none_or(|t| bounds.max_jaro_winkler() < t - BOUND_SLACK)
    }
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

/// A block's records copied into contiguous memory, one array per
/// comparison, so a record can be compared with all the records after it in
/// one sweep per comparison.
#[derive(Default)]
pub struct Gathered {
    /// `values[k][i]`: value id of record `i` in the column of comparison `k`;
    /// `NULL` also for a value that counts as missing for that comparison.
    values: Vec<Vec<u32>>,
    /// `signatures[slot][i]` for the comparisons that have signatures.
    signatures: Vec<Vec<Signature>>,
}

impl Gather for Comparer<'_> {
    type Local = Gathered;

    fn gather(&self, records: &[u32], local: &mut Gathered) {
        local.values.resize_with(self.comps.len(), Vec::new);
        local.signatures.resize_with(self.n_signatures, Vec::new);
        for v in &mut local.values {
            v.clear();
            v.reserve(records.len());
        }
        for v in &mut local.signatures {
            v.clear();
            v.reserve(records.len());
        }
        // One tight pass per array, each a run of loads that do not depend on
        // one another, so that cache misses on scattered records overlap.
        let stride = self.ds.columns.len();
        let rows = &self.ds.rows[..];
        for (values, c) in local.values.iter_mut().zip(&self.comps) {
            let col = c.col;
            if c.invalid.is_empty() {
                values.extend(records.iter().map(|&r| rows[r as usize * stride + col]));
            } else {
                values.extend(records.iter().map(|&r| c.present(rows[r as usize * stride + col])));
            }
        }
        for (k, c) in self.comps.iter().enumerate() {
            if let Some(slot) = self.signature_slot[k] {
                let table = &c.signatures[..];
                local.signatures[slot]
                    .extend(local.values[k].iter().map(|&id| if id == NULL { Signature::NONE } else { table[id as usize] }));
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

/// Days since 1970-01-01 for a value DuckDB's `try_strptime(v, '%Y-%m-%d')`
/// accepts, NaN otherwise: optional ASCII whitespace around
/// `Y{1,4}-M{1,2}-D{1,2}` naming a real (proleptic Gregorian) date.
pub fn parse_days_strict(s: &str) -> f64 {
    let s = s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'));
    let mut parts = s.split('-');
    let (Some(y), Some(m), Some(d), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return f64::NAN;
    };
    let field = |t: &str, max_len: usize| -> Option<i64> {
        (!t.is_empty() && t.len() <= max_len && t.bytes().all(|b| b.is_ascii_digit())).then(|| t.parse().ok()).flatten()
    };
    let (Some(y), Some(m), Some(d)) = (field(y, 4), field(m, 2), field(d, 2)) else {
        return f64::NAN;
    };
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let month_len = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => 28 + leap as i64,
        _ => return f64::NAN,
    };
    if d < 1 || d > month_len {
        return f64::NAN;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) as f64
}

/// 2^53: every integer of smaller magnitude is a 64-bit float, and their
/// differences are exact.
const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_992.0;

/// With `raw_values` the promise is SQL (Splink/DuckDB) semantics, and the
/// model file cannot show everything that promise depends on. This refuses
/// the inputs for which ferrolink would score differently from Splink.
fn check_raw_input(ds: &Dataset, settings: &Settings) -> Result<()> {
    // When records are linked across sources, Splink takes each record's
    // source from the source-dataset column if the input has one, and from
    // the input table otherwise. ferrolink always uses the --input file.
    let source_column = settings.source_dataset_column.as_deref().unwrap_or("source_dataset");
    if settings.link_type != LinkType::DedupeOnly && ds.input_columns.iter().any(|name| name == source_column) {
        bail!(
            "link_type is {} and the input has a column {source_column:?}: Splink would take each record's source from that \
             column, ferrolink takes it from the --input file the record is in, so different pairs would be compared. Drop or \
             rename {source_column:?} in the input, or split the data into one --input file per source (raw_values is on: \
             scores are meant to equal Splink's)",
            match settings.link_type {
                LinkType::LinkOnly => "link_only",
                _ => "link_and_dedupe",
            }
        );
    }
    for c in &settings.comparisons {
        let column = &ds.columns[ds.column_index(&c.column)?];
        // Splink reads a `tf_<column>` column of the input in place of the
        // frequencies it would compute.
        let tf_column = format!("tf_{}", c.column);
        if c.term_frequency && ds.input_columns.iter().any(|name| *name == tf_column) {
            bail!(
                "comparison on {:?} uses term frequencies and the input has a column {tf_column:?}: Splink would take the \
                 frequencies from that column, ferrolink computes them from the data, so the scores would differ. Drop or \
                 rename {tf_column:?} in the input (raw_values is on: scores are meant to equal Splink's)",
                c.column
            );
        }
        if !c.levels.iter().any(|l| matches!(l, Level::AbsDiff(_))) {
            continue;
        }
        // Splink subtracts in the column's own type; ferrolink in 64-bit
        // floats. The two agree for integers and doubles only.
        let numbers = || column.values.iter().map(|v| (v, v.parse::<f64>().unwrap_or(f64::NAN)));
        match column.stored {
            Stored::Double => {}
            Stored::Integer | Stored::Csv => {
                if let Some((v, _)) = numbers().find(|(_, x)| !x.is_finite()) {
                    bail!(
                        "comparison on {:?} has abs_diff levels but the value {v:?} is not a number; with raw_values the \
                         column must hold numbers only (Splink subtracts the values as numbers)",
                        c.column
                    );
                }
                if let Some((v, _)) = numbers().find(|(_, x)| x.abs() >= MAX_EXACT_INTEGER) {
                    bail!(
                        "comparison on {:?} has abs_diff levels and the value {v} is not below 2^53 in magnitude, where ferrolink's 64-bit \
                         floating-point subtraction is no longer exact (raw_values is on: scores are meant to equal Splink's)",
                        c.column
                    );
                }
            }
            Stored::Text | Stored::Other => bail!(
                "comparison on {:?} has abs_diff levels but the column is stored as {}. With raw_values, abs_diff is \
                 supported on signed integer and DOUBLE columns only: Splink subtracts in the column's own type (FLOAT, \
                 DECIMAL, DATE, ...), ferrolink in 64-bit floats, and pairs on a threshold would score differently. Cast \
                 the column to DOUBLE (or an integer type) in the input",
                c.column,
                column.stored_as
            ),
        }
    }
    Ok(())
}

/// With `raw_values`: the first value of the column for which two records
/// holding that same value would NOT land on the comparison's first level in
/// SQL. ferrolink puts identical values on the first level without evaluating
/// it, so such a value must not occur.
fn identical_values_missing_first_level<'v>(
    level: &Level,
    values: &'v crate::data::StrArena,
    numeric: &[f64],
    invalid_as_null: bool,
) -> Option<&'v str> {
    let fails = |(id, v): &(usize, &str)| -> bool {
        match *level {
            // Equal strings are zero edits apart.
            Level::Exact | Level::Levenshtein(_) | Level::DamerauLevenshtein(_) => false,
            // DuckDB's jaro(_winkler)_similarity is 1 for equal strings, except 0 for two empty ones.
            Level::Jaro(t) | Level::JaroWinkler(t) => !(if v.is_empty() { 0.0 } else { 1.0 } >= t),
            // inf - inf and NaN - NaN are NaN, which is not below any threshold.
            Level::AbsDiff(x) => !(numeric[*id].is_finite() && 0.0 <= x),
            // A value that is not a date makes the difference NULL (unless it counts as missing anyway).
            Level::DaysWithin(x) => !((!numeric[*id].is_nan() || invalid_as_null) && 0.0 <= x),
        }
    };
    values.iter().enumerate().find(fails).map(|(_, v)| v)
}

impl<'a> Comparer<'a> {
    pub fn new(ds: &'a Dataset, settings: &Settings) -> Result<Comparer<'a>> {
        if ds.raw {
            check_raw_input(ds, settings)?;
        }
        let mut comps = Vec::new();
        for c in &settings.comparisons {
            let col = ds.column_index(&c.column)?;
            let wants_number = c.levels.iter().any(|l| matches!(l, Level::AbsDiff(_)));
            let wants_date = c.levels.iter().any(|l| matches!(l, Level::DaysWithin(_)));
            if wants_number && wants_date {
                bail!("comparison on {:?} mixes abs_diff and days_within", c.column);
            }
            let values = &ds.columns[col].values;
            let numeric: Vec<f64> = if c.strict_dates {
                values.iter().map(parse_days_strict).collect()
            } else if wants_date {
                values.iter().map(parse_days).collect()
            } else if wants_number {
                values.iter().map(|v| v.parse::<f64>().unwrap_or(f64::NAN)).collect()
            } else {
                Vec::new()
            };
            if ds.raw {
                if let Some(v) = identical_values_missing_first_level(&c.levels[0], values, &numeric, c.invalid_dates_as_null) {
                    let why = match c.levels[0] {
                        Level::Jaro(_) | Level::JaroWinkler(_) => {
                            "DuckDB's similarity of two empty strings is 0, and no pair reaches a threshold above 1"
                        }
                        Level::DaysWithin(_) => {
                            "the difference of two values that are not dates is NULL (and nothing is below a negative threshold)"
                        }
                        _ => "the difference of two infinite or not-a-number values is not below any threshold",
                    };
                    bail!(
                        "comparison on {:?}: its first level is `{}`, and two records that both hold the value {v:?} do not \
                         satisfy it in Splink ({why}). ferrolink puts identical values on the first level without evaluating \
                         it, so this model would not be scored exactly as Splink scores it (raw_values is on). Put an exact \
                         match level first{}",
                        c.column,
                        c.levels[0].label(),
                        if matches!(c.levels[0], Level::DaysWithin(_)) { ", or use invalid_dates_as_null" } else { "" }
                    );
                }
            }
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
                invalid: if c.invalid_dates_as_null { numeric.iter().map(|x| x.is_nan()).collect() } else { Vec::new() },
                numeric,
                text,
                signatures,
                exact_only: c.levels.iter().all(|l| *l == Level::Exact),
                loosest: Loosest::new(&c.levels),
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
        let (a, b) = (c.present(row_a[c.col]), c.present(row_b[c.col]));
        self.level_of(c, a, b, || {
            if c.signatures.is_empty() {
                Bounds::NONE
            } else {
                Bounds::new(&c.signatures[a as usize], &c.signatures[b as usize])
            }
        })
    }

    /// Like `level`, for records `i` and `j` of a gathered block.
    #[inline(always)]
    pub fn level_local(&self, k: usize, local: &Gathered, i: usize, j: usize) -> u8 {
        let c = &self.comps[k];
        let (a, b) = self.local_values(k, local, i, j);
        self.level_of(c, a, b, || match self.signature_slot[k] {
            Some(slot) => Bounds::new(&local.signatures[slot][i], &local.signatures[slot][j]),
            None => Bounds::NONE,
        })
    }

    /// Adds `level * weight of comparison k in the pattern` to `patterns[t]`
    /// for gathered record `i` against record `i + 1 + t`, for every record
    /// after `i` and before `end`. Pairs flagged in `skip` may be left untouched.
    #[inline(always)]
    pub fn add_levels_row(&self, k: usize, local: &Gathered, i: usize, end: usize, skip: Option<&[u8]>, patterns: &mut [u64]) {
        let c = &self.comps[k];
        let mult = self.mults[k];
        let values = &local.values[k];
        let a = values[i];
        let rest = &values[i + 1..end];
        let n = c.levels.len() as u64;
        let (on_null, on_else) = ((n + 1) * mult, n * mult);
        if a == NULL {
            for p in patterns.iter_mut() {
                *p += on_null;
            }
            return;
        }
        if c.exact_only {
            for (p, &b) in patterns.iter_mut().zip(rest) {
                *p += if b == a {
                    0
                } else if b == NULL {
                    on_null
                } else {
                    on_else
                };
            }
            return;
        }
        let signatures = self.signature_slot[k].map(|slot| &local.signatures[slot][i..end]);
        for (t, (p, &b)) in patterns.iter_mut().zip(rest).enumerate() {
            if b == a {
                continue;
            }
            if b == NULL {
                *p += on_null;
                continue;
            }
            if skip.is_some_and(|s| s[t] != 0) {
                continue;
            }
            let level = self.level_of_distinct(
                c,
                a,
                b,
                || match signatures {
                    Some(s) => Bounds::new(&s[0], &s[t + 1]),
                    None => Bounds::NONE,
                },
                |_| false,
            );
            *p += level.unwrap_or(n as u8) as u64 * mult;
        }
    }

    /// Value ids of `records` in the column of comparison `k`, appended to
    /// `out`; `NULL` also for a value that counts as missing for the comparison.
    pub fn gather_values(&self, k: usize, records: &[u32], out: &mut Vec<u32>) {
        let stride = self.ds.columns.len();
        let rows = &self.ds.rows[..];
        let c = &self.comps[k];
        let col = c.col;
        if c.invalid.is_empty() {
            out.extend(records.iter().map(|&r| rows[r as usize * stride + col]));
        } else {
            out.extend(records.iter().map(|&r| c.present(rows[r as usize * stride + col])));
        }
    }

    /// Adds `level * weight of comparison k in the pattern` to `patterns[t]`
    /// for the value ids `values[2 * t]` and `values[2 * t + 1]`: a list of
    /// unrelated pairs. Signatures are read in place; in a loop this tight the
    /// CPU overlaps the cache misses of neighbouring pairs by itself.
    #[inline(always)]
    pub fn add_levels_pairs(&self, k: usize, values: &[u32], patterns: &mut [u64]) {
        let c = &self.comps[k];
        let mult = self.mults[k];
        let n = c.levels.len() as u64;
        let (on_null, on_else) = ((n + 1) * mult, n * mult);
        let values = values.chunks_exact(2);
        if c.exact_only {
            for (p, pair) in patterns.iter_mut().zip(values) {
                let (a, b) = (pair[0], pair[1]);
                *p += if a == NULL || b == NULL {
                    on_null
                } else if a == b {
                    0
                } else {
                    on_else
                };
            }
            return;
        }
        let signatures = &c.signatures[..];
        for (p, pair) in patterns.iter_mut().zip(values) {
            let (a, b) = (pair[0], pair[1]);
            if a == NULL || b == NULL {
                *p += on_null;
                continue;
            }
            if a == b {
                continue;
            }
            let level = self.level_of_distinct(
                c,
                a,
                b,
                || {
                    if signatures.is_empty() {
                        Bounds::NONE
                    } else {
                        Bounds::new(&signatures[a as usize], &signatures[b as usize])
                    }
                },
                |_| false,
            );
            *p += level.unwrap_or(n as u8) as u64 * mult;
        }
    }

    /// For gathered record `i` against every record after it and before
    /// `end`: adds `same` to `sums[t]` where record `i + 1 + t` has the same
    /// value in the column of comparison `k`, `distinct` where it has a
    /// different one, and nothing where it has none. Record `i` itself must
    /// have a value.
    #[inline(always)]
    pub fn add_weights_row(&self, k: usize, local: &Gathered, i: usize, end: usize, same: f64, distinct: f64, sums: &mut [f64]) {
        let values = &local.values[k];
        let a = values[i];
        for (s, &b) in sums.iter_mut().zip(&values[i + 1..end]) {
            *s += if b == a {
                same
            } else if b == NULL {
                0.0
            } else {
                distinct
            };
        }
    }

    /// Whether `rule_out_row` can do anything for comparison `k`: it has
    /// signatures and every level can be ruled out by them.
    pub fn can_rule_out(&self, k: usize) -> bool {
        self.signature_slot[k].is_some() && self.comps[k].loosest.bounded && self.filter
    }

    /// For gathered record `i` against every record after it and before
    /// `end`, looking only at pairs with `sums[t] >= cut`: where the two
    /// values of comparison `k` differ and their signatures rule out every
    /// level (so the pair is "else" there), adds `delta` to `sums[t]` and
    /// sets `bit` in `known[t]`. Needs `can_rule_out(k)` and a value in
    /// record `i`.
    #[inline(always)]
    pub fn rule_out_row(
        &self,
        k: usize,
        local: &Gathered,
        i: usize,
        end: usize,
        cut: f64,
        delta: f64,
        bit: u32,
        sums: &mut [f64],
        known: &mut [u32],
    ) {
        let c = &self.comps[k];
        let Some(slot) = self.signature_slot[k] else { return };
        let values = &local.values[k][i..end];
        let signatures = &local.signatures[slot][i..end];
        let (a, signature) = (values[0], &signatures[0]);
        let candidates = values[1..].iter().zip(&signatures[1..]);
        for ((sum, known), (&b, other)) in sums.iter_mut().zip(known.iter_mut()).zip(candidates) {
            if *sum < cut || b == a || b == NULL {
                continue;
            }
            if c.loosest.rules_out(&Bounds::new(signature, other)) {
                *sum += delta;
                *known |= bit;
            }
        }
    }

    /// Whether every level of comparison `k` is `exact`.
    pub fn is_exact_only(&self, k: usize) -> bool {
        self.comps[k].exact_only
    }

    /// Level for two value ids; `bounds` is only consulted when the values
    /// are both present and differ.
    #[inline(always)]
    fn level_of(&self, c: &Compiled, a: u32, b: u32, bounds: impl FnOnce() -> Bounds) -> u8 {
        let n = c.levels.len() as u8;
        // Values that count as missing for the comparison arrive as `NULL`
        // (see `Compiled::present`).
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
    /// the answer is `None` and the remaining metrics are not computed. Once
    /// it has said so for a level it must say so for every later one.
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
        if give_up(0) {
            return None;
        }
        let bounds = if self.filter { bounds() } else { Bounds::NONE };
        // The common case: nothing but "else" is possible. (`give_up` only
        // ever goes from false to true as the level index grows, so asking it
        // about "else" alone gives the same answer as asking level by level.)
        if c.loosest.rules_out(&bounds) {
            return if give_up(n as usize) { None } else { Some(n) };
        }
        let (mut max_jaro, mut max_jw) = (f64::NAN, f64::NAN);
        let (mut jaro, mut jw) = (f64::NAN, f64::NAN);
        let (mut lev, mut dl) = (u32::MAX, u32::MAX);
        for (i, level) in c.levels.iter().enumerate() {
            if give_up(i) {
                return None;
            }
            let hit = match *level {
                Level::Exact => false,
                Level::Levenshtein(max) => {
                    bounds.min_edits() <= max && {
                        if lev == u32::MAX {
                            lev = self.levenshtein(c, a, b);
                        }
                        lev <= max
                    }
                }
                Level::DamerauLevenshtein(max) => {
                    bounds.min_edits() <= max && {
                        if dl == u32::MAX {
                            dl = self.damerau_levenshtein(c, a, b);
                        }
                        dl <= max
                    }
                }
                Level::Jaro(t) => {
                    if max_jaro.is_nan() {
                        max_jaro = bounds.max_jaro();
                    }
                    max_jaro >= t - BOUND_SLACK && {
                        if jaro.is_nan() {
                            jaro = self.jaro(c, a, b);
                        }
                        jaro >= t
                    }
                }
                Level::JaroWinkler(t) => {
                    if max_jw.is_nan() {
                        max_jw = bounds.max_jaro_winkler();
                    }
                    max_jw >= t - BOUND_SLACK && {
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
        let values = &local.values[k];
        (values[i], values[j])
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
                Some(slot) => Bounds::new(&local.signatures[slot][i], &local.signatures[slot][j]),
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
    #[cfg(test)]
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
        local.values[k][i]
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

    /// Counts one pair for each of `patterns`, leaving out those flagged in `skip`.
    #[inline(always)]
    pub fn add_all(&mut self, patterns: &[u64], skip: Option<&[u8]>) {
        match (self, skip) {
            (PatternCounts::Dense(v), None) => {
                for &p in patterns {
                    v[p as usize] += 1;
                }
            }
            (counts, None) => {
                for &p in patterns {
                    counts.add(p, 1);
                }
            }
            (counts, Some(skip)) => {
                for (&p, &s) in patterns.iter().zip(skip) {
                    if s == 0 {
                        counts.add(p, 1);
                    }
                }
            }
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
                // The row-at-a-time path must agree as well, with and without a skip mask.
                let candidates = ds.n - a as usize - 1;
                let skip: Vec<u8> = (0..candidates).map(|t| (crate::blocking::mix64(a as u64 * 1000 + t as u64) % 3 == 0) as u8).collect();
                let mut row = vec![0u64; candidates];
                let mut row_skipping = vec![0u64; candidates];
                for k in 0..fast.len() {
                    fast.add_levels_row(k, &local, a as usize, ds.n, None, &mut row);
                    fast.add_levels_row(k, &local, a as usize, ds.n, Some(&skip), &mut row_skipping);
                }
                for t in 0..candidates {
                    let expected = fast.pattern(a, a + 1 + t as u32);
                    assert_eq!(row[t], expected);
                    assert!(skip[t] != 0 || row_skipping[t] == expected);
                }
            }
            // And so must the list-of-pairs path.
            let listed: Vec<u32> = (0..2000).map(|_| next(ds.n as u64) as u32).collect();
            let mut patterns = vec![0u64; listed.len() / 2];
            for k in 0..fast.len() {
                let mut values = Vec::new();
                fast.gather_values(k, &listed, &mut values);
                fast.add_levels_pairs(k, &values, &mut patterns);
            }
            for (pair, &pattern) in listed.chunks_exact(2).zip(&patterns) {
                assert_eq!(pattern, fast.pattern(pair[0], pair[1]));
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
        assert_eq!(parse_days_strict("2000-03-01"), 11017.0);
        assert_eq!(parse_days_strict(" 2000-3-1\t"), 11017.0);
        assert_eq!(parse_days_strict("0-1-1"), -719528.0);
        for bad in ["2021-02-29", "2020-02-05x", "2020-02-05T00:00:00", "02020-01-01", "2020-001-01", "+2020-01-01", "2020-01", ""] {
            assert!(parse_days_strict(bad).is_nan(), "{bad}");
        }
    }

    /// Strict dates: a value that is not a real date is missing (with
    /// `invalid_dates_as_null`) or within no number of days of anything
    /// (without). Every path must agree with the obvious reading of the two
    /// strings: per pair, gathered, a row at a time and a list of pairs.
    #[test]
    fn strict_dates_agree_on_every_path() {
        let pool = [
            "1990-01-01", "1990-01-20", "1990-1-20", "1990-02-30", "1990-03-01x", "nope", "1991-01-01",
            "1990-01-01T00:00:00", "2000-02-29", "2000-03-01", "1990-01-02", "19900101", "1990-01-01 10:00:00",
        ];
        let mut seed = 5u64;
        let mut next = move |n: u64| {
            seed = crate::blocking::mix64(seed);
            seed % n
        };
        let table: Vec<Vec<Option<String>>> =
            (0..300).map(|_| vec![(next(8) != 0).then(|| pool[next(pool.len() as u64) as usize].to_string())]).collect();
        let ds = Dataset::from_table(&["d"], &table, &vec![0; table.len()]);
        let settings: Settings = serde_json::from_value(serde_json::json!({
            "blocking_rules": [["d"]],
            "comparisons": [
                {"column": "d", "strict_dates": true, "invalid_dates_as_null": true, "levels": ["exact", {"days_within": 1}, {"days_within": 40}]},
                {"column": "d", "strict_dates": true, "levels": ["exact", {"days_within": 1}, {"days_within": 40}]},
                {"column": "d", "strict_dates": true, "invalid_dates_as_null": true, "levels": [{"levenshtein": 1}, {"days_within": 40}]},
                {"column": "d", "strict_dates": true, "invalid_dates_as_null": true, "levels": ["exact"]},
                {"column": "d", "levels": ["exact", {"days_within": 40}]},
            ],
        }))
        .unwrap();
        let cmp = Comparer::new(&ds, &settings).unwrap();
        let expected = |k: usize, a: u32, b: u32| -> u8 {
            let c = &settings.comparisons[k];
            let n = c.levels.len() as u8;
            let (Some(x), Some(y)) = (&table[a as usize][0], &table[b as usize][0]) else { return n + 1 };
            let days = |v: &str| if c.strict_dates { parse_days_strict(v) } else { parse_days(v) };
            let (dx, dy) = (days(x), days(y));
            if c.invalid_dates_as_null && (dx.is_nan() || dy.is_nan()) {
                return n + 1;
            }
            if x == y {
                return 0;
            }
            for (i, level) in c.levels.iter().enumerate() {
                let hit = match *level {
                    Level::Exact => false,
                    Level::DaysWithin(max) => (dx - dy).abs() <= max,
                    Level::Levenshtein(max) => metrics::levenshtein_bounded_str(x, y, 1000) <= max,
                    _ => unreachable!(),
                };
                if hit {
                    return i as u8;
                }
            }
            n
        };
        let everyone: Vec<u32> = (0..ds.n as u32).collect();
        let mut local = Gathered::default();
        cmp.gather(&everyone, &mut local);
        // [missing because invalid, same invalid value on both sides, within days]
        let mut seen = [0u32; 3];
        for a in 0..ds.n as u32 {
            let candidates = ds.n - a as usize - 1;
            let skip: Vec<u8> = (0..candidates).map(|t| (crate::blocking::mix64(a as u64 * 977 + t as u64) % 3 == 0) as u8).collect();
            let mut row = vec![0u64; candidates];
            let mut row_skipping = vec![0u64; candidates];
            for k in 0..cmp.len() {
                cmp.add_levels_row(k, &local, a as usize, ds.n, None, &mut row);
                cmp.add_levels_row(k, &local, a as usize, ds.n, Some(&skip), &mut row_skipping);
            }
            for b in a + 1..ds.n as u32 {
                let mut pattern = 0u64;
                for k in 0..cmp.len() {
                    let want = expected(k, a, b);
                    assert_eq!(cmp.level(k, ds.row(a), ds.row(b)), want, "comparison {k}: {:?} vs {:?}", table[a as usize][0], table[b as usize][0]);
                    assert_eq!(cmp.level_local(k, &local, a as usize, b as usize), want);
                    pattern += want as u64 * cmp.mults[k];
                    if k == 0 {
                        let both = table[a as usize][0].is_some() && table[b as usize][0].is_some();
                        let n = settings.comparisons[0].levels.len() as u8;
                        seen[0] += (both && want == n + 1) as u32;
                        seen[1] += (both && want == n + 1 && table[a as usize][0] == table[b as usize][0]) as u32;
                        seen[2] += (want == 1 || want == 2) as u32;
                    }
                }
                let t = (b - a - 1) as usize;
                assert_eq!(cmp.pattern(a, b), pattern);
                assert_eq!(row[t], pattern);
                assert!(skip[t] != 0 || row_skipping[t] == pattern);
            }
        }
        assert!(seen.iter().all(|&c| c > 100), "{seen:?}");
        let listed: Vec<u32> = (0..4000).map(|_| next(ds.n as u64) as u32).collect();
        let mut patterns = vec![0u64; listed.len() / 2];
        for k in 0..cmp.len() {
            let mut values = Vec::new();
            cmp.gather_values(k, &listed, &mut values);
            cmp.add_levels_pairs(k, &values, &mut patterns);
        }
        for (pair, &pattern) in listed.chunks_exact(2).zip(&patterns) {
            let want: u64 = (0..cmp.len()).map(|k| expected(k, pair[0], pair[1]) as u64 * cmp.mults[k]).sum();
            assert_eq!(pattern, want);
        }
    }

    fn raw_dataset(names: &[&str], rows: &[&[Option<&str>]]) -> Dataset {
        let table: Vec<Vec<Option<String>>> = rows.iter().map(|r| r.iter().map(|v| v.map(str::to_string)).collect()).collect();
        Dataset::from_table_as(names, &table, &vec![0; table.len()], true)
    }

    fn settings_for(comparisons: serde_json::Value) -> Settings {
        serde_json::from_value(serde_json::json!({"raw_values": true, "blocking_rules": [["v"]], "comparisons": comparisons})).unwrap()
    }

    /// With `raw_values`, identical values are only put on the first level
    /// when SQL would put them there too; otherwise the model is refused.
    #[test]
    fn raw_first_level_must_hold_for_identical_values() {
        let error = |ds: &Dataset, comparisons: serde_json::Value| -> Option<String> {
            Comparer::new(ds, &settings_for(comparisons)).err().map(|e| e.to_string())
        };
        let with_empty = raw_dataset(&["v"], &[&[Some("ann")], &[Some("")], &[None], &[Some("")]]);
        let without_empty = raw_dataset(&["v"], &[&[Some("ann")], &[Some("anne")], &[None]]);
        for level in ["jaro_winkler", "jaro"] {
            let first = serde_json::json!([{"column": "v", "levels": [{level: 0.7}, "exact"]}]);
            let message = error(&with_empty, first.clone()).expect("two empty strings are not similar in DuckDB");
            assert!(message.contains("first level") && message.contains("\"\""), "{message}");
            assert_eq!(error(&without_empty, first), None);
            // An exact level in front makes identical values land where SQL puts them.
            assert_eq!(error(&with_empty, serde_json::json!([{"column": "v", "levels": ["exact", {level: 0.7}]}])), None);
            // A threshold nothing reaches: identical values are never on that level.
            assert!(error(&without_empty, serde_json::json!([{"column": "v", "levels": [{level: 1.5}]}])).is_some());
        }
        for level in ["levenshtein", "damerau_levenshtein"] {
            assert_eq!(error(&with_empty, serde_json::json!([{"column": "v", "levels": [{level: 1}]}])), None);
        }
        // Native semantics (no raw_values) keep the documented shortcut.
        let native = Dataset::from_table(&["v"], &[vec![Some("ann".to_string())], vec![Some("x".to_string())]], &[0, 0]);
        let native_settings: Settings = serde_json::from_value(serde_json::json!({
            "blocking_rules": [["v"]],
            "comparisons": [{"column": "v", "strict_dates": true, "levels": [{"days_within": 1}]}, {"column": "v", "levels": [{"jaro": 0.9}]}],
        }))
        .unwrap();
        assert!(Comparer::new(&native, &native_settings).is_ok());

        // Date differences: a value that is not a date has no difference to itself.
        let dates = raw_dataset(&["v"], &[&[Some("2020-01-31")], &[Some("2020-02-31")], &[Some("2020-2-1")]]);
        let good_dates = raw_dataset(&["v"], &[&[Some("2020-01-31")], &[Some(" 2020-2-1 ")]]);
        let first = serde_json::json!([{"column": "v", "strict_dates": true, "levels": [{"days_within": 1}, {"days_within": 365}]}]);
        let message = error(&dates, first.clone()).expect("identical non-dates go to ELSE in Splink");
        assert!(message.contains("2020-02-31") && message.contains("invalid_dates_as_null"), "{message}");
        assert_eq!(error(&good_dates, first), None);
        let as_null = serde_json::json!([{"column": "v", "strict_dates": true, "invalid_dates_as_null": true, "levels": [{"days_within": 1}]}]);
        assert_eq!(error(&dates, as_null), None);
        let exact_first = serde_json::json!([{"column": "v", "strict_dates": true, "levels": ["exact", {"days_within": 1}]}]);
        assert_eq!(error(&dates, exact_first), None);

        // Numbers: inf - inf is not a number.
        let mut numbers = raw_dataset(&["v"], &[&[Some("1.5")], &[Some("inf")]]);
        numbers.columns[0].stored = Stored::Double;
        assert!(error(&numbers, serde_json::json!([{"column": "v", "levels": [{"abs_diff": 1}]}])).is_some());
        assert_eq!(error(&numbers, serde_json::json!([{"column": "v", "levels": ["exact", {"abs_diff": 1}]}])), None);
    }

    /// With `raw_values`, abs_diff is only accepted where 64-bit float
    /// arithmetic equals the column type's own, and an input that brings its
    /// own term frequencies is refused.
    #[test]
    fn raw_input_checks() {
        let comparisons = serde_json::json!([{"column": "v", "levels": ["exact", {"abs_diff": 0.2}]}]);
        let check = |stored: Stored, values: &[&str]| -> Option<String> {
            let rows: Vec<Vec<Option<&str>>> = values.iter().map(|v| vec![Some(*v)]).collect();
            let rows: Vec<&[Option<&str>]> = rows.iter().map(|r| &r[..]).collect();
            let mut ds = raw_dataset(&["v"], &rows);
            ds.columns[0].stored = stored;
            ds.columns[0].stored_as = format!("{stored:?}");
            Comparer::new(&ds, &settings_for(comparisons.clone())).err().map(|e| e.to_string())
        };
        assert_eq!(check(Stored::Double, &["3.4", "3.6", "NaN", "inf"]), None);
        assert_eq!(check(Stored::Integer, &["3", "-4", "9007199254740991"]), None);
        assert!(check(Stored::Integer, &["3", "9007199254740993"]).unwrap().contains("2^53"));
        assert_eq!(check(Stored::Csv, &["3", "4.5"]), None);
        assert!(check(Stored::Csv, &["3", "four"]).unwrap().contains("not a number"));
        for stored in [Stored::Other, Stored::Text] {
            let message = check(stored, &["3.4", "3.6"]).unwrap();
            assert!(message.contains("abs_diff") && message.contains("DOUBLE"), "{message}");
        }
        // The same data is fine without raw_values (native semantics: text read as numbers).
        let mut native = Dataset::from_values("v", &["3.4".to_string(), "3.6".to_string()]);
        native.columns[0].stored = Stored::Other;
        let mut native_settings = settings_for(comparisons.clone());
        native_settings.raw_values = false;
        assert!(Comparer::new(&native, &native_settings).is_ok());

        let tf = serde_json::json!([{"column": "v", "term_frequency": true, "levels": ["exact"]}]);
        let mut ds = raw_dataset(&["v"], &[&[Some("a")], &[Some("b")]]);
        assert!(Comparer::new(&ds, &settings_for(tf.clone())).is_ok());
        ds.input_columns.push("tf_v".into());
        let message = Comparer::new(&ds, &settings_for(tf)).err().unwrap().to_string();
        assert!(message.contains("tf_v"), "{message}");
        // Without term frequencies on that column the extra column does not matter.
        assert!(Comparer::new(&ds, &settings_for(serde_json::json!([{"column": "v", "levels": ["exact"]}]))).is_ok());
        ds.raw = false;
        let mut native_tf = settings_for(serde_json::json!([{"column": "v", "term_frequency": true, "levels": ["exact"]}]));
        native_tf.raw_values = false;
        assert!(Comparer::new(&ds, &native_tf).is_ok());
    }
}

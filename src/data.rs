//! Loading input tables into a compact, dictionary-encoded form.
//!
//! Every column is interned: each record stores a `u32` id per column and the
//! distinct strings live once in an arena. Equality becomes an integer compare,
//! blocking keys are integers, and a record's ids sit next to each other in
//! memory so comparing a pair touches two cache lines.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, Int32DictionaryArray, StringArray};
use arrow_schema::{DataType, Field, Schema};
use hashbrown::HashTable;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::basic::Encoding;
use rayon::prelude::*;

use crate::blocking::Scatter;

/// Id of a missing value.
pub const NULL: u32 = u32::MAX;

/// Append-only store of byte strings addressed by dense `u32` ids.
#[derive(Default)]
pub struct ByteArena {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

impl ByteArena {
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn push(&mut self, s: &[u8]) -> u32 {
        self.bytes.extend_from_slice(s);
        self.ends.push(self.bytes.len());
        (self.ends.len() - 1) as u32
    }

    #[inline]
    pub fn get(&self, id: u32) -> &[u8] {
        let i = id as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.bytes[start..self.ends[i]]
    }
}

/// Append-only store of strings addressed by dense `u32` ids.
#[derive(Default)]
pub struct StrArena(ByteArena);

impl StrArena {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn push(&mut self, s: &str) -> u32 {
        self.0.push(s.as_bytes())
    }

    #[inline]
    pub fn get(&self, id: u32) -> &str {
        // Only whole `&str`s are ever pushed, so every entry is valid UTF-8.
        unsafe { std::str::from_utf8_unchecked(self.0.get(id)) }
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len() as u32).map(|i| self.get(i))
    }
}

/// How a column is stored in the input files. Only the checks that keep an
/// imported Splink model exact look at this: values are compared as text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stored {
    /// Parquet string column.
    Text,
    /// Parquet signed integer column (8 to 64 bits).
    Integer,
    /// Parquet 64-bit floating-point column.
    Double,
    /// A CSV field: text whose type the reader of the file decides.
    Csv,
    /// Anything else (32-bit floats, decimals, dates, unsigned integers, ...),
    /// or files that disagree.
    Other,
}

pub struct Column {
    pub name: String,
    pub stored: Stored,
    /// The type as the input declares it, for messages.
    pub stored_as: String,
    /// Distinct values; a record's id indexes into this.
    pub values: StrArena,
    /// Number of records holding each distinct value.
    pub counts: Vec<u32>,
    /// Number of records with a non-null value.
    pub non_null: u64,
}

pub enum Ids {
    Int(Vec<i64>),
    Str(StrArena),
}

pub struct Dataset {
    pub n: usize,
    pub ids: Ids,
    /// Index into `source_names` for every record.
    pub source: Vec<u8>,
    pub source_names: Vec<String>,
    pub columns: Vec<Column>,
    /// Value ids, row-major: `rows[record * columns.len() + column]`.
    pub rows: Vec<u32>,
    /// Values were loaded as stored (`raw_values`): SQL semantics apply, so
    /// a substring past the end of a value is an empty string, not missing.
    pub raw: bool,
    /// Name of every column present in the input files, loaded or not.
    pub input_columns: Vec<String>,
}

/// What the input files say about themselves, gathered while loading.
#[derive(Default)]
struct InputInfo {
    /// Per loaded column, once a file has been read.
    stored: Vec<Option<(Stored, String)>>,
    columns: Vec<String>,
}

impl InputInfo {
    fn column(&mut self, name: &str) {
        if !self.columns.iter().any(|c| c == name) {
            self.columns.push(name.to_string());
        }
    }

    fn stored(&mut self, index: usize, stored: Stored, declared: String) {
        self.stored[index] = Some(match self.stored[index].take() {
            Some((s, d)) if s == stored && d == declared => (s, d),
            Some((s, d)) if s == stored => (s, format!("{d} / {declared}")),
            Some((_, d)) => (Stored::Other, format!("{d} / {declared}")),
            None => (stored, declared),
        });
    }
}

fn stored_kind(t: &DataType) -> Stored {
    match t {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Stored::Text,
        DataType::Dictionary(_, value) => match stored_kind(value) {
            Stored::Text => Stored::Text,
            _ => Stored::Other,
        },
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => Stored::Integer,
        DataType::Float64 => Stored::Double,
        _ => Stored::Other,
    }
}

impl Dataset {
    #[inline]
    pub fn row(&self, record: u32) -> &[u32] {
        let stride = self.columns.len();
        let start = record as usize * stride;
        &self.rows[start..start + stride]
    }

    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.columns
            .iter()
            .position(|c| c.name == name)
            .ok_or_else(|| anyhow!("column {name:?} was not loaded"))
    }
}

#[cfg(test)]
impl Dataset {
    /// A one-column dataset holding `values` (duplicates share an id).
    pub fn from_values(name: &str, values: &[String]) -> Dataset {
        let rows: Vec<Vec<Option<String>>> = values.iter().map(|v| vec![Some(v.clone())]).collect();
        Dataset::from_table(&[name], &rows, &vec![0; values.len()])
    }

    /// A dataset from in-memory rows; `sources[i]` is the source of row `i`.
    pub fn from_table(names: &[&str], table: &[Vec<Option<String>>], sources: &[u8]) -> Dataset {
        Dataset::from_table_as(names, table, sources, false)
    }

    /// Like `from_table`; with `raw` the values are kept as stored.
    pub fn from_table_as(names: &[&str], table: &[Vec<Option<String>>], sources: &[u8], raw: bool) -> Dataset {
        let mut interners: Vec<Interner> = names.iter().map(|_| Interner::new(false, raw)).collect();
        let mut rows = Vec::with_capacity(table.len() * names.len());
        for row in table {
            for (interner, value) in interners.iter_mut().zip(row) {
                rows.push(interner.intern(value.as_deref()));
            }
        }
        let n = table.len();
        Dataset {
            n,
            ids: Ids::Int((0..n as i64).collect()),
            source: sources.to_vec(),
            source_names: (0..=sources.iter().copied().max().unwrap_or(0)).map(|s| format!("source{s}")).collect(),
            columns: names.iter().zip(interners).map(|(name, it)| it.into_column(name, Stored::Text, "text".into())).collect(),
            rows,
            raw,
            input_columns: names.iter().map(|n| n.to_string()).collect(),
        }
    }
}

/// Trimmed (and, if asked, lowercased) form of `value`; `None` when nothing
/// is left. With `raw` the value is kept as stored: no trimming, and an empty
/// string is a value.
#[inline]
fn normalise<'a>(value: &'a str, lowercase: bool, raw: bool, buf: &'a mut String) -> Option<&'a str> {
    let value = if raw { value } else { value.trim() };
    if value.is_empty() && !raw {
        return None;
    }
    if lowercase && value.chars().any(|c| c.is_uppercase()) {
        buf.clear();
        buf.extend(value.chars().flat_map(char::to_lowercase));
        Some(buf.as_str())
    } else {
        Some(value)
    }
}

/// Builds one dictionary-encoded column: distinct values get dense ids in
/// order of first appearance.
struct Interner {
    arena: StrArena,
    /// Hash of every distinct value, so growing the table never rereads the
    /// strings and a dictionary can be merged into another without rehashing.
    hashes: Vec<u64>,
    /// Ids by value, split by hash into shards so that a big dictionary can
    /// be extended by several threads at once (see `absorb`).
    tables: Vec<HashTable<u32>>,
    hasher: ahash::RandomState,
    counts: Vec<u32>,
    lowercase: bool,
    raw: bool,
    buf: String,
}

impl Interner {
    fn new(lowercase: bool, raw: bool) -> Self {
        Self::with_shards(lowercase, raw, 1)
    }

    fn with_shards(lowercase: bool, raw: bool, shards: usize) -> Self {
        Interner {
            arena: StrArena::default(),
            hashes: Vec::new(),
            tables: (0..shards).map(|_| HashTable::new()).collect(),
            hasher: ahash::RandomState::with_seeds(1, 2, 3, 4),
            counts: Vec::new(),
            lowercase,
            raw,
            buf: String::new(),
        }
    }

    /// The shard holding values with this hash. Mixed first, so that neither
    /// the bucket nor the tag bits of the hash are fixed within a shard.
    #[inline]
    fn shard(&self, hash: u64) -> usize {
        ((hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize * self.tables.len()) >> 32
    }

    /// Id of an already normalised `value` with hash `hash`, counted `count` times.
    #[inline]
    fn intern_hashed(&mut self, value: &str, hash: u64, count: u32) -> u32 {
        let shard = self.shard(hash);
        let (arena, hashes) = (&self.arena, &self.hashes);
        let found = self.tables[shard].find(hash, |&id| hashes[id as usize] == hash && arena.get(id) == value).copied();
        let id = match found {
            Some(id) => id,
            None => {
                let id = self.arena.push(value);
                self.hashes.push(hash);
                let hashes = &self.hashes;
                self.tables[shard].insert_unique(hash, id, |&id| hashes[id as usize]);
                self.counts.push(0);
                id
            }
        };
        self.counts[id as usize] += count;
        id
    }

    /// Id of `value` (`NULL` when it is missing or, unless `raw`, blank),
    /// counting one more record for it.
    #[inline]
    fn intern(&mut self, value: Option<&str>) -> u32 {
        let mut buf = std::mem::take(&mut self.buf);
        let id = match value.and_then(|v| normalise(v, self.lowercase, self.raw, &mut buf)) {
            Some(v) => {
                let hash = self.hasher.hash_one(v);
                self.intern_hashed(v, hash, 1)
            }
            None => NULL,
        };
        self.buf = buf;
        id
    }

    /// Adds every value of the dictionaries `others` (built with the same
    /// normalisation), in order, returning for each the id its ids map to.
    /// New values get ids in the order they appear in `others`, exactly as
    /// interning them one by one would, but the lookups run in parallel:
    /// each shard of the table is handled by one thread.
    ///
    /// `growth` is how many times more new values the caller expects later,
    /// so the tables can be sized once.
    fn absorb(&mut self, others: &[&Interner], growth: f64) -> Vec<Vec<u32>> {
        const NEW: u32 = u32::MAX;
        const REPEAT: u32 = u32::MAX - 1;
        let shards = self.tables.len();
        // Ids of each dictionary's values by shard.
        let by_shard: Vec<Vec<Vec<u32>>> = others
            .par_iter()
            .map(|other| {
                let mut lists = vec![Vec::new(); shards];
                for (i, &hash) in other.hashes.iter().enumerate() {
                    lists[self.shard(hash)].push(i as u32);
                }
                lists
            })
            .collect();
        let mut remaps: Vec<Vec<u32>> = others.iter().map(|other| vec![0u32; other.arena.len()]).collect();

        // Look every value up. Values not in the table yet are new, or repeat
        // a value that is new in an earlier dictionary of `others`.
        struct Found {
            new: Vec<(u32, u32)>,
            /// (dictionary, id, dictionary and id of the first appearance)
            repeats: Vec<(u32, u32, u32, u32)>,
        }
        let found: Vec<Found> = {
            let out: Vec<Scatter<u32>> = remaps.iter_mut().map(|r| Scatter::new(r)).collect();
            let (arena, hashes, tables) = (&self.arena, &self.hashes, &self.tables);
            (0..shards)
                .into_par_iter()
                .map(|shard| {
                    let mut fresh: HashTable<(u32, u32)> = HashTable::new();
                    let mut found = Found { new: Vec::new(), repeats: Vec::new() };
                    for (w, other) in others.iter().enumerate() {
                        for &i in &by_shard[w][shard] {
                            let (value, hash) = (other.arena.get(i), other.hashes[i as usize]);
                            let known = tables[shard].find(hash, |&id| hashes[id as usize] == hash && arena.get(id) == value);
                            let code = match known {
                                Some(&id) => id,
                                None => {
                                    let same = |&(w0, i0): &(u32, u32)| {
                                        let first = others[w0 as usize];
                                        first.hashes[i0 as usize] == hash && first.arena.get(i0) == value
                                    };
                                    match fresh.find(hash, same) {
                                        Some(&(w0, i0)) => {
                                            found.repeats.push((w as u32, i, w0, i0));
                                            REPEAT
                                        }
                                        None => {
                                            fresh.insert_unique(hash, (w as u32, i), |&(w0, i0)| others[w0 as usize].hashes[i0 as usize]);
                                            found.new.push((w as u32, i));
                                            NEW
                                        }
                                    }
                                }
                            };
                            // Safety: each value belongs to exactly one shard.
                            unsafe { out[w].set(i as usize, code) };
                        }
                    }
                    found
                })
                .collect()
        };

        // Number the new values in order of appearance.
        for (other, remap) in others.iter().zip(&mut remaps) {
            for (i, slot) in remap.iter_mut().enumerate() {
                if *slot == NEW {
                    *slot = self.arena.push(other.arena.get(i as u32));
                    self.hashes.push(other.hashes[i]);
                }
            }
        }
        self.counts.resize(self.arena.len(), 0);

        // Enter the new values in the tables, resolve the repeats, add up the counts.
        {
            let out: Vec<Scatter<u32>> = remaps.iter_mut().map(|r| Scatter::new(r)).collect();
            let counts = Scatter::new(&mut self.counts);
            let hashes = &self.hashes;
            self.tables.par_iter_mut().zip(found).enumerate().for_each(|(shard, (table, found))| {
                table.reserve((found.new.len() as f64 * (1.0 + growth)) as usize, |&id| hashes[id as usize]);
                // Safety: every position touched here holds a value of this shard,
                // and every id of `counts` touched belongs to a value of this shard.
                unsafe {
                    for &(w, i) in &found.new {
                        let id = out[w as usize].get(i as usize);
                        table.insert_unique(hashes[id as usize], id, |&id| hashes[id as usize]);
                    }
                    for &(w, i, w0, i0) in &found.repeats {
                        out[w as usize].set(i as usize, out[w0 as usize].get(i0 as usize));
                    }
                    for (w, other) in others.iter().enumerate() {
                        for &i in &by_shard[w][shard] {
                            let id = out[w].get(i as usize) as usize;
                            counts.set(id, counts.get(id) + other.counts[i as usize]);
                        }
                    }
                }
            });
        }
        remaps
    }

    fn into_column(self, name: &str, stored: Stored, stored_as: String) -> Column {
        Column {
            name: name.to_string(),
            stored,
            stored_as,
            non_null: self.counts.iter().map(|&c| c as u64).sum(),
            values: self.arena,
            counts: self.counts,
        }
    }
}

/// Record ids as they are read: integers until a source turns out to hold text.
enum IdBuilder {
    Int(Vec<i64>),
    Str(StrArena),
}

impl IdBuilder {
    fn len(&self) -> usize {
        match self {
            IdBuilder::Int(v) => v.len(),
            IdBuilder::Str(a) => a.len(),
        }
    }

    fn push_str(&mut self, id: &str) {
        if let IdBuilder::Int(ints) = self {
            let mut arena = StrArena::default();
            for i in ints.iter() {
                arena.push(&i.to_string());
            }
            *self = IdBuilder::Str(arena);
        }
        let IdBuilder::Str(arena) = self else { unreachable!() };
        arena.push(id);
    }

    fn extend_ints(&mut self, ints: &[i64]) {
        match self {
            IdBuilder::Int(v) => v.extend_from_slice(ints),
            IdBuilder::Str(a) => {
                for i in ints {
                    a.push(&i.to_string());
                }
            }
        }
    }

    /// Integer ids when every id reads as an integer, text otherwise.
    fn finish(self) -> Ids {
        match self {
            IdBuilder::Int(v) => Ids::Int(v),
            IdBuilder::Str(arena) => {
                let parsed: Option<Vec<i64>> =
                    (0..arena.len() as u32).into_par_iter().map(|i| arena.get(i).parse::<i64>().ok()).collect();
                match parsed {
                    Some(ints) => Ids::Int(ints),
                    None => Ids::Str(arena),
                }
            }
        }
    }
}

/// Expands directories into the data files they contain.
fn expand_inputs(inputs: &[String]) -> Result<Vec<(usize, String)>> {
    let mut files = Vec::new();
    for (source, input) in inputs.iter().enumerate() {
        let path = Path::new(input);
        if path.is_dir() {
            let mut found: Vec<String> = std::fs::read_dir(path)
                .with_context(|| format!("listing {input}"))?
                .filter_map(|e| e.ok())
                .map(|e| e.path().to_string_lossy().into_owned())
                .filter(|p| p.ends_with(".parquet") || p.ends_with(".csv"))
                .collect();
            found.sort();
            if found.is_empty() {
                bail!("{input} contains no .parquet or .csv files");
            }
            files.extend(found.into_iter().map(|f| (source, f)));
        } else {
            files.push((source, input.clone()));
        }
    }
    Ok(files)
}

/// Loads `inputs` (CSV or Parquet files, or directories of them), keeping only
/// the id column and `columns`. Each `inputs` entry is one source dataset,
/// reported in the output under the matching entry of `names`.
pub fn load(
    inputs: &[String],
    names: &[String],
    id_column: &str,
    columns: &[String],
    lowercase: bool,
    raw: bool,
) -> Result<Dataset> {
    if inputs.is_empty() {
        bail!("no input given");
    }
    if inputs.len() > 255 {
        bail!("at most 255 inputs are supported; pass a directory instead of many files");
    }
    let mut ids = IdBuilder::Int(Vec::new());
    let mut source: Vec<u8> = Vec::new();
    let mut interners: Vec<Interner> = columns.iter().map(|_| Interner::with_shards(lowercase, raw, 64)).collect();
    // Value ids, row-major.
    let mut rows: Vec<u32> = Vec::new();
    let mut info = InputInfo { stored: vec![None; columns.len()], columns: Vec::new() };

    for (src, file) in expand_inputs(inputs)? {
        let before = ids.len();
        if file.ends_with(".parquet") {
            load_parquet(&file, id_column, columns, &mut ids, &mut interners, &mut rows, &mut info)?;
        } else {
            load_csv(&file, id_column, columns, &mut ids, &mut interners, &mut rows, &mut info)?;
        }
        source.resize(source.len() + (ids.len() - before), src as u8);
    }

    if raw && info.stored.iter().flatten().any(|(stored, _)| *stored == Stored::Csv) {
        crate::log!(
            "note: raw_values with CSV input compares the text of each field. Splink reads CSV through DuckDB, which infers \
             a type per column, so there 1 and 1.0, or 007 and 7, are the same number and here they are different values. \
             For scores equal to Splink's, give both tools the same Parquet file"
        );
    }
    let _span = crate::timing::span("load.finish");
    let n = ids.len();
    if n >= NULL as usize {
        bail!("too many records ({n}); the limit is {}", NULL - 1);
    }
    let ids = ids.finish();
    let columns = columns
        .iter()
        .zip(interners)
        .zip(info.stored)
        .map(|((name, it), stored)| {
            let (stored, declared) = stored.unwrap_or((Stored::Other, "unknown".into()));
            it.into_column(name, stored, declared)
        })
        .collect();
    Ok(Dataset { n, ids, source, source_names: names.to_vec(), columns, rows, raw, input_columns: info.columns })
}

/// One column of one row group, dictionary-encoded on its own: `ids` index
/// into `dict`, whose values are in order of first appearance.
struct Chunk {
    dict: Interner,
    ids: Vec<u32>,
}

enum Decoded {
    Column(Chunk),
    IntIds(Vec<i64>),
    StrIds(StrArena),
}

/// A `Vec`'s spare capacity that several threads fill at disjoint positions.
struct Uninit<'a>(&'a [std::cell::UnsafeCell<std::mem::MaybeUninit<u32>>]);

unsafe impl Sync for Uninit<'_> {}

impl<'a> Uninit<'a> {
    fn new(spare: &'a mut [std::mem::MaybeUninit<u32>]) -> Self {
        // UnsafeCell<T> has the same layout as T.
        Uninit(unsafe { &*(spare as *mut [std::mem::MaybeUninit<u32>] as *const [std::cell::UnsafeCell<std::mem::MaybeUninit<u32>>]) })
    }

    /// Safety: no two threads may write the same position.
    #[inline]
    unsafe fn write(&self, at: usize, value: u32) {
        unsafe { (*self.0[at].get()).write(value) };
    }
}

fn load_parquet(
    path: &str,
    id_column: &str,
    columns: &[String],
    ids: &mut IdBuilder,
    interners: &mut [Interner],
    rows: &mut Vec<u32>,
    info: &mut InputInfo,
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("opening {path}"))?;
    let metadata =
        ArrowReaderMetadata::load(&file, Default::default()).with_context(|| format!("reading {path}"))?;
    let wanted: Vec<&str> = columns.iter().map(String::as_str).chain([id_column]).collect();
    for name in &wanted {
        if metadata.schema().field_with_name(name).is_err() {
            bail!("{path} has no column {name:?}");
        }
    }
    for field in metadata.schema().fields() {
        info.column(field.name());
    }
    for (index, name) in columns.iter().enumerate() {
        let t = metadata.schema().field_with_name(name)?.data_type();
        info.stored(index, stored_kind(t), t.to_string());
    }
    let lowercase = interners.first().is_some_and(|i| i.lowercase);
    let raw = interners.first().is_some_and(|i| i.raw);

    // The same file read so that text columns come back as the file's own
    // dictionaries (indices plus distinct values) instead of one string per row.
    let as_dictionary = |t: &DataType| matches!(t, DataType::Utf8 | DataType::LargeUtf8);
    let hinted: Vec<Field> = metadata
        .schema()
        .fields()
        .iter()
        .map(|f| {
            if wanted.contains(&f.name().as_str()) && f.name() != id_column && as_dictionary(f.data_type()) {
                let dict = DataType::Dictionary(Box::new(DataType::Int32), Box::new(f.data_type().clone()));
                Field::new(f.name(), dict, f.is_nullable())
            } else {
                f.as_ref().clone()
            }
        })
        .collect();
    let dict_metadata = ArrowReaderMetadata::try_new(
        metadata.metadata().clone(),
        ArrowReaderOptions::new().with_schema(Arc::new(Schema::new(hinted))),
    )
    .ok();

    // Decodes one column of one row group and dictionary-encodes it locally.
    let decode = |group: usize, c: usize| -> Result<Decoded> {
        let name = wanted[c];
        let parquet_schema = metadata.parquet_schema();
        let leaf = (0..parquet_schema.num_columns())
            .find(|&i| parquet_schema.column(i).path().parts() == [name.to_string()].as_slice());
        // Worth reading as a dictionary only if every page of the chunk is dictionary-encoded.
        let all_dictionary = leaf.is_some_and(|i| {
            let chunk = metadata.metadata().row_group(group).column(i);
            chunk.dictionary_page_offset().is_some()
                && match chunk.page_encoding_stats_mask() {
                    Some(mask) => mask.is_only(Encoding::PLAIN_DICTIONARY) || mask.is_only(Encoding::RLE_DICTIONARY),
                    None => chunk.uncompressed_size() <= 6 * chunk.num_values(),
                }
        });
        let is_id = c == columns.len();
        let meta = match &dict_metadata {
            Some(d) if all_dictionary && !is_id => d.clone(),
            _ => metadata.clone(),
        };
        let file = File::open(path).with_context(|| format!("opening {path}"))?;
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, meta)
            .with_projection(ProjectionMask::columns(parquet_schema, [name]))
            .with_row_groups(vec![group])
            .with_batch_size(65_536)
            .build()?;
        let n = metadata.metadata().row_group(group).num_rows() as usize;
        let as_text = |col: &dyn Array| -> Result<StringArray> {
            let cast = arrow_cast::cast(col, &DataType::Utf8)
                .with_context(|| format!("{path}: cannot read column {name:?} as text"))?;
            let text = cast.as_string::<i32>().clone();
            // SQL compares numbers, where -0.0 equals 0.0; as stored text they
            // would be two different values.
            let float = matches!(col.data_type(), DataType::Float16 | DataType::Float32 | DataType::Float64);
            if raw && float && text.iter().flatten().any(|v| v == "-0.0") {
                return Ok(text.iter().map(|v| v.map(|v| if v == "-0.0" { "0.0" } else { v })).collect());
            }
            Ok(text)
        };

        if is_id {
            let mut ints: Vec<i64> = Vec::new();
            let mut strs = StrArena::default();
            for batch in reader {
                let batch = batch.with_context(|| format!("reading {path}"))?;
                let col = batch.column(0);
                if col.null_count() > 0 {
                    bail!("{path}: id column {id_column:?} contains nulls");
                }
                let integer = matches!(
                    col.data_type(),
                    DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 | DataType::UInt8 | DataType::UInt16 | DataType::UInt32
                );
                if integer && strs.len() == 0 {
                    let cast = arrow_cast::cast(col, &DataType::Int64)?;
                    ints.extend_from_slice(cast.as_primitive::<arrow_array::types::Int64Type>().values());
                } else {
                    for v in as_text(col)?.iter().flatten() {
                        strs.push(v);
                    }
                }
            }
            return Ok(if strs.len() == 0 { Decoded::IntIds(ints) } else { Decoded::StrIds(strs) });
        }

        let mut chunk = Chunk { dict: Interner::new(lowercase, raw), ids: Vec::with_capacity(n) };
        const UNSEEN: u32 = u32::MAX - 1;
        // Local id of each entry of the dictionary the current batches share.
        let mut entry_ids: Vec<u32> = Vec::new();
        let mut entries: Option<ArrayRef> = None;
        for batch in reader {
            let batch = batch.with_context(|| format!("reading {path}"))?;
            let col = batch.column(0);
            match col.as_any().downcast_ref::<Int32DictionaryArray>() {
                Some(dictionary) => {
                    #[cfg(test)]
                    tests::DICTIONARY_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let same = entries.as_ref().is_some_and(|e| Arc::ptr_eq(e, dictionary.values()));
                    if !same {
                        entries = Some(dictionary.values().clone());
                        entry_ids.clear();
                        entry_ids.resize(dictionary.values().len(), UNSEEN);
                    }
                    let values = as_text(dictionary.values().as_ref())?;
                    let keys = dictionary.keys();
                    for (i, &key) in keys.values().iter().enumerate() {
                        if keys.is_null(i) {
                            chunk.ids.push(NULL);
                            continue;
                        }
                        let key = key as usize;
                        let mut id = entry_ids[key];
                        if id == UNSEEN {
                            id = chunk.dict.intern(values.is_valid(key).then(|| values.value(key)));
                            entry_ids[key] = id;
                        } else if id != NULL {
                            chunk.dict.counts[id as usize] += 1;
                        }
                        chunk.ids.push(id);
                    }
                }
                None => {
                    #[cfg(test)]
                    tests::TEXT_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    for v in as_text(col.as_ref())?.iter() {
                        let id = chunk.dict.intern(v);
                        chunk.ids.push(id);
                    }
                }
            }
        }
        Ok(Decoded::Column(chunk))
    };

    let stride = columns.len();
    let groups: Vec<usize> = (0..metadata.metadata().num_row_groups()).collect();
    let file_rows: usize = groups.iter().map(|&g| metadata.metadata().row_group(g).num_rows() as usize).sum();
    rows.reserve(file_rows * stride);
    let ids_before = ids.len();
    let mut done = 0usize;

    // A few row groups at a time, so memory stays bounded: decode every
    // (row group, column) in parallel, merge the local dictionaries into the
    // column's dictionary in file order (so ids are in order of first
    // appearance), then translate the rows in parallel.
    for wave in groups.chunks(rayon::current_num_threads().max(1)) {
        let span = crate::timing::span("load.decode");
        let tasks: Vec<(usize, usize)> = wave.iter().flat_map(|&g| (0..=stride).map(move |c| (g, c))).collect();
        let mut decoded: Vec<Option<Decoded>> =
            tasks.par_iter().with_max_len(1).map(|&(g, c)| decode(g, c).map(Some)).collect::<Result<_>>()?;
        drop(span);

        let span = crate::timing::span("load.ids");
        for w in 0..wave.len() {
            match decoded[w * (stride + 1) + stride].take() {
                Some(Decoded::IntIds(ints)) => ids.extend_ints(&ints),
                Some(Decoded::StrIds(strs)) => strs.iter().for_each(|s| ids.push_str(s)),
                _ => unreachable!(),
            }
        }
        drop(span);

        let span = crate::timing::span("load.merge");
        // chunks[w][c], remaps[c][w]
        let chunks: Vec<Vec<Chunk>> = decoded
            .chunks_mut(stride + 1)
            .map(|group| {
                group[..stride]
                    .iter_mut()
                    .map(|d| match d.take() {
                        Some(Decoded::Column(chunk)) => chunk,
                        _ => unreachable!(),
                    })
                    .collect()
            })
            .collect();
        let wave_rows: usize = chunks.iter().map(|group| group.first().map_or(0, |chunk| chunk.ids.len())).sum();
        // Going by this wave, how much more the rest of the file will bring.
        let growth = (file_rows - done).saturating_sub(wave_rows) as f64 / wave_rows.max(1) as f64;
        // remaps[c][w]
        let remaps: Vec<Vec<Vec<u32>>> = interners
            .iter_mut()
            .enumerate()
            .map(|(c, interner)| {
                let dicts: Vec<&Interner> = chunks.iter().map(|group| &group[c].dict).collect();
                interner.absorb(&dicts, growth)
            })
            .collect();
        drop(span);

        let _span = crate::timing::span("load.fill");
        let spare = Uninit::new(&mut rows.spare_capacity_mut()[done * stride..file_rows * stride]);
        let mut starts = Vec::with_capacity(wave.len());
        let mut start = 0usize;
        for group in &chunks {
            let n = group.first().map_or(0, |chunk| chunk.ids.len());
            if group.iter().any(|chunk| chunk.ids.len() != n) {
                bail!("{path}: columns of a row group differ in length");
            }
            starts.push(start);
            start += n;
        }
        if done + wave_rows > file_rows {
            bail!("{path}: more rows than its metadata declares");
        }
        const STEP: usize = 16_384;
        chunks.par_iter().enumerate().for_each(|(w, group)| {
            let n = group.first().map_or(0, |chunk| chunk.ids.len());
            (0..n.div_ceil(STEP)).into_par_iter().for_each(|step| {
                let range = step * STEP..((step + 1) * STEP).min(n);
                for (c, chunk) in group.iter().enumerate() {
                    let remap = &remaps[c][w];
                    for i in range.clone() {
                        let id = chunk.ids[i];
                        let global = if id == NULL { NULL } else { remap[id as usize] };
                        // Every (row, column) slot is written by exactly one task.
                        unsafe { spare.write((starts[w] + i) * stride + c, global) };
                    }
                }
            });
        });
        done += wave_rows;
    }
    if done != file_rows || ids.len() != ids_before + file_rows {
        bail!("{path}: fewer rows than its metadata declares");
    }
    // Every slot of the file's rows was initialised above.
    unsafe { rows.set_len(rows.len() + file_rows * stride) };
    Ok(())
}

fn load_csv(
    path: &str,
    id_column: &str,
    columns: &[String],
    ids: &mut IdBuilder,
    interners: &mut [Interner],
    rows: &mut Vec<u32>,
    info: &mut InputInfo,
) -> Result<()> {
    let mut reader = csv::ReaderBuilder::new().from_path(path).with_context(|| format!("opening {path}"))?;
    let headers = reader.headers().with_context(|| format!("reading {path}"))?.clone();
    let find = |name: &str| -> Result<usize> {
        headers.iter().position(|h| h.trim() == name).ok_or_else(|| anyhow!("{path} has no column {name:?}"))
    };
    let id_idx = find(id_column)?;
    let col_idx: Vec<usize> = columns.iter().map(|c| find(c)).collect::<Result<_>>()?;
    for header in headers.iter() {
        info.column(header.trim());
    }
    for index in 0..columns.len() {
        info.stored(index, Stored::Csv, "CSV text".into());
    }

    let mut record = csv::StringRecord::new();
    while reader.read_record(&mut record).with_context(|| format!("reading {path}"))? {
        let id = record.get(id_idx).map(str::trim).unwrap_or("");
        if id.is_empty() {
            bail!("{path}: id column {id_column:?} is empty on line {}", record.position().map_or(0, |p| p.line()));
        }
        ids.push_str(id);
        for (interner, &idx) in interners.iter_mut().zip(&col_idx) {
            // An empty field is missing even when values are kept as stored:
            // CSV has no other way to write a null (and DuckDB reads it so).
            let field = record.get(idx).filter(|v| !(interner.raw && v.is_empty()));
            rows.push(interner.intern(field));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, RecordBatch};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use parquet::schema::types::ColumnPath;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Batches read through the file's dictionary / as plain text.
    pub static DICTIONARY_BATCHES: AtomicUsize = AtomicUsize::new(0);
    pub static TEXT_BATCHES: AtomicUsize = AtomicUsize::new(0);

    /// The Parquet loader (per-chunk dictionaries merged in file order) must
    /// produce exactly what interning the rows one by one produces: the same
    /// ids in order of first appearance, values, counts and record ids.
    #[test]
    fn parquet_load_matches_row_by_row_interning() {
        let mut state = 11u64;
        let mut next = move |n: u64| {
            state = crate::blocking::mix64(state);
            state % n
        };
        let n = 20_000usize;
        // Low cardinality with blanks, padding and mixed case; high cardinality; nulls in both.
        let low: Vec<Option<String>> = (0..n)
            .map(|_| match next(10) {
                0 => None,
                1 => Some("  ".to_string()),
                2 => Some(format!(" Name{} ", next(50))),
                3 if next(4) == 0 => Some(String::new()),
                _ => Some(format!("name{}", next(50))),
            })
            .collect();
        let high: Vec<Option<String>> =
            (0..n).map(|_| (next(20) != 0).then(|| format!("user{}@example.org", next(15_000)))).collect();
        let ids: Vec<i64> = (0..n as i64).map(|i| i * 3 + 7).collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("unique_id", DataType::Int64, false),
            Field::new("low", DataType::Utf8, true),
            Field::new("high", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(StringArray::from(low.clone())),
                Arc::new(StringArray::from(high.clone())),
            ],
        )
        .unwrap();

        // Cases 3 and 4 keep values as stored (`raw`): padding stays and a
        // blank or empty string is a value; only a real null is missing.
        for (case, lowercase, raw) in [(0, false, false), (1, true, false), (2, false, false), (3, false, true), (4, true, true)] {
            let path = std::env::temp_dir().join(format!("ferrolink_load_test_{}_{case}.parquet", std::process::id()));
            // Several row groups; case 2 stores `high` without a dictionary and
            // forces `low` to fall back from its dictionary part-way through.
            let mut props = WriterProperties::builder().set_max_row_group_row_count(Some(3_000));
            if case == 2 || case == 4 {
                props = props
                    .set_column_dictionary_enabled(ColumnPath::from("high"), false)
                    .set_dictionary_page_size_limit(64)
                    .set_data_page_row_count_limit(500);
            }
            let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), schema.clone(), Some(props.build())).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();

            let path_str = path.to_string_lossy().into_owned();
            let columns = ["low".to_string(), "high".to_string()];
            let ds = load(&[path_str.clone()], &[path_str], "unique_id", &columns, lowercase, raw).unwrap();
            std::fs::remove_file(&path).unwrap();

            let mut expected: Vec<Interner> = columns.iter().map(|_| Interner::new(lowercase, raw)).collect();
            let mut expected_rows = Vec::new();
            for i in 0..n {
                expected_rows.push(expected[0].intern(low[i].as_deref()));
                expected_rows.push(expected[1].intern(high[i].as_deref()));
            }
            assert_eq!(ds.n, n);
            assert_eq!(ds.rows, expected_rows, "case {case}");
            assert!(matches!(&ds.ids, Ids::Int(v) if *v == ids));
            for (col, want) in ds.columns.iter().zip(expected) {
                assert_eq!(col.values.iter().collect::<Vec<_>>(), want.arena.iter().collect::<Vec<_>>(), "case {case}");
                assert_eq!(col.counts, want.counts, "case {case}");
            }
            assert!(ds.rows.contains(&NULL));
            assert_eq!(ds.raw, raw);
            // Spelled out, so the check does not lean on `Interner` alone.
            let low_values: Vec<&str> = ds.columns[0].values.iter().collect();
            let nulls = |col: usize| (0..n).filter(|&i| ds.rows[i * 2 + col] == NULL).count();
            let blank = low.iter().filter(|v| v.as_deref() == Some("  ")).count();
            let missing = low.iter().filter(|v| v.is_none()).count();
            if raw {
                assert!(low_values.contains(&"  "), "case {case}");
                assert!(low_values.contains(&""), "case {case}");
                assert!(low_values.iter().any(|v| v.starts_with(' ') && v.ends_with(' ') && v.len() > 2), "case {case}");
                assert_eq!(nulls(0), missing, "case {case}");
            } else {
                assert!(low_values.iter().all(|v| !v.is_empty() && v.trim() == *v), "case {case}");
                assert_eq!(nulls(0), missing + blank + low.iter().filter(|v| v.as_deref() == Some("")).count(), "case {case}");
            }
        }
        // Both ways of reading a text column were exercised.
        assert!(DICTIONARY_BATCHES.load(Ordering::Relaxed) > 0);
        assert!(TEXT_BATCHES.load(Ordering::Relaxed) > 0);
    }

    /// CSV has no way to tell an empty string from a null, so an empty field
    /// is missing with and without `raw`; everything else is kept as written
    /// with `raw` and trimmed without it.
    #[test]
    fn csv_empty_fields_are_null_even_when_raw() {
        let path = std::env::temp_dir().join(format!("ferrolink_csv_raw_test_{}.csv", std::process::id()));
        std::fs::write(&path, "unique_id,name,city\n1,Ann,\n2, Ann ,\"\"\n3,\"  \",York\n4,,York \n5,ann,\" \"\n").unwrap();
        let path_str = path.to_string_lossy().into_owned();
        let columns = ["name".to_string(), "city".to_string()];
        let value = |ds: &Dataset, record: usize, col: usize| -> Option<String> {
            let id = ds.rows[record * 2 + col];
            (id != NULL).then(|| ds.columns[col].values.get(id).to_string())
        };
        let some = |v: &str| Some(v.to_string());

        let raw = load(&[path_str.clone()], &[path_str.clone()], "unique_id", &columns, false, true).unwrap();
        assert!(raw.raw);
        let names: Vec<_> = (0..5).map(|r| value(&raw, r, 0)).collect();
        assert_eq!(names, [some("Ann"), some(" Ann "), some("  "), None, some("ann")]);
        let cities: Vec<_> = (0..5).map(|r| value(&raw, r, 1)).collect();
        assert_eq!(cities, [None, None, some("York"), some("York "), some(" ")]);
        assert_eq!(raw.columns[0].non_null, 4);
        assert_eq!(raw.columns[1].non_null, 3);

        let raw_lower = load(&[path_str.clone()], &[path_str.clone()], "unique_id", &columns, true, true).unwrap();
        assert_eq!(value(&raw_lower, 1, 0), some(" ann "));
        assert_eq!(value(&raw_lower, 3, 0), None);

        let trimmed = load(&[path_str.clone()], &[path_str], "unique_id", &columns, false, false).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(!trimmed.raw);
        let names: Vec<_> = (0..5).map(|r| value(&trimmed, r, 0)).collect();
        assert_eq!(names, [some("Ann"), some("Ann"), None, None, some("ann")]);
        let cities: Vec<_> = (0..5).map(|r| value(&trimmed, r, 1)).collect();
        assert_eq!(cities, [None, None, some("York"), some("York"), None]);
    }

    /// What the raw-mode checks rely on: each column's stored type, every
    /// input column's name, and -0.0 read as 0.0 when values are kept as stored.
    #[test]
    fn column_types_names_and_negative_zero() {
        use arrow_array::{Float32Array, Float64Array, Int32Array};
        let schema = Arc::new(Schema::new(vec![
            Field::new("unique_id", DataType::Int64, false),
            Field::new("d", DataType::Float64, true),
            Field::new("f", DataType::Float32, true),
            Field::new("i", DataType::Int32, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("tf_s", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(Float64Array::from(vec![Some(0.0), Some(-0.0), Some(1.5), None])),
                Arc::new(Float32Array::from(vec![Some(-0.0), Some(0.0), Some(0.1), None])),
                Arc::new(Int32Array::from(vec![Some(0), Some(-3), Some(7), None])),
                Arc::new(StringArray::from(vec![Some("-0.0"), Some("0.0"), Some(""), None])),
                Arc::new(Float64Array::from(vec![0.5; 4])),
            ],
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!("ferrolink_types_test_{}.parquet", std::process::id()));
        let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let path_str = path.to_string_lossy().into_owned();
        let columns: Vec<String> = ["d", "f", "i", "s"].iter().map(|c| c.to_string()).collect();
        let values = |ds: &Dataset, col: usize| -> Vec<Option<String>> {
            (0..4).map(|r| ds.rows[r * 4 + col]).map(|id| (id != NULL).then(|| ds.columns[col].values.get(id).to_string())).collect()
        };
        let some = |v: &str| Some(v.to_string());

        let raw = load(&[path_str.clone()], &[path_str.clone()], "unique_id", &columns, false, true).unwrap();
        let stored: Vec<Stored> = raw.columns.iter().map(|c| c.stored).collect();
        assert_eq!(stored, [Stored::Double, Stored::Other, Stored::Integer, Stored::Text]);
        assert_eq!(raw.columns[1].stored_as, "Float32");
        assert_eq!(raw.input_columns, ["unique_id", "d", "f", "i", "s", "tf_s"]);
        // -0.0 and 0.0 are one value in the numeric columns, and stay two in the text column.
        assert_eq!(values(&raw, 0), [some("0.0"), some("0.0"), some("1.5"), None]);
        assert_eq!(values(&raw, 1), [some("0.0"), some("0.0"), some("0.1"), None]);
        assert_eq!(raw.columns[0].counts[0], 2);
        assert_eq!(values(&raw, 2), [some("0"), some("-3"), some("7"), None]);
        assert_eq!(values(&raw, 3), [some("-0.0"), some("0.0"), some(""), None]);

        // Without `raw` nothing changes: the text of each number as before.
        let native = load(&[path_str.clone()], &[path_str], "unique_id", &columns, false, false).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(values(&native, 0), [some("0.0"), some("-0.0"), some("1.5"), None]);

        let csv = std::env::temp_dir().join(format!("ferrolink_types_test_{}.csv", std::process::id()));
        std::fs::write(&csv, "unique_id,d,f,i,s,tf_s\n1,0.5,1,2,x,0.1\n").unwrap();
        let csv_str = csv.to_string_lossy().into_owned();
        let ds = load(&[csv_str.clone()], &[csv_str], "unique_id", &columns, false, true).unwrap();
        std::fs::remove_file(&csv).unwrap();
        assert!(ds.columns.iter().all(|c| c.stored == Stored::Csv));
        assert!(ds.input_columns.iter().any(|c| c == "tf_s"));
    }
}

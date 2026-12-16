//! Loading input tables into a compact, dictionary-encoded form.
//!
//! Every column is interned: each record stores a `u32` id per column and the
//! distinct strings live once in an arena. Equality becomes an integer compare,
//! blocking keys are integers, and a record's ids sit next to each other in
//! memory so comparing a pair touches two cache lines.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use arrow_array::{Array, StringArray};
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use hashbrown::HashTable;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use rayon::prelude::*;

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

pub struct Column {
    pub name: String,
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
        let mut interners: Vec<Interner> = names.iter().map(|_| Interner::new(false, false)).collect();
        for row in table {
            for (interner, value) in interners.iter_mut().zip(row) {
                interner.push(value.as_deref());
            }
        }
        let n = table.len();
        let mut rows = Vec::with_capacity(n * names.len());
        for i in 0..n {
            rows.extend(interners.iter().map(|it| it.ids[i]));
        }
        Dataset {
            n,
            ids: Ids::Int((0..n as i64).collect()),
            source: sources.to_vec(),
            source_names: (0..=sources.iter().copied().max().unwrap_or(0)).map(|s| format!("source{s}")).collect(),
            columns: names
                .iter()
                .zip(interners)
                .map(|(name, it)| Column {
                    name: name.to_string(),
                    non_null: it.counts.iter().map(|&c| c as u64).sum(),
                    values: it.arena,
                    counts: it.counts,
                })
                .collect(),
            rows,
            raw: false,
        }
    }
}

/// Builds one dictionary-encoded column.
struct Interner {
    arena: StrArena,
    table: HashTable<u32>,
    hasher: ahash::RandomState,
    counts: Vec<u32>,
    ids: Vec<u32>,
    lowercase: bool,
    raw: bool,
    buf: String,
}

impl Interner {
    fn new(lowercase: bool, raw: bool) -> Self {
        Interner {
            arena: StrArena::default(),
            table: HashTable::new(),
            hasher: ahash::RandomState::with_seeds(1, 2, 3, 4),
            counts: Vec::new(),
            ids: Vec::new(),
            lowercase,
            raw,
            buf: String::new(),
        }
    }

    fn push(&mut self, value: Option<&str>) {
        let value = if self.raw { value } else { value.map(str::trim).filter(|v| !v.is_empty()) };
        let Some(value) = value else {
            self.ids.push(NULL);
            return;
        };
        let value = if self.lowercase && value.chars().any(|c| c.is_uppercase()) {
            self.buf.clear();
            self.buf.extend(value.chars().flat_map(char::to_lowercase));
            self.buf.as_str()
        } else {
            value
        };
        let hash = self.hasher.hash_one(value);
        let (arena, hasher) = (&self.arena, &self.hasher);
        let found = self.table.find(hash, |&id| arena.get(id) == value).copied();
        let id = match found {
            Some(id) => id,
            None => {
                let id = self.arena.push(value);
                let arena = &self.arena;
                self.table.insert_unique(hash, id, |&id| hasher.hash_one(arena.get(id)));
                self.counts.push(0);
                id
            }
        };
        self.counts[id as usize] += 1;
        self.ids.push(id);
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
    let mut id_arena = StrArena::default();
    let mut source: Vec<u8> = Vec::new();
    let mut interners: Vec<Interner> = columns.iter().map(|_| Interner::new(lowercase, raw)).collect();

    for (src, file) in expand_inputs(inputs)? {
        let before = id_arena.len();
        if file.ends_with(".parquet") {
            load_parquet(&file, id_column, columns, &mut id_arena, &mut interners)?;
        } else {
            load_csv(&file, id_column, columns, &mut id_arena, &mut interners)?;
        }
        source.resize(source.len() + (id_arena.len() - before), src as u8);
    }

    let n = id_arena.len();
    if n >= NULL as usize {
        bail!("too many records ({n}); the limit is {}", NULL - 1);
    }
    let ids = match id_arena.iter().map(|s| s.parse::<i64>().ok()).collect::<Option<Vec<i64>>>() {
        Some(ints) => Ids::Int(ints),
        None => Ids::Str(id_arena),
    };

    let stride = columns.len();
    let mut rows = vec![NULL; n * stride];
    if stride > 0 {
        rows.par_chunks_mut(stride).enumerate().for_each(|(i, row)| {
            for (slot, interner) in row.iter_mut().zip(&interners) {
                *slot = interner.ids[i];
            }
        });
    }
    let columns = columns
        .iter()
        .zip(interners)
        .map(|(name, it)| Column {
            name: name.clone(),
            non_null: it.counts.iter().map(|&c| c as u64).sum(),
            values: it.arena,
            counts: it.counts,
        })
        .collect();

    Ok(Dataset { n, ids, source, source_names: names.to_vec(), columns, rows, raw })
}

fn load_parquet(
    path: &str,
    id_column: &str,
    columns: &[String],
    ids: &mut StrArena,
    interners: &mut [Interner],
) -> Result<()> {
    let file = File::open(path).with_context(|| format!("opening {path}"))?;
    let metadata =
        ArrowReaderMetadata::load(&file, Default::default()).with_context(|| format!("reading {path}"))?;
    for name in columns.iter().map(String::as_str).chain([id_column]) {
        if metadata.schema().field_with_name(name).is_err() {
            bail!("{path} has no column {name:?}");
        }
    }
    let wanted: Vec<&str> = columns.iter().map(String::as_str).chain([id_column]).collect();
    let mask = ProjectionMask::columns(metadata.parquet_schema(), wanted.iter().copied());

    // One row group, decoded and with every wanted column rendered as text.
    type Decoded = Vec<(StringArray, Vec<StringArray>)>;
    let decode = |group: usize| -> Result<Decoded> {
        let file = File::open(path).with_context(|| format!("opening {path}"))?;
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone())
            .with_projection(mask.clone())
            .with_row_groups(vec![group])
            .with_batch_size(65_536)
            .build()?;
        let mut out = Vec::new();
        for batch in reader {
            let batch = batch.with_context(|| format!("reading {path}"))?;
            let as_strings = |name: &str| -> Result<StringArray> {
                let col = batch.column_by_name(name).ok_or_else(|| anyhow!("{path} has no column {name:?}"))?;
                let cast = arrow_cast::cast(col, &DataType::Utf8)
                    .with_context(|| format!("{path}: cannot read column {name:?} as text"))?;
                Ok(cast.as_string::<i32>().clone())
            };
            let id_values = as_strings(id_column)?;
            if id_values.null_count() > 0 {
                bail!("{path}: id column {id_column:?} contains nulls");
            }
            out.push((id_values, columns.iter().map(|c| as_strings(c)).collect::<Result<_>>()?));
        }
        Ok(out)
    };

    // Decode a few row groups at a time in parallel, then intern them in file
    // order (one thread per column) so memory stays bounded.
    let groups: Vec<usize> = (0..metadata.metadata().num_row_groups()).collect();
    for wave in groups.chunks(rayon::current_num_threads().max(1)) {
        let decoded: Vec<Decoded> = wave.par_iter().map(|&g| decode(g)).collect::<Result<_>>()?;
        for (id_values, _) in decoded.iter().flatten() {
            for v in id_values.iter().flatten() {
                ids.push(v);
            }
        }
        interners.par_iter_mut().enumerate().for_each(|(c, interner)| {
            for (_, arrays) in decoded.iter().flatten() {
                interner.ids.reserve(arrays[c].len());
                for v in arrays[c].iter() {
                    interner.push(v);
                }
            }
        });
    }
    Ok(())
}

fn load_csv(
    path: &str,
    id_column: &str,
    columns: &[String],
    ids: &mut StrArena,
    interners: &mut [Interner],
) -> Result<()> {
    let mut reader = csv::ReaderBuilder::new().from_path(path).with_context(|| format!("opening {path}"))?;
    let headers = reader.headers().with_context(|| format!("reading {path}"))?.clone();
    let find = |name: &str| -> Result<usize> {
        headers.iter().position(|h| h.trim() == name).ok_or_else(|| anyhow!("{path} has no column {name:?}"))
    };
    let id_idx = find(id_column)?;
    let col_idx: Vec<usize> = columns.iter().map(|c| find(c)).collect::<Result<_>>()?;

    let mut record = csv::StringRecord::new();
    while reader.read_record(&mut record).with_context(|| format!("reading {path}"))? {
        let id = record.get(id_idx).map(str::trim).unwrap_or("");
        if id.is_empty() {
            bail!("{path}: id column {id_column:?} is empty on line {}", record.position().map_or(0, |p| p.line()));
        }
        ids.push(id);
        for (interner, &idx) in interners.iter_mut().zip(&col_idx) {
            interner.push(record.get(idx));
        }
    }
    Ok(())
}

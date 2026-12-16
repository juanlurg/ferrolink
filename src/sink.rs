//! Output files: Parquet or CSV, chosen by file extension.
//!
//! Parquet is written a row group at a time with the columns (or, when the
//! rows are already in memory, whole row groups) encoded in parallel.

use std::fs::File;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_writer::{ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory, compute_leaves};
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::ColumnPath;
use rayon::prelude::*;

/// Rows per Parquet row group.
pub const ROW_GROUP_ROWS: usize = 1 << 20;
/// Most threads a Parquet file's column encoders use while rows are streamed
/// to it. They run besides the worker threads (see `--threads`), so the
/// number is kept small; the pairs file has four to six columns of which the
/// two id columns and the two score columns take nearly all the time.
pub const MAX_ENCODER_THREADS: usize = 4;
/// Streamed rows are handed to the column encoders this many at a time.
const ENCODE_ROWS: usize = 1 << 16;

pub struct ParquetSink {
    writer: SerializedFileWriter<File>,
    factory: ArrowRowGroupWriterFactory,
    schema: Arc<Schema>,
    /// Threads that encode the columns of streamed rows. They are separate
    /// from the global pool because its workers may be the very threads
    /// waiting for this sink to take more rows.
    column_pool: rayon::ThreadPool,
    /// Column encoders of the row group being streamed, and its rows so far.
    open: Option<Vec<ArrowColumnWriter>>,
    open_rows: usize,
    /// Streamed batches not yet handed to the encoders.
    pending: Vec<RecordBatch>,
    pending_rows: usize,
    groups_written: usize,
}

/// Writes record batches as Parquet or CSV depending on the file extension.
pub enum Sink {
    Parquet(Box<ParquetSink>),
    Csv(csv::Writer<File>, bool),
}

fn encode_column(schema: &Schema, c: usize, writer: &mut ArrowColumnWriter, batches: &[RecordBatch]) -> Result<()> {
    for batch in batches {
        for leaf in compute_leaves(schema.field(c), batch.column(c))? {
            writer.write(&leaf)?;
        }
    }
    Ok(())
}

/// Encodes one whole row group on the calling thread.
fn encode_group(
    factory: &ArrowRowGroupWriterFactory,
    schema: &Schema,
    index: usize,
    batch: &RecordBatch,
) -> Result<Vec<ArrowColumnChunk>> {
    let mut writers = factory.create_column_writers(index)?;
    for (c, writer) in writers.iter_mut().enumerate() {
        encode_column(schema, c, writer, std::slice::from_ref(batch))?;
    }
    writers.into_iter().map(|w| Ok(w.close()?)).collect()
}

impl ParquetSink {

    fn append(&mut self, chunks: Vec<ArrowColumnChunk>) -> Result<()> {
        let mut group = self.writer.next_row_group()?;
        for chunk in chunks {
            chunk.append_to_row_group(&mut group)?;
        }
        group.close()?;
        self.groups_written += 1;
        Ok(())
    }

    /// Hands the pending streamed rows to the column encoders (one thread per
    /// column), closing row groups as they fill up.
    fn encode_pending(&mut self) -> Result<()> {
        let mut pending = std::mem::take(&mut self.pending).into_iter();
        let mut carry: Option<RecordBatch> = None;
        while self.pending_rows > 0 {
            let room = ROW_GROUP_ROWS - self.open_rows;
            let mut part = Vec::new();
            let mut taken = 0;
            while taken < room {
                let Some(batch) = carry.take().or_else(|| pending.next()) else { break };
                let n = batch.num_rows().min(room - taken);
                if n < batch.num_rows() {
                    carry = Some(batch.slice(n, batch.num_rows() - n));
                    part.push(batch.slice(0, n));
                } else {
                    part.push(batch);
                }
                taken += n;
            }
            if self.open.is_none() {
                self.open = Some(self.factory.create_column_writers(self.groups_written)?);
            }
            let (schema, writers) = (&self.schema, self.open.as_mut().unwrap());
            self.column_pool.install(|| {
                writers.par_iter_mut().enumerate().try_for_each(|(c, writer)| encode_column(schema, c, writer, &part))
            })?;
            self.open_rows += taken;
            self.pending_rows -= taken;
            if self.open_rows == ROW_GROUP_ROWS {
                self.close_group()?;
            }
        }
        Ok(())
    }

    /// Finishes the row group being streamed, if any.
    fn close_group(&mut self) -> Result<()> {
        if let Some(writers) = self.open.take() {
            let chunks = writers.into_iter().map(|w| Ok(w.close()?)).collect::<Result<Vec<_>>>()?;
            self.append(chunks)?;
            self.open_rows = 0;
        }
        Ok(())
    }
}

fn write_csv(w: &mut csv::Writer<File>, wrote_header: &mut bool, batch: &RecordBatch) -> Result<()> {
    if !*wrote_header {
        w.write_record(batch.schema().fields().iter().map(|f| f.name().as_str()))?;
        *wrote_header = true;
    }
    let columns: Vec<StringArray> = batch
        .columns()
        .iter()
        .map(|c| Ok(arrow_array::cast::AsArray::as_string::<i32>(&arrow_cast::cast(c, &DataType::Utf8)?).clone()))
        .collect::<Result<_>>()?;
    for row in 0..batch.num_rows() {
        w.write_record(columns.iter().map(|c| c.value(row)))?;
    }
    Ok(())
}

impl Sink {
    pub fn create(path: &str, schema: Arc<Schema>) -> Result<Sink> {
        let file = File::create(path).with_context(|| format!("creating {path}"))?;
        if path.ends_with(".csv") {
            Ok(Sink::Csv(csv::Writer::from_writer(file), false))
        } else {
            let mut props = WriterProperties::builder().set_compression(Compression::SNAPPY);
            // Record ids are (nearly) all distinct within a row group, so a
            // dictionary for them is wasted work; they pack well as deltas.
            for field in schema.fields() {
                if field.data_type() == &DataType::Int64 {
                    let path = ColumnPath::from(field.name().as_str());
                    props = props
                        .set_column_dictionary_enabled(path.clone(), false)
                        .set_column_encoding(path, Encoding::DELTA_BINARY_PACKED);
                }
            }
            let writer = ArrowWriter::try_new(file, schema.clone(), Some(props.build()))?;
            let (writer, factory) = writer.into_serialized_writer()?;
            let threads = schema.fields().len().min(rayon::current_num_threads()).clamp(1, MAX_ENCODER_THREADS);
            let column_pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
            Ok(Sink::Parquet(Box::new(ParquetSink {
                writer,
                factory,
                column_pool,
                schema,
                open: None,
                open_rows: 0,
                pending: Vec::new(),
                pending_rows: 0,
                groups_written: 0,
            })))
        }
    }

    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        match self {
            Sink::Parquet(p) => {
                p.pending_rows += batch.num_rows();
                p.pending.push(batch.clone());
                if p.pending_rows >= ENCODE_ROWS {
                    p.encode_pending()?;
                }
            }
            Sink::Csv(w, wrote_header) => write_csv(w, wrote_header, batch)?,
        }
        Ok(())
    }

    /// Writes `groups` consecutive pieces of the output, `make(i)` being the
    /// `i`-th (a full row group each, except possibly the last). For Parquet
    /// several are built and encoded at a time, on all threads.
    pub fn write_groups(&mut self, groups: usize, make: impl Fn(usize) -> Result<RecordBatch> + Sync) -> Result<()> {
        match self {
            Sink::Parquet(p) => {
                p.encode_pending()?;
                p.close_group()?;
                let all: Vec<usize> = (0..groups).collect();
                for wave in all.chunks(rayon::current_num_threads().max(1)) {
                    let (first, factory, schema) = (p.groups_written, &p.factory, &*p.schema);
                    let encoded: Vec<Vec<ArrowColumnChunk>> = wave
                        .par_iter()
                        .map(|&g| encode_group(factory, schema, first + g - wave[0], &make(g)?))
                        .collect::<Result<_>>()?;
                    for chunks in encoded {
                        p.append(chunks)?;
                    }
                }
            }
            Sink::Csv(w, wrote_header) => {
                for g in 0..groups {
                    write_csv(w, wrote_header, &make(g)?)?;
                }
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        match self {
            Sink::Parquet(mut p) => {
                p.encode_pending()?;
                p.close_group()?;
                p.writer.close()?;
            }
            Sink::Csv(mut w, _) => w.flush()?,
        }
        Ok(())
    }
}

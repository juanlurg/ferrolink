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

pub struct ParquetSink {
    writer: SerializedFileWriter<File>,
    factory: ArrowRowGroupWriterFactory,
    schema: Arc<Schema>,
    /// Threads that encode the columns of a streamed row group. They are
    /// separate from the global pool because its workers may be the very
    /// threads waiting for this sink to take more rows.
    column_pool: rayon::ThreadPool,
    /// Batches waiting for enough rows to fill a row group.
    pending: Vec<RecordBatch>,
    pending_rows: usize,
    groups_written: usize,
}

/// Writes record batches as Parquet or CSV depending on the file extension.
pub enum Sink {
    Parquet(Box<ParquetSink>),
    Csv(csv::Writer<File>, bool),
}

impl ParquetSink {
    /// Encodes the columns of one row group (given as consecutive batches),
    /// one after the other on the calling thread.
    fn encode(&self, index: usize, batches: &[RecordBatch]) -> Result<Vec<ArrowColumnChunk>> {
        let writers = self.factory.create_column_writers(index)?;
        writers.into_iter().enumerate().map(|(c, writer)| self.encode_column(c, writer, batches)).collect()
    }

    /// Like `encode`, with the columns spread over the sink's own threads.
    fn encode_in_parallel(&self, index: usize, batches: &[RecordBatch]) -> Result<Vec<ArrowColumnChunk>> {
        let writers = self.factory.create_column_writers(index)?;
        self.column_pool.install(|| {
            writers.into_par_iter().enumerate().map(|(c, writer)| self.encode_column(c, writer, batches)).collect()
        })
    }

    fn encode_column(&self, c: usize, mut writer: ArrowColumnWriter, batches: &[RecordBatch]) -> Result<ArrowColumnChunk> {
        for batch in batches {
            for leaf in compute_leaves(self.schema.field(c), batch.column(c))? {
                writer.write(&leaf)?;
            }
        }
        Ok(writer.close()?)
    }

    fn append(&mut self, chunks: Vec<ArrowColumnChunk>) -> Result<()> {
        let mut group = self.writer.next_row_group()?;
        for chunk in chunks {
            chunk.append_to_row_group(&mut group)?;
        }
        group.close()?;
        self.groups_written += 1;
        Ok(())
    }

    /// Writes the first `rows` pending rows as one row group.
    fn flush(&mut self, rows: usize) -> Result<()> {
        let mut group = Vec::new();
        let mut taken = 0;
        let mut rest = Vec::new();
        for batch in self.pending.drain(..) {
            let n = batch.num_rows().min(rows - taken);
            if n == batch.num_rows() {
                group.push(batch);
            } else {
                if n > 0 {
                    group.push(batch.slice(0, n));
                }
                rest.push(batch.slice(n, batch.num_rows() - n));
            }
            taken += n;
        }
        self.pending = rest;
        self.pending_rows -= taken;
        if taken > 0 {
            let chunks = self.encode_in_parallel(self.groups_written, &group)?;
            self.append(chunks)?;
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
            // Ids and scores are (nearly) all distinct: building a dictionary
            // for them is wasted work. Integers pack well as deltas instead.
            for field in schema.fields() {
                let path = ColumnPath::from(field.name().as_str());
                match field.data_type() {
                    DataType::Int64 => {
                        props = props
                            .set_column_dictionary_enabled(path.clone(), false)
                            .set_column_encoding(path, Encoding::DELTA_BINARY_PACKED);
                    }
                    DataType::Float64 => props = props.set_column_dictionary_enabled(path, false),
                    _ => {}
                }
            }
            let writer = ArrowWriter::try_new(file, schema.clone(), Some(props.build()))?;
            let (writer, factory) = writer.into_serialized_writer()?;
            let threads = schema.fields().len().min(rayon::current_num_threads()).max(1);
            let column_pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
            Ok(Sink::Parquet(Box::new(ParquetSink {
                writer,
                factory,
                column_pool,
                schema,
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
                while p.pending_rows >= ROW_GROUP_ROWS {
                    p.flush(ROW_GROUP_ROWS)?;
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
                let pending = p.pending_rows;
                p.flush(pending)?;
                let all: Vec<usize> = (0..groups).collect();
                for wave in all.chunks(rayon::current_num_threads().max(1)) {
                    let first = p.groups_written;
                    let encoded: Vec<Vec<ArrowColumnChunk>> = wave
                        .par_iter()
                        .map(|&g| p.encode(first + g - wave[0], &[make(g)?]))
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
                let pending = p.pending_rows;
                p.flush(pending)?;
                p.writer.close()?;
            }
            Sink::Csv(mut w, _) => w.flush()?,
        }
        Ok(())
    }
}

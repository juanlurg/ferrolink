//! Output files: Parquet or CSV, chosen by file extension.

use std::fs::File;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

/// Writes record batches as Parquet or CSV depending on the file extension.
pub enum Sink {
    Parquet(ArrowWriter<File>),
    Csv(csv::Writer<File>, bool),
}

impl Sink {
    pub fn create(path: &str, schema: Arc<Schema>) -> Result<Sink> {
        let file = File::create(path).with_context(|| format!("creating {path}"))?;
        if path.ends_with(".csv") {
            Ok(Sink::Csv(csv::Writer::from_writer(file), false))
        } else {
            let props = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
            Ok(Sink::Parquet(ArrowWriter::try_new(file, schema, Some(props))?))
        }
    }

    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        match self {
            Sink::Parquet(w) => w.write(batch)?,
            Sink::Csv(w, wrote_header) => {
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
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        match self {
            Sink::Parquet(w) => {
                w.close()?;
            }
            Sink::Csv(mut w, _) => w.flush()?,
        }
        Ok(())
    }
}

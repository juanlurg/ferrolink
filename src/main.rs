//! ferrolink: fast probabilistic record linkage and deduplication.

mod blocking;
mod compare;
mod config;
mod data;
mod generate;
mod metrics;
mod predict;
mod remote;
mod sink;
mod train;

use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand};

use blocking::IndexCache;
use config::{Model, Settings};
use data::Dataset;
use predict::PredictOptions;
use remote::Staging;

static START: OnceLock<Instant> = OnceLock::new();

/// Progress line on stderr, prefixed with seconds since start.
#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => {
        eprintln!("[{:8.2}s] {}", $crate::elapsed(), format!($($arg)*))
    };
}

/// Time spent in finer-grained stages, reported in the summary as `<stage>_seconds`.
static STAGES: std::sync::Mutex<Vec<(&'static str, f64)>> = std::sync::Mutex::new(Vec::new());

/// Runs `f`, adding the time it took to `stage`.
pub fn timed<T>(stage: &'static str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    let seconds = start.elapsed().as_secs_f64();
    let mut stages = STAGES.lock().unwrap();
    match stages.iter_mut().find(|(name, _)| *name == stage) {
        Some((_, total)) => *total += seconds,
        None => stages.push((stage, seconds)),
    }
    out
}

pub fn elapsed() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

#[derive(Parser)]
#[command(version, about = "Fast probabilistic record linkage and deduplication (Fellegi-Sunter model)")]
struct Cli {
    /// Worker threads (default: all cores).
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct InputArgs {
    /// CSV or Parquet file, or a directory of them; local path or s3:// URI.
    /// Repeat for several sources; with link_only, records are only compared
    /// across sources.
    #[arg(long, short, required = true)]
    input: Vec<String>,
}

#[derive(Args)]
struct OutputArgs {
    /// Scored pairs, as .parquet or .csv.
    #[arg(long, short)]
    output: Option<String>,
    /// Keep pairs with at least this match probability.
    #[arg(long, default_value_t = 0.5)]
    threshold: f64,
    /// One row per record with its cluster id, as .parquet or .csv.
    #[arg(long)]
    clusters: Option<String>,
    /// Merge records into a cluster when a pair reaches this probability.
    #[arg(long, default_value_t = 0.9)]
    cluster_threshold: f64,
    /// Add gamma_<column> comparison levels to the pairs output.
    #[arg(long)]
    gammas: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Estimate model parameters and save them.
    Train {
        /// Settings file (YAML or JSON).
        #[arg(long, short)]
        settings: String,
        #[command(flatten)]
        input: InputArgs,
        /// Where to save the trained model (JSON).
        #[arg(long, short)]
        model: String,
    },
    /// Score candidate pairs with a trained model and optionally cluster them.
    Predict {
        /// Trained model from `train`.
        #[arg(long, short)]
        model: String,
        #[command(flatten)]
        input: InputArgs,
        #[command(flatten)]
        output: OutputArgs,
    },
    /// Train and predict in one go, loading the data once.
    Run {
        /// Settings file (YAML or JSON).
        #[arg(long, short)]
        settings: String,
        #[command(flatten)]
        input: InputArgs,
        #[command(flatten)]
        output: OutputArgs,
        /// Also save the trained model (JSON).
        #[arg(long, short)]
        model: Option<String>,
    },
    /// Write synthetic people data with known duplicates.
    Generate {
        #[arg(long, default_value_t = 100_000)]
        rows: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Output file, .parquet or .csv.
        #[arg(long, short)]
        output: String,
    },
}

/// Stage timings and counts, printed as one JSON object on stdout.
#[derive(Default)]
struct Summary(serde_json::Map<String, serde_json::Value>);

impl Summary {
    fn set(&mut self, key: &str, value: impl Into<serde_json::Value>) {
        self.0.insert(key.to_string(), value.into());
    }

    /// Runs `f`, recording how long it took under `<stage>_seconds`.
    fn time<T>(&mut self, stage: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let start = Instant::now();
        let out = f()?;
        self.set(&format!("{stage}_seconds"), (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0);
        Ok(out)
    }
}

fn load(settings: &Settings, input: &InputArgs, staging: &mut Staging, summary: &mut Summary) -> Result<Dataset> {
    let ds = summary.time("load", || {
        let local: Vec<String> = input.input.iter().map(|uri| staging.data(uri)).collect::<Result<_>>()?;
        data::load(&local, &input.input, &settings.unique_id, &settings.columns(), settings.lowercase)
    })?;
    log!("loaded {} records, {} columns", ds.n, ds.columns.len());
    summary.set("records", ds.n);
    Ok(ds)
}

fn train(ds: &Dataset, settings: &Settings, indexes: &mut IndexCache, summary: &mut Summary) -> Result<Model> {
    let model = summary.time("train", || train::train(ds, settings, indexes))?;
    eprint!("{}", train::describe(&model));
    Ok(model)
}

fn predict(
    ds: &Dataset,
    model: &Model,
    output: &OutputArgs,
    indexes: &mut IndexCache,
    staging: &mut Staging,
    summary: &mut Summary,
) -> Result<()> {
    for (name, p) in [("--threshold", output.threshold), ("--cluster-threshold", output.cluster_threshold)] {
        if !(0.0..=1.0).contains(&p) {
            bail!("{name} must be a probability between 0 and 1");
        }
    }
    if output.output.is_none() && output.clusters.is_none() {
        bail!("nothing to write: give --output and/or --clusters");
    }
    let opts = PredictOptions {
        output: output.output.as_deref().map(|uri| staging.output(uri)).transpose()?,
        threshold: output.threshold,
        clusters: output.clusters.as_deref().map(|uri| staging.output(uri)).transpose()?,
        cluster_threshold: output.cluster_threshold,
        gammas: output.gammas,
    };
    let stats = summary.time("predict", || predict::predict(ds, model, &opts, indexes))?;
    summary.set("pairs_compared", stats.pairs_compared);
    if output.output.is_some() {
        log!("compared {} pairs, kept {} at probability >= {}", stats.pairs_compared, stats.pairs_kept, output.threshold);
        summary.set("pairs_kept", stats.pairs_kept);
    } else {
        log!("compared {} pairs", stats.pairs_compared);
    }
    if output.clusters.is_some() {
        log!(
            "{} clusters; {} records share a cluster with another record",
            stats.clusters,
            stats.records_in_multi_record_clusters
        );
        summary.set("clusters", stats.clusters);
        summary.set("records_in_multi_record_clusters", stats.records_in_multi_record_clusters);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    elapsed();
    if let Some(threads) = cli.threads {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    }
    let mut summary = Summary::default();
    summary.set("threads", rayon::current_num_threads());

    let mut staging = Staging::new();
    match &cli.command {
        Command::Train { settings, input, model } => {
            let settings = Settings::from_path(&staging.file(settings)?)?;
            let ds = load(&settings, input, &mut staging, &mut summary)?;
            train(&ds, &settings, &mut IndexCache::new(&ds), &mut summary)?.save(&staging.output(model)?)?;
            log!("model saved to {model}");
        }
        Command::Predict { model, input, output } => {
            let model = Model::from_path(&staging.file(model)?)?;
            let ds = load(&model.settings, input, &mut staging, &mut summary)?;
            predict(&ds, &model, output, &mut IndexCache::new(&ds), &mut staging, &mut summary)?;
        }
        Command::Run { settings, input, output, model } => {
            let settings = Settings::from_path(&staging.file(settings)?)?;
            let ds = load(&settings, input, &mut staging, &mut summary)?;
            let mut indexes = IndexCache::new(&ds);
            let trained = train(&ds, &settings, &mut indexes, &mut summary)?;
            if let Some(path) = model {
                trained.save(&staging.output(path)?)?;
            }
            predict(&ds, &trained, output, &mut indexes, &mut staging, &mut summary)?;
        }
        Command::Generate { rows, seed, output } => {
            let local = staging.output(output)?;
            summary.time("generate", || generate::generate(*rows, *seed, &local))?;
            summary.set("records", *rows);
        }
    }
    summary.time("upload", || staging.finish())?;
    for (stage, seconds) in STAGES.lock().unwrap().iter() {
        summary.set(&format!("{stage}_seconds"), (seconds * 1000.0).round() / 1000.0);
    }
    summary.set("total_seconds", (elapsed() * 1000.0).round() / 1000.0);
    println!("{}", serde_json::Value::Object(summary.0));
    Ok(())
}

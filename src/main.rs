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
mod splink;
mod timing;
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

pub fn elapsed() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

#[derive(Parser)]
#[command(version, about = "Fast probabilistic record linkage and deduplication (Fellegi-Sunter model)")]
struct Cli {
    /// Worker threads (default: all cores) for loading, indexing, training
    /// and comparing pairs. While pairs are compared, one more thread
    /// collects the results, and for a Parquet --output it hands the
    /// encoding of the columns to up to min(N, 4, number of output columns)
    /// further threads, waiting while they work. So besides the main
    /// thread, --threads N means N + 1 + min(N, 4) threads at most, of which
    /// up to N + min(N, 4) compute at the same time. CSV output is written
    /// by the collecting thread itself.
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
    /// Add gamma_<name> comparison levels to the pairs output; <name> is the
    /// comparison's output_column_name, or else its column (with _2, _3, ...
    /// appended when several comparisons would share a name).
    #[arg(long)]
    gammas: bool,
    /// Size-aware cluster linking: pairs are applied strongest first, and a
    /// pair joins two groups A and B only if its match weight is at least
    /// the --cluster-threshold weight plus this many bits times
    /// log2(|A| * |B|), so one borderline pair cannot chain two large groups
    /// together. 0 is plain connected components; 1 with
    /// --cluster-threshold 0.5 is a good starting point.
    #[arg(long, value_name = "BITS", default_value_t = 0.0)]
    cluster_size_penalty: f64,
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
    /// Convert a Splink settings / saved-model JSON into a ferrolink model
    /// (or, when it carries no trained parameters, into ferrolink settings).
    ImportSplink {
        /// Splink JSON from `linker.misc.save_model_to_json()` or a settings dict.
        #[arg(long, short)]
        model: String,
        /// ferrolink model (or settings) JSON to write.
        #[arg(long, short)]
        output: String,
        /// Write settings only, dropping any m/u probabilities.
        #[arg(long)]
        settings_only: bool,
        /// How to fill m/u probabilities the JSON lacks (Splink leaves a level
        /// out when training never observed it). `defaults`: Splink's built-in
        /// default m/u for the level's position, which is what Splink itself
        /// scores with when it predicts from this JSON; choose this to
        /// reproduce Splink's output for a saved model. `unobserved`: 1e-6
        /// for both, the placeholder Splink uses only inside the session
        /// that trained the model, before it is saved; scores then differ
        /// from what the saved model gives in Splink. `error`: refuse.
        #[arg(long, value_enum, default_value = "error")]
        missing: splink::Missing,
    },
    /// Convert a ferrolink model into Splink settings JSON (DuckDB dialect).
    ExportSplink {
        /// ferrolink model from `train`.
        #[arg(long, short)]
        model: String,
        /// Splink settings JSON to write.
        #[arg(long, short)]
        output: String,
    },
    /// Print the string metrics for tab-separated pairs on stdin (for
    /// cross-checking against other implementations).
    #[command(hide = true)]
    Metrics,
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
        let cpu = timing::cpu_seconds();
        let out = f()?;
        self.set(&format!("{stage}_seconds"), (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0);
        self.set(&format!("{stage}_cpu_seconds"), ((timing::cpu_seconds() - cpu) * 1000.0).round() / 1000.0);
        Ok(out)
    }
}

fn load(settings: &Settings, input: &InputArgs, staging: &mut Staging, summary: &mut Summary) -> Result<Dataset> {
    if settings.link_type == config::LinkType::LinkOnly && input.input.len() < 2 {
        bail!(
            "link_type is link_only, which only compares records from different --input sources, but {} was given: \
             no pair would ever be compared. Pass each dataset as its own --input (a directory counts as one source), \
             or use dedupe_only / link_and_dedupe",
            if input.input.len() == 1 { "one --input" } else { "no --input" }
        );
    }
    let ds = summary.time("load", || {
        let local: Vec<String> = input.input.iter().map(|uri| staging.data(uri)).collect::<Result<_>>()?;
        data::load(&local, &input.input, &settings.unique_id, &settings.columns(), settings.lowercase, settings.raw_values)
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
    let penalty = output.cluster_size_penalty;
    if !(penalty.is_finite() && penalty >= 0.0) {
        bail!("--cluster-size-penalty must be a finite number of bits, 0 or more (got {penalty})");
    }
    if penalty > 0.0 && output.clusters.is_none() {
        bail!("--cluster-size-penalty only affects clustering: give --clusters as well");
    }
    let opts = PredictOptions {
        output: output.output.as_deref().map(|uri| staging.output(uri)).transpose()?,
        threshold: output.threshold,
        clusters: output.clusters.as_deref().map(|uri| staging.output(uri)).transpose()?,
        cluster_threshold: output.cluster_threshold,
        gammas: output.gammas,
        size_penalty: penalty,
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
        if let Some((links, refused)) = stats.cluster_links {
            summary.set("cluster_links", links);
            summary.set("cluster_links_refused", refused);
        }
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
        Command::ImportSplink { model, output, settings_only, missing } => {
            let path = staging.file(model)?;
            let text = std::fs::read_to_string(&path)?;
            let value: serde_json::Value = serde_json::from_str(&text)?;
            let imported = splink::import(&value, *missing)?;
            for note in &imported.notes {
                log!("note: {note}");
            }
            let out = staging.output(output)?;
            match (imported.model, *settings_only) {
                (Some(m), false) => {
                    m.save(&out)?;
                    log!("trained Splink model converted; ferrolink model saved to {output}");
                    summary.set("wrote", "model");
                }
                (_, true) => {
                    std::fs::write(&out, serde_json::to_string_pretty(&imported.settings)?)?;
                    log!("ferrolink settings saved to {output}");
                    summary.set("wrote", "settings");
                }
                (None, false) => bail!(
                    "{model} has no complete set of m/u probabilities and prior. Pass --missing defaults to fill them with \
                     Splink's built-in defaults by level position (what Splink scores with when it predicts from this \
                     JSON, so this reproduces Splink's output for a saved model); --missing unobserved to use 1e-6 (only \
                     what the Splink session that trained the model used before saving it); or --settings-only to \
                     convert just the settings and train with ferrolink"
                ),
            }
        }
        Command::ExportSplink { model, output } => {
            let model = Model::from_path(&staging.file(model)?)?;
            let value = splink::export(&model)?;
            for warning in splink::export_warnings(&model) {
                log!("warning: {warning}");
            }
            std::fs::write(staging.output(output)?, serde_json::to_string_pretty(&value)?)?;
            log!("Splink settings saved to {output}");
        }
        Command::Metrics => {
            use std::io::{BufRead, Write};
            let stdout = std::io::stdout();
            let mut out = std::io::BufWriter::new(stdout.lock());
            for line in std::io::stdin().lock().lines() {
                let line = line?;
                let Some((a, b)) = line.split_once('\t') else { bail!("expected two tab-separated values: {line:?}") };
                writeln!(
                    out,
                    "{}\t{}\t{:?}\t{:?}\t{:?}",
                    metrics::levenshtein_bounded_str(a, b, 1_000_000),
                    metrics::damerau_levenshtein_str(a, b),
                    metrics::jaro_str(a, b),
                    metrics::jaro_winkler_str(a, b),
                    compare::parse_days_strict(a),
                )?;
            }
            out.flush()?;
            return Ok(());
        }
        Command::Generate { rows, seed, output } => {
            let local = staging.output(output)?;
            summary.time("generate", || generate::generate(*rows, *seed, &local))?;
            summary.set("records", *rows);
        }
    }
    summary.time("upload", || staging.finish())?;
    summary.set("total_seconds", (elapsed() * 1000.0).round() / 1000.0);
    summary.set("detail", timing::detail());
    println!("{}", serde_json::Value::Object(summary.0));
    Ok(())
}

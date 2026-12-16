//! End-to-end runs of the binary on synthetic data with known duplicates.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ferrolink"))
}

fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrolink-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(cmd: &mut Command) -> serde_json::Value {
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "command failed:\n{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

fn read_csv(path: &Path) -> Vec<HashMap<String, String>> {
    let mut reader = csv::Reader::from_path(path).unwrap();
    let headers = reader.headers().unwrap().clone();
    reader
        .records()
        .map(|r| headers.iter().map(String::from).zip(r.unwrap().iter().map(String::from)).collect())
        .collect()
}

fn pairs_within(groups: impl Iterator<Item = u64>) -> u64 {
    groups.map(|n| n * (n - 1) / 2).sum()
}

fn group_sizes<'a, K: std::hash::Hash + Eq + 'a>(keys: impl Iterator<Item = K>) -> impl Iterator<Item = u64> {
    let mut sizes: HashMap<K, u64> = HashMap::new();
    for k in keys {
        *sizes.entry(k).or_default() += 1;
    }
    sizes.into_values()
}

#[test]
fn dedupe_finds_the_planted_duplicates() {
    let dir = workdir("dedupe");
    let data = dir.join("people.csv");
    let pairs = dir.join("pairs.csv");
    let clusters = dir.join("clusters.csv");
    let model = dir.join("model.json");
    run(bin().args(["generate", "--rows", "20000", "--seed", "3", "--output"]).arg(&data));
    let summary = run(bin()
        .args(["run", "--settings", "examples/people.yaml", "--gammas", "--input"])
        .arg(&data)
        .arg("--output")
        .arg(&pairs)
        .arg("--clusters")
        .arg(&clusters)
        .arg("--model")
        .arg(&model));
    assert_eq!(summary["records"], 20000);

    let truth: HashMap<String, String> =
        read_csv(&data).into_iter().map(|r| (r["unique_id"].clone(), r["cluster"].clone())).collect();
    let true_pairs = pairs_within(group_sizes(truth.values()));

    // Scored pairs: mostly true matches, and most true matches found.
    let scored = read_csv(&pairs);
    assert_eq!(scored.len() as u64, summary["pairs_kept"].as_u64().unwrap());
    let correct = scored.iter().filter(|r| truth[&r["unique_id_l"]] == truth[&r["unique_id_r"]]).count() as f64;
    let (precision, recall) = (correct / scored.len() as f64, correct / true_pairs as f64);
    assert!(precision > 0.97, "pair precision {precision}");
    assert!(recall > 0.93, "pair recall {recall}");
    for r in &scored {
        let p: f64 = r["match_probability"].parse().unwrap();
        let w: f64 = r["match_weight"].parse().unwrap();
        assert!((0.5..=1.0).contains(&p));
        assert!((p - 1.0 / (1.0 + (-w).exp2())).abs() < 1e-9);
        assert!((-1..=3).contains(&r["gamma_first_name"].parse::<i32>().unwrap()));
    }

    // Clusters: every record appears once, and clusters line up with the truth.
    let assigned = read_csv(&clusters);
    assert_eq!(assigned.len(), 20000);
    let predicted_pairs = pairs_within(group_sizes(assigned.iter().map(|r| &r["cluster_id"])));
    let agreeing = pairs_within(group_sizes(assigned.iter().map(|r| (&r["cluster_id"], &truth[&r["unique_id"]]))));
    let (precision, recall) = (agreeing as f64 / predicted_pairs as f64, agreeing as f64 / true_pairs as f64);
    assert!(precision > 0.98, "cluster precision {precision}");
    assert!(recall > 0.93, "cluster recall {recall}");

    // A saved model reproduces the same predictions without retraining.
    let again = dir.join("pairs_again.csv");
    let summary2 = run(bin().args(["predict", "--model"]).arg(&model).arg("--input").arg(&data).arg("--output").arg(&again));
    assert_eq!(summary2["pairs_kept"], summary["pairs_kept"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn link_only_compares_across_files() {
    let dir = workdir("link");
    let data = dir.join("people.csv");
    run(bin().args(["generate", "--rows", "20000", "--seed", "4", "--output"]).arg(&data));

    // Split into two files, keeping at most one record per entity in each, so
    // every true match is a cross-file match.
    let rows = read_csv(&data);
    let columns = ["unique_id", "first_name", "surname", "dob", "city", "email", "cluster"];
    let (left, right) = (dir.join("left.csv"), dir.join("right.csv"));
    let mut writers = [csv::Writer::from_path(&left).unwrap(), csv::Writer::from_path(&right).unwrap()];
    for w in &mut writers {
        w.write_record(columns).unwrap();
    }
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut truth: HashMap<&str, &str> = HashMap::new();
    for r in &rows {
        let copies = seen.entry(&r["cluster"]).or_default();
        if *copies < 2 {
            writers[*copies].write_record(columns.iter().map(|c| &r[*c])).unwrap();
            truth.insert(&r["unique_id"], &r["cluster"]);
        }
        *copies += 1;
    }
    drop(writers);
    let true_pairs = seen.values().filter(|&&c| c >= 2).count() as f64;

    let settings = dir.join("settings.json");
    let mut config: serde_json::Value =
        serde_norway::from_str(&std::fs::read_to_string("examples/people.yaml").unwrap()).unwrap();
    config["link_type"] = "link_only".into();
    std::fs::write(&settings, config.to_string()).unwrap();

    let pairs = dir.join("pairs.csv");
    run(bin()
        .args(["run", "--settings"])
        .arg(&settings)
        .arg("--input")
        .arg(&left)
        .arg("--input")
        .arg(&right)
        .arg("--output")
        .arg(&pairs));
    let scored = read_csv(&pairs);
    assert!(scored.iter().all(|r| r["source_dataset_l"] != r["source_dataset_r"]));
    let correct = scored.iter().filter(|r| truth[r["unique_id_l"].as_str()] == truth[r["unique_id_r"].as_str()]).count() as f64;
    let (precision, recall) = (correct / scored.len() as f64, correct / true_pairs);
    assert!(precision > 0.97, "precision {precision}");
    assert!(recall > 0.93, "recall {recall}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Runs `cmd` like `run`, failing instead of hanging if it does not finish.
fn run_within(cmd: &mut Command, seconds: u64) -> serde_json::Value {
    let mut child = cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(seconds);
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if std::time::Instant::now() > deadline {
            child.kill().unwrap();
            panic!("command did not finish within {seconds} s");
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    serde_json::from_slice(&out.stdout).unwrap()
}

/// Keeping every compared pair makes the output the bottleneck: several
/// Parquet row groups are encoded while the comparing threads wait for the
/// writer. The run must finish, and the Parquet file must hold exactly the
/// pairs and scores of the CSV output, with one cluster row per record.
#[test]
fn parquet_output_of_every_pair_matches_csv() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float64Type, Int64Type};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let dir = workdir("keepall");
    let data = dir.join("people.parquet");
    run(bin().args(["generate", "--rows", "150000", "--seed", "5", "--output"]).arg(&data));
    let model = dir.join("model.json");
    run(bin().args(["train", "--settings", "examples/people.yaml", "--input"]).arg(&data).arg("--model").arg(&model));
    let predict = |pairs: &Path, clusters: &Path| {
        run_within(
            bin()
                .args(["predict", "--threshold", "0", "--model"])
                .arg(&model)
                .arg("--input")
                .arg(&data)
                .arg("--output")
                .arg(pairs)
                .arg("--clusters")
                .arg(clusters),
            300,
        )
    };
    let summary = predict(&dir.join("pairs.parquet"), &dir.join("clusters.parquet"));
    let kept = summary["pairs_kept"].as_u64().unwrap();
    assert_eq!(kept, summary["pairs_compared"].as_u64().unwrap());
    assert!(kept > 2 * (1 << 20), "want several row groups, got {kept} pairs");
    predict(&dir.join("pairs.csv"), &dir.join("clusters.csv"));

    let read = |path: &Path| -> Vec<arrow_array::RecordBatch> {
        let file = std::fs::File::open(path).unwrap();
        ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap().map(|b| b.unwrap()).collect()
    };
    let mut from_parquet: Vec<(i64, i64, u64, u64)> = Vec::new();
    for batch in read(&dir.join("pairs.parquet")) {
        let l = batch.column_by_name("unique_id_l").unwrap().as_primitive::<Int64Type>();
        let r = batch.column_by_name("unique_id_r").unwrap().as_primitive::<Int64Type>();
        let w = batch.column_by_name("match_weight").unwrap().as_primitive::<Float64Type>();
        let p = batch.column_by_name("match_probability").unwrap().as_primitive::<Float64Type>();
        for i in 0..batch.num_rows() {
            from_parquet.push((l.value(i), r.value(i), w.value(i).to_bits(), p.value(i).to_bits()));
        }
    }
    let mut from_csv: Vec<(i64, i64, u64, u64)> = read_csv(&dir.join("pairs.csv"))
        .iter()
        .map(|r| {
            let float = |name: &str| r[name].parse::<f64>().unwrap().to_bits();
            (r["unique_id_l"].parse().unwrap(), r["unique_id_r"].parse().unwrap(), float("match_weight"), float("match_probability"))
        })
        .collect();
    from_parquet.sort_unstable();
    from_csv.sort_unstable();
    assert_eq!(from_parquet.len() as u64, kept);
    assert!(from_parquet == from_csv, "Parquet and CSV pairs differ");

    let mut clusters_parquet: Vec<(i64, i64)> = Vec::new();
    for batch in read(&dir.join("clusters.parquet")) {
        let id = batch.column_by_name("unique_id").unwrap().as_primitive::<Int64Type>();
        let cluster = batch.column_by_name("cluster_id").unwrap().as_primitive::<Int64Type>();
        clusters_parquet.extend((0..batch.num_rows()).map(|i| (id.value(i), cluster.value(i))));
    }
    let clusters_csv: Vec<(i64, i64)> = read_csv(&dir.join("clusters.csv"))
        .iter()
        .map(|r| (r["unique_id"].parse().unwrap(), r["cluster_id"].parse().unwrap()))
        .collect();
    assert_eq!(clusters_parquet.len(), 150_000);
    assert_eq!(clusters_parquet, clusters_csv);
    std::fs::remove_dir_all(&dir).unwrap();
}

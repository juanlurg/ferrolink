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

/// Runs a command that must fail and returns what it printed on stderr.
fn fails(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    assert!(!out.status.success(), "command should have failed");
    String::from_utf8_lossy(&out.stderr).into_owned()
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
    let clusters = dir.join("clusters.csv");
    run(bin()
        .args(["run", "--settings"])
        .arg(&settings)
        .arg("--input")
        .arg(&left)
        .arg("--input")
        .arg(&right)
        .arg("--output")
        .arg(&pairs)
        .arg("--clusters")
        .arg(&clusters));
    let scored = read_csv(&pairs);
    assert!(scored.iter().all(|r| r["source_dataset_l"] != r["source_dataset_r"]));
    // Clusters say which source each record is from; the ids do not repeat
    // across the two files here, so a cluster is still named by a plain id.
    let clustered = read_csv(&clusters);
    assert_eq!(clustered.len(), truth.len());
    let sources: std::collections::HashSet<&str> = clustered.iter().map(|r| r["source_dataset"].as_str()).collect();
    assert_eq!(sources.len(), 2);
    assert!(clustered.iter().all(|r| r["cluster_id"].parse::<i64>().is_ok()));

    // link_only with a single input can never compare anything: an error, not zero pairs.
    let message = fails(bin().args(["run", "--settings"]).arg(&settings).arg("--input").arg(&left).arg("--output").arg(&pairs));
    assert!(message.contains("link_only") && message.contains("--input"), "{message}");

    // The same two files with ids renumbered from 0 in each: an id now names
    // a record only together with its source, and so does a cluster id.
    let (left2, right2) = (dir.join("left2.csv"), dir.join("right2.csv"));
    for (from, to) in [(&left, &left2), (&right, &right2)] {
        let mut w = csv::Writer::from_path(to).unwrap();
        w.write_record(columns).unwrap();
        for (i, r) in read_csv(from).iter().enumerate() {
            w.write_record(columns.iter().map(|c| if *c == "unique_id" { i.to_string() } else { r[*c].clone() })).unwrap();
        }
    }
    let summary = run(bin()
        .args(["run", "--settings"])
        .arg(&settings)
        .arg("--input")
        .arg(&left2)
        .arg("--input")
        .arg(&right2)
        .arg("--clusters")
        .arg(&clusters));
    let clustered = read_csv(&clusters);
    let records: std::collections::HashSet<(&str, &str)> =
        clustered.iter().map(|r| (r["source_dataset"].as_str(), r["unique_id"].as_str())).collect();
    assert_eq!(records.len(), clustered.len());
    let cluster_ids: std::collections::HashSet<&str> = clustered.iter().map(|r| r["cluster_id"].as_str()).collect();
    assert_eq!(cluster_ids.len() as u64, summary["clusters"].as_u64().unwrap());
    // Every cluster is named "<source>-__-<id>" after a record that is in it.
    for r in &clustered {
        let (source, id) = r["cluster_id"].split_once("-__-").expect("qualified cluster id");
        assert!(records.contains(&(source, id)));
    }
    let named_after_itself =
        clustered.iter().filter(|r| r["cluster_id"] == format!("{}-__-{}", r["source_dataset"], r["unique_id"])).count();
    assert_eq!(named_after_itself, cluster_ids.len());
    let correct = scored.iter().filter(|r| truth[r["unique_id_l"].as_str()] == truth[r["unique_id_r"].as_str()]).count() as f64;
    let (precision, recall) = (correct / scored.len() as f64, correct / true_pairs);
    assert!(precision > 0.97, "precision {precision}");
    assert!(recall > 0.93, "recall {recall}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Splink reads each record's source from the source-dataset column when the
/// input has one; ferrolink reads it from the `--input` file. With
/// `raw_values` (every Splink model) such an input is refused rather than
/// scored on other pairs than Splink would compare.
#[test]
fn link_models_refuse_an_input_with_a_source_dataset_column() {
    let dir = workdir("source-column");
    let data = dir.join("people.csv");
    run(bin().args(["generate", "--rows", "4000", "--seed", "5", "--output"]).arg(&data));
    let rows = read_csv(&data);
    let columns = ["unique_id", "first_name", "surname", "dob", "city", "email"];
    // The two halves, plain and with an extra column holding a source label.
    let halves = |extra: Option<&str>| -> [PathBuf; 2] {
        let tag = extra.unwrap_or("plain");
        let paths = [dir.join(format!("left_{tag}.csv")), dir.join(format!("right_{tag}.csv"))];
        let mut writers = paths.each_ref().map(|p| csv::Writer::from_path(p).unwrap());
        for w in &mut writers {
            w.write_record(columns.iter().copied().chain(extra)).unwrap();
        }
        for (i, r) in rows.iter().enumerate() {
            let label = if i % 4 < 2 { "x" } else { "y" };
            writers[i % 2].write_record(columns.iter().map(|c| r[*c].as_str()).chain(extra.map(|_| label))).unwrap();
        }
        paths
    };
    let (plain, with_default, with_grp) = (halves(None), halves(Some("source_dataset")), halves(Some("grp")));

    let write_settings = |name: &str, link_type: &str, raw: bool| -> PathBuf {
        let mut config: serde_json::Value =
            serde_norway::from_str(&std::fs::read_to_string("examples/people.yaml").unwrap()).unwrap();
        config["link_type"] = link_type.into();
        config["raw_values"] = raw.into();
        let path = dir.join(name);
        std::fs::write(&path, config.to_string()).unwrap();
        path
    };
    let export = |settings: &Path, tag: &str| -> (PathBuf, serde_json::Value) {
        let (model, splink) = (dir.join(format!("model_{tag}.json")), dir.join(format!("splink_{tag}.json")));
        run(bin().args(["train", "--settings"]).arg(settings).arg("--input").arg(&plain[0]).arg("--input").arg(&plain[1]).arg("--model").arg(&model));
        run(bin().args(["export-splink", "--model"]).arg(&model).arg("--output").arg(&splink));
        let value = serde_json::from_str(&std::fs::read_to_string(&splink).unwrap()).unwrap();
        (splink, value)
    };
    let predict = |model: &Path, inputs: &[PathBuf; 2]| -> Command {
        let mut cmd = bin();
        cmd.args(["predict", "--model"]).arg(model).arg("--input").arg(&inputs[0]).arg("--input").arg(&inputs[1]);
        cmd.arg("--output").arg(dir.join("pairs.csv"));
        cmd
    };

    for link_type in ["link_only", "link_and_dedupe"] {
        let (splink, mut value) = export(&write_settings("raw.json", link_type, true), link_type);
        assert_eq!(value["link_type"], link_type);
        // Without the column the sources are the files, as in Splink.
        let summary = run(&mut predict(&splink, &plain));
        assert!(summary["pairs_kept"].as_u64().unwrap() > 0);
        let message = fails(&mut predict(&splink, &with_default));
        assert!(message.contains(link_type) && message.contains("\"source_dataset\"") && message.contains("--input"), "{message}");
        // The column Splink reads is the one the settings name.
        run(&mut predict(&splink, &with_grp));
        value["source_dataset_column_name"] = "grp".into();
        let renamed = dir.join("splink_grp.json");
        std::fs::write(&renamed, value.to_string()).unwrap();
        let message = fails(&mut predict(&renamed, &with_grp));
        assert!(message.contains("\"grp\""), "{message}");
        run(&mut predict(&renamed, &with_default));
        // The name survives a conversion in both directions.
        let (converted, back) = (dir.join("converted.json"), dir.join("back.json"));
        run(bin().args(["import-splink", "--model"]).arg(&renamed).arg("--output").arg(&converted));
        let model: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&converted).unwrap()).unwrap();
        assert_eq!(model["settings"]["source_dataset_column"], "grp");
        assert!(fails(&mut predict(&converted, &with_grp)).contains("\"grp\""));
        run(bin().args(["export-splink", "--model"]).arg(&converted).arg("--output").arg(&back));
        let back: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&back).unwrap()).unwrap();
        assert_eq!(back["source_dataset_column_name"], "grp");
    }

    // dedupe_only never reads the column in Splink, and native values
    // (raw_values off) make no promise about Splink: both are accepted.
    let (dedupe, _) = export(&write_settings("dedupe.json", "dedupe_only", true), "dedupe");
    run(&mut predict(&dedupe, &with_default));
    let native = write_settings("native.json", "link_only", false);
    let mut cmd = bin();
    cmd.args(["run", "--settings"]).arg(&native).arg("--input").arg(&with_default[0]).arg("--input").arg(&with_default[1]);
    run(cmd.arg("--output").arg(dir.join("pairs.csv")));
    let _ = std::fs::remove_dir_all(&dir);
}

/// With `raw_values` the pair output is meant to equal Splink's row for row,
/// so `_l` is the record Splink puts on the left: the smaller id for
/// `dedupe_only`, the smaller `source-__-id` text for links, and the source
/// that sorts first for a two-source `link_only`. Native settings keep
/// input order.
#[test]
fn raw_values_orient_pairs_as_splink_does() {
    let dir = workdir("orientation");
    let data = dir.join("people.csv");
    run(bin().args(["generate", "--rows", "4000", "--seed", "6", "--output"]).arg(&data));
    let mut rows = read_csv(&data);
    // Ids descend in file order, so input order is never Splink's order.
    rows.reverse();
    let columns = ["unique_id", "first_name", "surname", "dob", "city", "email"];
    let write = |name: &str, keep: &dyn Fn(usize) -> bool, id: &dyn Fn(&str) -> String| -> PathBuf {
        let path = dir.join(name);
        let mut w = csv::Writer::from_path(&path).unwrap();
        w.write_record(columns).unwrap();
        for (_, r) in rows.iter().enumerate().filter(|(i, _)| keep(*i)) {
            w.write_record(columns.iter().map(|c| if *c == "unique_id" { id(&r[*c]) } else { r[*c].clone() })).unwrap();
        }
        path
    };
    let plain = |id: &str| id.to_string();
    let whole = write("whole.csv", &|_| true, &plain);
    // Unpadded text ids: "p10" sorts before "p9".
    let text = write("text.csv", &|_| true, &|id| format!("p{id}"));
    // Named so that the second input given is the one that sorts first.
    let (b, a) = (write("b.csv", &|i| i % 2 == 0, &plain), write("a.csv", &|i| i % 2 == 1, &plain));

    let settings = |link_type: &str, raw: bool| -> PathBuf {
        let mut config: serde_json::Value =
            serde_norway::from_str(&std::fs::read_to_string("examples/people.yaml").unwrap()).unwrap();
        config["link_type"] = link_type.into();
        config["raw_values"] = raw.into();
        let path = dir.join(format!("{link_type}_{raw}.json"));
        std::fs::write(&path, config.to_string()).unwrap();
        path
    };
    let pairs = |settings: &Path, inputs: &[&PathBuf]| -> Vec<HashMap<String, String>> {
        let out = dir.join("pairs.csv");
        let mut cmd = bin();
        cmd.args(["run", "--threshold", "0", "--settings"]).arg(settings).arg("--output").arg(&out);
        for input in inputs {
            cmd.arg("--input").arg(input);
        }
        run(&mut cmd);
        let rows = read_csv(&out);
        assert!(rows.len() > 1000, "{} pairs", rows.len());
        rows
    };
    let number = |r: &HashMap<String, String>, side: &str| r[&format!("unique_id_{side}")].parse::<i64>().unwrap();
    let unordered = |rows: &[HashMap<String, String>]| -> std::collections::BTreeSet<(i64, i64, String)> {
        rows.iter().map(|r| (number(r, "l").min(number(r, "r")), number(r, "l").max(number(r, "r")), r["match_weight"].clone())).collect()
    };

    // dedupe_only: the smaller id on the left, as a number or as text.
    let raw = pairs(&settings("dedupe_only", true), &[&whole]);
    assert!(raw.iter().all(|r| number(r, "l") < number(r, "r")));
    let native = pairs(&settings("dedupe_only", false), &[&whole]);
    assert!(native.iter().all(|r| number(r, "l") > number(r, "r")), "native settings keep input order");
    // Only the orientation differs (this data has nothing raw_values reads differently).
    assert_eq!(unordered(&raw), unordered(&native));
    let by_text = pairs(&settings("dedupe_only", true), &[&text]);
    assert!(by_text.iter().all(|r| r["unique_id_l"] < r["unique_id_r"]));
    assert!(by_text.iter().any(|r| r["unique_id_l"][1..].parse::<i64>().unwrap() > r["unique_id_r"][1..].parse::<i64>().unwrap()));

    // link_and_dedupe: the smaller "source-__-id" as text, so 10 comes before 9.
    let key = |r: &HashMap<String, String>, side: &str| format!("{}-__-{}", r[&format!("source_dataset_{side}")], r[&format!("unique_id_{side}")]);
    let linked = pairs(&settings("link_and_dedupe", true), &[&b, &a]);
    assert!(linked.iter().all(|r| key(r, "l") < key(r, "r")));
    assert!(linked.iter().any(|r| r["source_dataset_l"] == r["source_dataset_r"] && number(r, "l") > number(r, "r")));
    assert!(linked.iter().any(|r| r["source_dataset_l"] != r["source_dataset_r"]));

    // link_only with two sources: the source that sorts first is on the
    // left, whichever --input came first.
    let (a_name, b_name) = (a.to_str().unwrap(), b.to_str().unwrap());
    for inputs in [[&b, &a], [&a, &b]] {
        let across = pairs(&settings("link_only", true), &inputs);
        assert!(across.iter().all(|r| r["source_dataset_l"] == a_name && r["source_dataset_r"] == b_name));
    }
    let across = pairs(&settings("link_only", false), &[&b, &a]);
    assert!(across.iter().all(|r| r["source_dataset_l"] == b_name), "native settings keep input order");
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

fn sorted_lines(path: &Path) -> Vec<String> {
    let mut lines: Vec<String> = std::fs::read_to_string(path).unwrap().lines().map(String::from).collect();
    lines.sort();
    lines
}

/// Options and messages around the model: gamma names for two comparisons of
/// one column, the portable scan path, size-aware clustering, and the Splink
/// import / export wording.
#[test]
fn options_and_messages() {
    let dir = workdir("options");
    let data = dir.join("people.csv");
    run(bin().args(["generate", "--rows", "20000", "--seed", "6", "--output"]).arg(&data));
    let settings = dir.join("settings.json");
    let mut config: serde_json::Value =
        serde_norway::from_str(&std::fs::read_to_string("examples/people.yaml").unwrap()).unwrap();
    config["comparisons"].as_array_mut().unwrap().push(serde_json::json!({"column": "first_name", "levels": [{"levenshtein": 1}]}));
    std::fs::write(&settings, config.to_string()).unwrap();

    let train_and_predict = |tag: &str, portable: bool| -> (PathBuf, PathBuf, PathBuf) {
        let (pairs, clusters, model) =
            (dir.join(format!("pairs_{tag}.csv")), dir.join(format!("clusters_{tag}.csv")), dir.join(format!("model_{tag}.json")));
        let mut cmd = bin();
        if portable {
            cmd.env("FERROLINK_NO_POPCNT", "1");
        }
        run(cmd
            .args(["run", "--gammas", "--settings"])
            .arg(&settings)
            .arg("--input")
            .arg(&data)
            .arg("--output")
            .arg(&pairs)
            .arg("--clusters")
            .arg(&clusters)
            .arg("--model")
            .arg(&model));
        (pairs, clusters, model)
    };
    let (pairs, clusters, model) = train_and_predict("default", false);

    // Two comparisons of first_name: two differently named gamma columns.
    let header = std::fs::read_to_string(&pairs).unwrap().lines().next().unwrap().to_string();
    let names: Vec<&str> = header.split(',').collect();
    assert!(names.contains(&"gamma_first_name") && names.contains(&"gamma_first_name_2"), "{header}");
    let distinct: std::collections::HashSet<&str> = names.iter().copied().collect();
    assert_eq!(distinct.len(), names.len(), "{header}");

    // The scan and sampling loops for CPUs without a population-count
    // instruction give the very same model, pairs, weights and clusters.
    let (pairs_portable, clusters_portable, model_portable) = train_and_predict("portable", true);
    assert_eq!(std::fs::read(&model).unwrap(), std::fs::read(&model_portable).unwrap());
    assert_eq!(sorted_lines(&pairs), sorted_lines(&pairs_portable));
    assert_eq!(std::fs::read(&clusters).unwrap(), std::fs::read(&clusters_portable).unwrap());

    // Size-aware clustering: 0 is exactly the default; a penalty only splits clusters.
    let cluster = |tag: &str, args: &[&str]| -> (serde_json::Value, PathBuf) {
        let out = dir.join(format!("clusters_{tag}.csv"));
        let summary = run(bin().args(["predict", "--model"]).arg(&model).arg("--input").arg(&data).arg("--clusters").arg(&out).args(args));
        (summary, out)
    };
    let (_, plain) = cluster("plain", &[]);
    assert_eq!(std::fs::read(&plain).unwrap(), std::fs::read(&clusters).unwrap());
    let (summary, zero) = cluster("zero", &["--cluster-size-penalty", "0"]);
    assert_eq!(std::fs::read(&zero).unwrap(), std::fs::read(&clusters).unwrap());
    assert!(summary.get("cluster_links").is_none());
    let (loose, _) = cluster("loose", &["--cluster-threshold", "0.5"]);
    let (sized, sized_path) = cluster("sized", &["--cluster-threshold", "0.5", "--cluster-size-penalty", "1"]);
    let (again, again_path) = cluster("again", &["--cluster-threshold", "0.5", "--cluster-size-penalty", "1", "--threads", "2"]);
    assert!(sized["clusters"].as_u64().unwrap() >= loose["clusters"].as_u64().unwrap());
    assert!(sized["cluster_links"].as_u64().unwrap() > 0);
    assert_eq!(sized["cluster_links_refused"], again["cluster_links_refused"]);
    assert_eq!(std::fs::read(&sized_path).unwrap(), std::fs::read(&again_path).unwrap());
    for bad in ["-1", "NaN", "inf", "-inf"] {
        let message = fails(bin()
            .args(["predict", "--model"])
            .arg(&model)
            .arg("--input")
            .arg(&data)
            .arg("--clusters")
            .arg(dir.join("bad.csv"))
            .arg(format!("--cluster-size-penalty={bad}")));
        assert!(message.contains("--cluster-size-penalty"), "{bad}: {message}");
    }
    let message = fails(bin()
        .args(["predict", "--cluster-size-penalty", "1", "--model"])
        .arg(&model)
        .arg("--input")
        .arg(&data)
        .arg("--output")
        .arg(dir.join("bad.csv")));
    assert!(message.contains("--clusters"), "{message}");

    // Exporting a native model works, with a warning about what Splink cannot be told.
    let exported = dir.join("splink.json");
    let out = bin().args(["export-splink", "--model"]).arg(&model).arg("--output").arg(&exported).output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("warning") && stderr.contains("raw_values"), "{stderr}");
    let splink: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&exported).unwrap()).unwrap();
    let names: Vec<&str> = splink["comparisons"].as_array().unwrap().iter().map(|c| c["output_column_name"].as_str().unwrap()).collect();
    assert_eq!(names, ["first_name", "surname", "dob", "city", "email", "first_name_2"]);

    // A Splink model with a level that has no m/u: the errors and the help
    // point at `--missing defaults`, which is what reproduces Splink (in the
    // session that trained the model as well as from the saved JSON); 1e-6
    // is never presented as something Splink scores with.
    let mut untrained = splink.clone();
    untrained["comparisons"][0]["comparison_levels"][2].as_object_mut().unwrap().remove("m_probability");
    let untrained_path = dir.join("untrained.json");
    std::fs::write(&untrained_path, untrained.to_string()).unwrap();
    let message =
        fails(bin().args(["predict", "--model"]).arg(&untrained_path).arg("--input").arg(&data).arg("--output").arg(dir.join("bad.csv")));
    assert!(message.contains("--missing defaults") && !message.contains("--missing unobserved"), "{message}");
    let converted = dir.join("converted.json");
    let message = fails(bin().args(["import-splink", "--model"]).arg(&untrained_path).arg("--output").arg(&converted));
    assert!(message.contains("--missing defaults") && message.contains("reproduces Splink's output"), "{message}");
    assert!(message.contains("session that trained the model") && !message.contains("unobserved"), "{message}");
    let help = String::from_utf8(bin().args(["import-splink", "--help"]).output().unwrap().stdout).unwrap();
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(help.contains("both in the session that trained the model and when it predicts from the saved JSON"), "{help}");
    assert!(help.contains("`unobserved`: 1e-6 for each missing value, an alternative fill that does not reproduce Splink's scores"), "{help}");
    run(bin().args(["import-splink", "--missing", "defaults", "--model"]).arg(&untrained_path).arg("--output").arg(&converted));
    let _ = std::fs::remove_dir_all(&dir);
}

# ferrolink

Fast probabilistic record linkage and deduplication: the same Fellegi-Sunter
model as [Splink](https://github.com/moj-analytical-services/splink), as a
single multi-threaded Rust binary that reads and writes Parquet/CSV locally or
on S3.

It is built to be cheap to run: no database or cluster, a few seconds of CPU
per million records, and memory that grows with the number of records rather
than the number of candidate pairs.

## Benchmark

Same synthetic data, same blocking rules, same comparisons, same thresholds,
full pipeline (load, train, predict, cluster) on one 4-vCPU machine (Intel Xeon
2.1 GHz, 15 GB RAM). Splink is 5.0.0 on its DuckDB backend. Accuracy is
measured against the generator's known duplicates.

| Records | Candidate pairs | Tool | Total time | Peak memory | Pair precision | Pair recall |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 100,000 | 1.2M | **ferrolink** | **0.6 s** | 0.04 GB | 99.58% | 96.29% |
| 100,000 | 1.2M | Splink | 13.7 s | 0.44 GB | 99.61% | 96.25% |
| 1,000,000 | 111.8M | **ferrolink** | **5.5 s** | 0.21 GB | 98.94% | 95.08% |
| 1,000,000 | 111.8M | Splink | 121.8 s | 9.25 GB | 98.99% | 94.66% |
| 10,000,000 | 216.3M | **ferrolink** | **20.2 s** | 1.71 GB | 98.73% | 88.99% |
| 10,000,000 | 216.3M | Splink | 302.1 s | 11.51 GB | 98.71% | 88.12% |

That is 15-22x faster end to end, on 7-44x less memory. The first two rows use
[examples/people.yaml](examples/people.yaml); the 10M row uses the tighter
blocking of [examples/people_large.yaml](examples/people_large.yaml), which
trades some recall for far fewer pairs. Splink's memory is capped by DuckDB's
limit (it spills to disk beyond it). Raw results: [bench/results.jsonl](bench/results.jsonl).

Both tools estimate the same model, so the parameters and the accuracy come out
the same; the difference is how the pairs are processed. Reproduce with
`python bench/run.py WORK_DIR ROWS [--large]` (needs `pip install splink`).

## Quick start

```sh
cargo build --release

# Synthetic people with planted duplicates
./target/release/ferrolink generate --rows 1000000 --output people.parquet

# Train, score pairs and cluster in one go
./target/release/ferrolink run \
    --settings examples/people.yaml \
    --input people.parquet \
    --output pairs.parquet \
    --clusters clusters.parquet \
    --model model.json
```

`pairs.parquet` has `unique_id_l`, `unique_id_r`, `match_weight`,
`match_probability` (plus `gamma_<column>` with `--gammas`, and
`source_dataset_l/r` when linking several inputs). `clusters.parquet` has one
row per input record: `unique_id`, `cluster_id` (the id of the cluster's first
record). Use a `.csv` extension on any output to get CSV instead.

Commands:

| Command | What it does |
| --- | --- |
| `run` | Train and predict, loading the data once. |
| `train` | Estimate the parameters and save a model (JSON, readable and editable). |
| `predict` | Score and cluster with a saved model, e.g. a model trained on a sample. |
| `generate` | Write synthetic test data with a ground-truth `cluster` column. |

Useful flags: `--threshold 0.5` (minimum match probability to write),
`--cluster-threshold 0.9` (pairs at or above this are merged into a cluster),
`--threads N`. Progress goes to stderr; a one-line JSON summary with stage
timings and counts goes to stdout.

## Settings

A YAML (or JSON) file; see [examples/people.yaml](examples/people.yaml).

```yaml
unique_id: unique_id          # id column (default "unique_id")
link_type: dedupe_only        # dedupe_only | link_only | link_and_dedupe
lowercase: false              # lowercase every value on load
max_block_size: 50000         # optional: skip blocks bigger than this

# Candidate pairs: records that agree on ANY rule. A rule is a list of key
# parts that must ALL be equal (and non-null).
blocking_rules:
  - [first_name, surname]
  - [dob]
  - [{column: postcode, prefix: 4}, surname]      # first 4 characters
  - [{column: dob, substr: [0, 4]}, email]        # [start, length]

# How each column is compared. Levels are tried top to bottom and the first
# that holds wins; otherwise the pair falls into an implicit "else" level, and
# a null on either side is neutral.
comparisons:
  - column: first_name
    term_frequency: true      # exact matches on rare values count for more
    levels:
      - exact
      - jaro_winkler: 0.92    # similarity >= 0.92
      - jaro_winkler: 0.8
  - column: dob
    levels:
      - exact
      - levenshtein: 1        # edit distance <= 1
      - days_within: 365      # ISO dates at most a year apart

training:                     # all optional
  u_max_pairs: 5000000        # random pairs used to estimate u
  em_max_pairs: 50000000      # cap on pairs per EM session
  em_blocking_rules: [...]    # one EM session per rule (default: blocking_rules)
  probability_two_random_records_match: 0.0001   # fix the prior, or
  deterministic_rules: [[first_name, surname, dob], [email]]   # ...estimate it
  recall: 0.8                                                  # like Splink does
```

Level types: `exact`, `levenshtein: n`, `damerau_levenshtein: n`, `jaro: t`,
`jaro_winkler: t`, `abs_diff: x` (numbers), `days_within: n` (ISO dates).

Values are trimmed, and empty strings are treated as null. With `link_only`,
pass `--input` once per dataset; records are only compared across datasets.

### Training

Training follows Splink's recipe:

1. **u** (how often a level occurs between non-matches) from random pairs.
2. **m** (how often it occurs between matches) by expectation-maximisation, one
   session per blocking rule. Comparisons on the columns a session blocks on
   are left out of that session, so each comparison needs at least one rule
   that does not block on its column.
3. **The prior** from `deterministic_rules` + `recall`, or a fixed value. If
   neither is given it is derived from the EM sessions: each session reports
   the share of its pairs that are matches, which is scaled up by the share of
   matches that rule can reach. On the benchmark data this lands within 0.2% of
   the truth with no tuning; give it explicitly if you know better.

The model assumes comparisons are independent given match status. Columns
derived from each other (an email built from the name, say) break that and
inflate scores, exactly as they do in Splink.

## Running on AWS

The binary reads `s3://` URIs directly for settings, models, inputs (a file or
a prefix of `.parquet`/`.csv` objects) and outputs, using the standard AWS
credential chain (environment, ECS task role, EC2 instance profile).

```sh
docker build -t ferrolink .          # add --platform linux/arm64 for Graviton
docker run --rm -e AWS_REGION -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY ferrolink run \
    --settings s3://my-bucket/config/settings.yaml \
    --input s3://my-bucket/input/ \
    --output s3://my-bucket/output/pairs.parquet \
    --clusters s3://my-bucket/output/clusters.parquet
```

The cheapest way to run it is as a one-off container that exists only for the
job: push the image to ECR and submit it to **AWS Batch on Fargate Spot** (no
servers to manage, up to 16 vCPU / 120 GB), or on EC2 Spot for bigger machines.
[deploy/batch-job-definition.json](deploy/batch-job-definition.json) is a job
definition to start from; trigger it from EventBridge (schedule or S3 upload)
if it should run automatically.

Sizing, from the measurements above:

- **Memory**: about 0.2 GB per million records for five compared columns (10M
  records peaked at 1.7 GB). It does not grow with the number of pairs.
- **CPU**: roughly 25-45 million candidate pairs per second on 4 vCPUs, and
  it scales with cores. The number of pairs is decided by your blocking rules;
  the log prints it per rule before scoring starts.
- **Disk**: S3 inputs and outputs are staged on local disk, so allow for their
  combined size (`ephemeralStorage` in the job definition).

Cost is then simple to estimate: the 10M-record job above uses under a minute
of 4 vCPUs, i.e. a few hundredths of a vCPU-hour, so the compute bill per run
is tiny and container start-up and S3 transfer dominate. Check current Fargate
Spot or EC2 Spot pricing for your region.

The Docker image and the job definition have not been run on AWS from this
repository; S3 access was tested against a local S3 emulator.

## Why it is fast

- **Dictionary encoding.** Each column's values are interned once; a record is
  a handful of integers. Exact matches, blocking keys and term frequencies are
  integer operations.
- **No materialised pairs.** Blocks are indexed by key and pairs are streamed
  straight from the index to the comparison code. Training only keeps a
  histogram of comparison patterns, so EM iterates over a few thousand numbers
  instead of millions of rows.
- **Cache-local blocks.** A block's records are copied side by side before its
  pairs are compared, so the inner loop does not chase pointers across the
  whole dataset.
- **Signatures.** Each distinct value gets a 40-byte summary (character counts,
  prefix, length) that proves most non-matching pairs are below every fuzzy
  threshold without reading the strings. Tests check it never changes a result.
- **Bit-parallel string metrics.** Jaro-Winkler and Levenshtein run on machine
  words with almost no data-dependent branches.
- **Balanced parallelism.** Block sizes are heavily skewed; work is cut into
  equal-sized batches that idle threads steal.

## What it does not do (yet)

Compared with Splink: no arbitrary SQL in blocking rules or comparison levels
(only the level types above), no array or geographic comparisons, term-frequency
adjustment only on the exact level, no charts or labelling tools, and no
incremental linking of new records against an existing clustered set. Models
are not interchangeable with Splink's JSON format.

## Tests

```sh
cargo test --release
```

covers the string metrics against a reference implementation (200k random
cases), blocking against a brute-force enumeration in every link mode, the
signature filter against unfiltered comparison, EM on data with known
parameters, and two end-to-end runs that check precision and recall on
generated data.

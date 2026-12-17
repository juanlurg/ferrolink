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
| 100,000 | 1.2M | **ferrolink** | **0.24 s** | 0.04 GB | 99.58% | 96.29% |
| 100,000 | 1.2M | Splink | 13.7 s | 0.44 GB | 99.61% | 96.25% |
| 1,000,000 | 111.8M | **ferrolink** | **2.0 s** | 0.20 GB | 98.94% | 95.08% |
| 1,000,000 | 111.8M | Splink | 121.8 s | 9.25 GB | 98.99% | 94.66% |
| 10,000,000 | 216.3M | **ferrolink** | **8.2 s** | 1.60 GB | 98.73% | 88.99% |
| 10,000,000 | 216.3M | Splink | 302.1 s | 11.51 GB | 98.71% | 88.12% |

That is 37-60x faster end to end, on 7-46x less memory. The 100k and 1M rows use
[examples/people.yaml](examples/people.yaml); the 10M rows use the tighter
blocking of [examples/people_large.yaml](examples/people_large.yaml), which
trades some recall for far fewer pairs. Splink's memory is capped by DuckDB's
limit (it spills to disk beyond it). ferrolink's times are the best of three
runs of `bench/run.py`; Splink's are single runs. Raw results:
[bench/results.jsonl](bench/results.jsonl). Reproduce with
`python bench/run.py WORK_DIR ROWS [--large]` (needs `pip install splink`).

**Read the accuracy columns as "the same", not as a win.** Both tools estimate
the same model, and given the same parameters they produce the same scores:
ferrolink reproduces Splink's pairs and match weights exactly from Splink's
own saved models (see [Working with Splink models](#working-with-splink-models)).
Splink's lower recall at 1M and 10M in this table comes from one parameter of
this benchmark setup: with 5 million random pairs, Splink never saw two
different people share an email, left that level untrained and scored it with
a built-in default. Scored with a trained value there, Splink's parameters
give 95.0% and 89.0% recall, the same as ferrolink. Where ferrolink can
genuinely do better is by spending its speed on looser blocking; see
[Getting more recall](#getting-more-recall).

The data is synthetic and satisfies the model's independence assumption, which
flatters both tools. On Splink's `historical_50k` sample (real, messier data)
with equal settings they agree again: 98.8% precision and 57.4% recall for
both.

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
`match_probability` (plus one `gamma_<name>` per comparison with `--gammas`,
and `source_dataset_l/r` when linking several inputs, holding each record's
`--input` argument exactly as given). `<name>` is the
comparison's `output_column_name` if it has one, otherwise its column; when
two comparisons would get the same name, the later ones get `_2`, `_3`, ...
appended. Gamma values follow Splink's numbering: -1 for null, 0 for "else",
higher for a closer match.

`clusters.parquet` has one row per input record: `unique_id`, `cluster_id`
(the id of the cluster's first record). When several inputs are linked
(`link_only` or `link_and_dedupe`) it also has `source_dataset`, and if the
inputs reuse each other's ids, `cluster_id` is written as
`<source_dataset>-__-<unique_id>` of the cluster's first record, because the
id alone would not say which record is meant. With `dedupe_only`, several
inputs are read as one table and no source column is written, so ids must be
unique across them.

Use a `.csv` extension on any output to get CSV instead. In Parquet output,
integer id columns are written with the `DELTA_BINARY_PACKED` encoding
(pyarrow and DuckDB read it; very old Parquet readers may not).

Commands:

| Command | What it does |
| --- | --- |
| `run` | Train and predict, loading the data once. |
| `train` | Estimate the parameters and save a model (JSON, readable and editable). |
| `predict` | Score and cluster with a saved model, e.g. a model trained on a sample. |
| `generate` | Write synthetic test data with a ground-truth `cluster` column. |
| `import-splink` | Convert a Splink settings or saved-model JSON into a ferrolink model or settings. |
| `export-splink` | Convert a ferrolink model into Splink settings JSON (DuckDB dialect). |

Useful flags: `--threshold 0.5` (minimum match probability to write),
`--cluster-threshold 0.9` (pairs at or above this are merged into a cluster),
`--cluster-size-penalty BITS` (see [Clustering](#clustering)), `--threads N`.
Progress goes to stderr; a one-line JSON summary with stage timings and counts
goes to stdout (CPU figures are measured on Unix only and read 0 elsewhere).

`--threads N` sets the worker threads for loading, indexing, training and
comparing pairs. While pairs are compared, one more thread collects the
results, and for a Parquet `--output` it hands the encoding of the columns to
up to min(N, 4, number of output columns) further threads, waiting while they
work. So up to N + min(N, 4) threads compute at the same time (with
`--threads 1` and Parquet output: two).

### Clustering

By default a cluster is a connected component: every pair at or above
`--cluster-threshold` merges the groups its two records are in. One borderline
pair can then chain two large groups together. `--cluster-size-penalty BITS`
makes that harder: pairs are applied strongest first, and a pair joins groups
A and B only if its match weight is at least the `--cluster-threshold` weight
plus `BITS * log2(|A| * |B|)`. 0 (the default) is plain connected components;
1 together with `--cluster-threshold 0.5` is a good starting point. On the
benchmark data that setting gives a pairwise cluster F1 of 0.987 at 100k
records, 0.978 at 1M and 0.951 at 10M, against 0.984, 0.972 and 0.946 for
plain components at the same threshold (and 0.984, 0.974 and 0.944 at the
default threshold of 0.9). The pairs at or above the cluster threshold are
kept in memory (16 bytes each) and sorted once: at 10M records (5.6M such
pairs) that added under a second and about 0.2 GB. The summary then also
reports `cluster_links` and `cluster_links_refused`.

Treat the penalty as something to tune on your own data. On the synthetic
benchmark the gain over the best plain threshold is small (0.001-0.003 F1). On
`historical_50k` it is large with a penalty of 1 (0.899 to 0.925) but a penalty
of 2 or 3 does worse than plain components. The rule only looks at scored
pairs, so it works the same on pairs scored with an imported Splink model.

## Settings

A YAML (or JSON) file; see [examples/people.yaml](examples/people.yaml).

```yaml
unique_id: unique_id          # id column (default "unique_id")
link_type: dedupe_only        # dedupe_only | link_only | link_and_dedupe
lowercase: false              # lowercase every value on load
raw_values: false             # compare values exactly as stored (see below)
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
    tf_adjustment_weight: 1   # optional: scales that adjustment (default 1)
    tf_minimum_u_value: 0.001 # optional: floor for a value's frequency
    output_column_name: fname # optional: name of its gamma column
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
  em_blocking_rules: [[first_name, surname], [dob]]   # one EM session per rule
                              # (default: blocking_rules)
  em_max_iterations: 25       # EM iterations per session at most
  em_convergence: 0.0001      # stop a session when no m moves by more than this
  seed: 1                     # seed for the sampled pairs
  probability_two_random_records_match: 0.0001   # fix the prior, or
  deterministic_rules: [[first_name, surname, dob], [email]]   # ...estimate it
  recall: 0.8                                                  # like Splink does
```

(If both forms of the prior are given, as above, the fixed value wins.)

Level types: `exact`, `levenshtein: n`, `damerau_levenshtein: n`, `jaro: t`,
`jaro_winkler: t`, `abs_diff: x` (numbers), `days_within: n` (ISO dates).
Two records holding the same value land on the comparison's first level.

For `days_within`, a comparison can set `strict_dates: true` to read dates
exactly as DuckDB's `try_strptime(value, '%Y-%m-%d')` does (a real calendar
date; surrounding whitespace and unpadded month or day allowed), and with it
`invalid_dates_as_null: true` so that a value that is not a date counts as
missing for that comparison. `strict_dates` cannot be combined with
`abs_diff`.

Values are trimmed, and empty strings are treated as null. With
`raw_values: true` they are compared exactly as stored instead, as Splink and
DuckDB do: no trimming, and an empty string in a Parquet file is a value (an
empty CSV field is still null, since CSV cannot tell the two apart). This is
the mode imported Splink models use; see
[Working with Splink models](#working-with-splink-models) for what it checks.
`source_dataset_column` (default `source_dataset`) belongs to that mode too:
it names the column Splink would read each record's source from, and
`import-splink` sets it for models that link several sources.

With `link_only`, pass `--input` once per dataset; records are only compared
across datasets, and a single `--input` is an error. A directory counts as
one dataset.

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
   the truth with no tuning; give it explicitly if you know better. The
   automatic estimate needs at least one EM rule made only of whole columns
   that are also compared with `exact` as their first level; otherwise
   training stops and asks for one of the explicit forms.

The model assumes comparisons are independent given match status. Columns
derived from each other (an email built from the name, say) break that and
inflate scores, exactly as they do in Splink.

**A faster training setting.** After the comparisons themselves, the EM
sessions are the largest cost of a run, and they rarely need 50 million pairs
each. `em_max_pairs: 2000000` cut the benchmark runs from 2.0 s to 1.4 s at 1M
records and from 8.1 s to 6.5 s at 10M, with precision and recall within 0.0001
of the default. That was measured on synthetic data only, so the default stays
at 50 million; lower it once you have checked the trained parameters do not
move on your data. Lowering `u_max_pairs` saves little and makes rare levels
noisier.

### Getting more recall

A pair that no blocking rule generates can never be found, and on the
benchmark data that is where most missed matches go (half of them at 1M
records, three quarters at 10M). Because scoring is cheap, the usual answer is
more rules rather than a cleverer model:

| Settings | Records | Pairs compared | Time | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| [people.yaml](examples/people.yaml) | 1M | 111.8M | 2.0 s | 98.94% | 95.08% |
| [people_recall.yaml](examples/people_recall.yaml) | 1M | 121.1M | 2.5 s | 98.87% | 95.97% |
| [people_large.yaml](examples/people_large.yaml) | 10M | 216.3M | 7.9 s | 98.73% | 88.99% |
| [people_large_recall.yaml](examples/people_large_recall.yaml) | 10M | 287.7M | 10.9 s | 98.47% | 91.44% |

(Threshold 0.5; at equal precision the gain is about 0.8 points of recall at
1M and 2.2 at 10M.) The added rules are tight three-part keys that catch pairs
whose date of birth, email and a name are all missing or mistyped at once.
Returns fall off quickly: at 1M records, going on from 121 million to 1.6
billion pairs adds only another 0.3 points. Two things to keep in mind:

- Keep training on a few broad rules (`em_blocking_rules`) and add the extra
  rules for prediction only, as the two `_recall` examples do.
- These rules were picked by looking at which true pairs were being missed, so
  expect a somewhat smaller gain on fresh data. Without labels, the log line
  per rule (pairs and largest block) tells you what a rule costs, not what it
  finds.

## Working with Splink models

A model trained in Splink can be scored by ferrolink, and the other way round:

```sh
# Score with a model saved by Splink's linker.misc.save_model_to_json()
ferrolink predict --model splink_model.json --input people.parquet --output pairs.parquet

# Or convert first: to a ferrolink model, or to settings to train with ferrolink
ferrolink import-splink --model splink_model.json --output model.json
ferrolink import-splink --model splink_settings.json --output settings.json --settings-only

# A ferrolink model as Splink settings (DuckDB dialect)
ferrolink export-splink --model model.json --output splink_settings.json
```

The aim of an import is the same scores as Splink, not similar ones: on the
benchmark data at 100k, 1M and 10M records ferrolink keeps the same pairs as
Splink 5.0.0 with match weights within 1.5e-14, and produces the same
clusters, in 0.1 s, 1.2 s and 7 s where Splink's predict and cluster steps
took 1 s, 52 s and 142 s. Whatever cannot be reproduced exactly is refused
with a message that says what and why, rather than approximated. Only Splink
5 JSON in the DuckDB dialect has been tested.

- **What converts.** Comparison levels that are an exact match, a
  Levenshtein, Damerau-Levenshtein, Jaro or Jaro-Winkler threshold, an
  absolute difference, or a date difference on text dates (as written by
  `ExactMatch`, `LevenshteinAtThresholds`, `JaroWinklerAtThresholds`,
  `NameComparison`, `DateOfBirthComparison(input_is_string=True)` and the
  matching level classes); term-frequency adjustments on an exact first
  level, with `tf_adjustment_weight` and `tf_minimum_u_value`; blocking rules
  that are equalities of columns or of `SUBSTRING(column, start, length)`
  with a start of 1 or more, joined by `AND`; all three link types. Other
  SQL (custom conditions, `And`/`Or` levels, Jaccard, array, geographic or
  email comparisons, term frequencies on fuzzy levels) is rejected with a
  list of the offending levels and rules.
- **Levels without m/u.** Splink leaves a level's probabilities out of the
  JSON when training never observed it (for example an exact match on a
  nearly unique column, which random pairs seldom show). `predict` refuses
  such a model; convert it with `import-splink --missing defaults`, which
  fills in Splink's built-in defaults by level position. That is what Splink
  itself scores with, both in the session that trained the model and from
  the saved JSON, so it reproduces Splink's output. Such a level is
  effectively untrained in both tools; training it properly (more random
  pairs in Splink, or training in ferrolink) usually gives better recall.
  `--missing unobserved` fills with 1e-6 instead and does not reproduce
  Splink's scores.
- **Sources.** With `link_only` or `link_and_dedupe`, ferrolink takes each
  source from its own `--input` file, where Splink can also read it from a
  column. An input that has that column (`source_dataset`, or the name in
  `source_dataset_column`) is refused; split it into one file per source.
- **Output.** The same pairs come out as in Splink, with the same record as
  `_l` and as `_r`; the order of rows in the file is not Splink's. When
  several inputs are linked, the left record is the one whose source name
  sorts first, and ferrolink's source name is the `--input` path where
  Splink's is its table name: give the inputs paths that sort in the order
  Splink got its tables, or the same pairs come out with `_l` and `_r`
  swapped. Column names are ferrolink's (`unique_id_l`, `unique_id_r`,
  `gamma_<name>`) whatever the id column or prefixes in the Splink settings,
  and there are no `bf_`/`tf_` intermediate columns.
- **Clusters** are the same groups. With `dedupe_only` a cluster's
  `cluster_id` is the id of its first record in the input, which equals
  Splink's label (the smallest id) when ids ascend with row order. When
  several inputs are linked Splink labels clusters with its own source
  names, so the labels differ even though the groups do not.
- **Values as stored.** Imported models set `raw_values: true`. With it,
  ferrolink also checks the data, because some differences cannot be seen in
  the model file:
  - `abs_diff` levels need a signed integer or DOUBLE column in Parquet (or
    numbers in CSV). FLOAT, DECIMAL and DATE columns are refused: Splink
    subtracts in the column's own type and pairs on a threshold would differ.
  - If a comparison's first level is a Jaro or Jaro-Winkler threshold, a date
    difference without `invalid_dates_as_null`, or an absolute difference,
    the column must not hold a value that fails that level against itself in
    SQL (an empty string, a text that is not a date, an infinity). Put an
    exact match level first to avoid the restriction.
  - An input that has its own `tf_<column>` column for a comparison with
    term frequencies is refused, since Splink would read the frequencies
    from it.
  - -0.0 in a floating-point column is read as 0.0, as SQL compares them.
  - CSV input gets a note: Splink reads CSV through DuckDB, which infers a
    type per column, so `1` and `1.0` (or `007` and `7`) are the same number
    there and different values here. For equal scores give both tools the
    same Parquet file.
- **Exporting.** `export-splink` refuses `lowercase: true`, `max_block_size`
  and `days_within` without `strict_dates`, which Splink settings cannot
  express, and warns when the model was trained without `raw_values`: Splink
  will not trim values or treat empty strings as missing, so clean the data
  the same way before using the exported settings.

Not converted yet: starting ferrolink's training from an imported model's
m and u values. `import-splink --settings-only` gives settings to train from
scratch, with two things kept from the Splink JSON: `raw_values: true`, and
its `probability_two_random_records_match` as a fixed prior under `training`
(Splink's default of 0.0001 if the settings were never trained). Delete that
key to have ferrolink estimate the prior.

[bench/splink_parity](bench/splink_parity) has the scripts used to compare
the two tools pair by pair.

Scores are computed and written as 64-bit floats, and the Winkler step of
`jaro_winkler` is evaluated the way DuckDB evaluates it, so a similarity that
sits exactly on a threshold falls on the same side in both tools.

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
definition to start from. It asks for x86-64 tasks, matching an image built
on an x86-64 machine; for Graviton build the image with
`--platform linux/arm64` and set `cpuArchitecture` to `ARM64`. Trigger it from
EventBridge (schedule or S3 upload) if it should run automatically.

Sizing, from the measurements above:

- **Memory**: about 0.2 GB per million records for five compared columns and
  three or four blocking rules (10M records peaked at 1.5-1.6 GB, and at
  1.85 GB with the seven rules of `people_large_recall.yaml`). It grows with
  the number of records and of blocking rules, not with the number of pairs.
- **CPU**: predict scores roughly 60-130 million candidate pairs per second
  on 4 vCPUs, and the comparison work scales with cores. The number of pairs
  is decided by your blocking rules; the log prints it per rule before
  scoring starts. Nothing above 4 cores has been measured.
- **Instance type**: the binary does not need a CPU-specific build. It runs
  on any x86-64 or ARM64 (Graviton) machine and picks faster code paths at
  run time where the CPU has them; a build tuned to one CPU family measured
  within noise of the portable one. The ARM64 build compiles but has not
  been run or timed from this repository.
- **Disk**: S3 inputs and outputs are staged on local disk, so allow for their
  combined size (`ephemeralStorage` in the job definition).

Cost is then simple to estimate: the 10M-record job above uses about half a
minute of CPU time in all, i.e. about a hundredth of a vCPU-hour, so the compute bill per run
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
  words with almost no data-dependent branches; edit distances of at most 2
  are settled by a handful of comparisons instead.
- **Stopping early.** Only a few percent of compared pairs end up above the
  threshold (0.5% and 2.6% in the 1M and 10M benchmarks). Predict first bounds a pair's score from integer equality checks
  alone and drops it if even the best case for the remaining columns cannot
  reach the threshold; a third or more of the pairs go without any string work. Kept pairs
  are scored in full, in the original order, so their weights are unchanged.
- **A row at a time.** A block is laid out column by column and one record is
  compared against all its partners per comparison, so the per-pair work is a
  tight loop over neighbouring integers rather than an interpreter per pair.
- **Parallel load and indexing.** Parquet row groups and columns are decoded
  and interned in parallel, reusing the file's own dictionaries; block indexes
  are built with packed parallel sorts.
- **Balanced parallelism.** Block sizes are heavily skewed; work is cut into
  equal-sized batches that idle threads steal.

## What it does not do (yet)

Compared with Splink: no arbitrary SQL in blocking rules or comparison levels
(only the level types above), no array or geographic comparisons, term-frequency
adjustment only on the exact level, no charts or labelling tools, and no
incremental linking of new records against an existing clustered set. Splink
models that stay within those limits can be imported and exported (see
[Working with Splink models](#working-with-splink-models)); others are
rejected rather than approximated.

## Tests

```sh
cargo test --release
```

covers the string metrics against a reference implementation (200k random
cases), blocking against a brute-force enumeration in every link mode, the
signature filter against unfiltered comparison, EM on data with known
parameters, the Splink import and export, the checks that keep imported
models exact, size-aware clustering, and end-to-end runs that check precision
and recall on generated data, the output columns and the command-line
messages.

One binary runs on any x86-64 or ARM64 CPU: the hot loops have a second copy
for x86-64 CPUs with a population-count instruction, chosen at run time.
Setting `FERROLINK_NO_POPCNT=1` forces the portable copy (same results,
slower), which the tests use to check that both give identical output.

# Changelog

## Unreleased

Compared with the first release (commit 7a9c2ab).

### Faster, same results

End to end on the benchmark machine (4 vCPU), same binary for every CPU:

| Records | First release | Now |
| ---: | ---: | ---: |
| 100,000 | 0.41 s | 0.24 s |
| 1,000,000 | 5.6 s | 2.0 s |
| 10,000,000 | 19.5 s | 8.0 s |

(Direct `run` commands, best of several, both builds measured alternately.)

- Predict drops a pair as soon as its best possible score cannot reach the
  threshold, and compares one record against all its partners at a time.
- Edit distances of at most 2 are settled without the general algorithm; all
  fuzzy levels of a comparison are ruled out with one signature check.
- Training does not evaluate comparisons an EM session leaves out, and samples
  random pairs a comparison at a time.
- Parquet is loaded in parallel per row group and column, reusing the file's
  dictionaries; block indexes use packed parallel sorts; Parquet output is
  encoded in parallel.
- The x86-64 build detects the population-count instruction at run time. No
  CPU-specific build is needed; `FERROLINK_NO_POPCNT=1` forces the portable
  path.

The pairs, match weights and clusters are the same as the first release's
except for the numeric changes listed below. This was checked on the example
settings at 100k, 1M and 10M records and on a few hundred differential runs
over other settings, data and options.

### Added

- `import-splink`, `export-splink`, and `predict --model` accepting a model
  saved by Splink 5 (DuckDB dialect). See "Working with Splink models" in the
  README for what converts and what is refused.
- Settings: `raw_values`, `source_dataset_column`, per-comparison `tf_adjustment_weight`,
  `output_column_name`, `strict_dates`, `invalid_dates_as_null`.
- `--cluster-size-penalty BITS`: size-aware cluster linking (default 0, plain
  connected components).
- `examples/people_recall.yaml` and `examples/people_large_recall.yaml`: the
  example settings with extra blocking rules.
- JSON summary: a `<stage>_cpu_seconds` figure next to each
  `<stage>_seconds`, a `detail` object with wall and CPU seconds per
  sub-stage, and `cluster_links` / `cluster_links_refused` when
  `--cluster-size-penalty` is used.
- `FERROLINK_NO_LAZY=1` turns off early termination in predict (same output,
  slower; a debugging aid, like `FERROLINK_NO_POPCNT`).
- `bench/splink_parity/`: scripts that compare ferrolink with Splink pair by
  pair.

### Changed

- **Scores are 64-bit.** Match weights were accumulated in 32-bit floats and
  now differ from the first release by up to 3e-6.
- **Jaro-Winkler on a threshold.** The Winkler step is computed with a fused
  multiply-add, as DuckDB does, so a similarity that is exactly on a threshold
  (0.92 = 23/25, say) now counts as reaching it. On the 10M benchmark this
  moved two pairs to another level and added one pair to the output; precision
  and recall are unchanged.
- **Trained parameters** can differ from the first release in the last one or
  two bits (summation order).
- **Gamma columns** are named after the comparison's `output_column_name` if
  set, and repeated names get `_2`, `_3`, ... Two comparisons on one column
  used to produce two columns with the same name.
- **Clusters when linking several inputs** have a `source_dataset` column, and
  `cluster_id` is written as `<source>-__-<id>` when the inputs reuse ids.
- **`link_only` with a single `--input`** is an error (it used to return no
  pairs).
- **The example AWS Batch job definition** asks for x86-64 tasks (it asked for
  ARM64, which has not been run).
- **Parquet output** writes integer id columns with `DELTA_BINARY_PACKED`
  encoding. pyarrow and DuckDB read it; the clusters file is about a quarter of
  its former size.
- **`--threads N`** is the number of worker threads; while a Parquet pairs file
  is written, up to min(N, 4) encoder threads run as well.

### Not done

- The ARM64 build compiles but has not been run.
- Nothing has been measured on more than 4 cores.
- Training cannot start from an imported Splink model's m and u values.

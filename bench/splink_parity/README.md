# Checking ferrolink against Splink

Scripts that compare ferrolink with Splink 5 / DuckDB. They need Python with
`splink` (5.x), `duckdb` and `pyarrow`, and a built ferrolink binary. Run them
from anywhere; every path is an argument.

    cargo build --release
    BIN=target/release/ferrolink
    $BIN generate --rows 100000 --output people.parquet

## String metrics

`ferrolink metrics` (a hidden subcommand, a test aid) reads tab-separated
pairs on stdin and prints Levenshtein, Damerau-Levenshtein, Jaro,
Jaro-Winkler and the strict date reading of the first value, one line per
pair. The two fuzzers feed it pairs and compare the first four columns with
DuckDB's functions, which is what Splink calls:

    python3 bench/splink_parity/metric_fuzz.py $BIN people.parquet
    python3 bench/splink_parity/nonascii_fuzz.py $BIN

`metric_fuzz.py` takes near-matching values from the data plus random edits
and edge cases; `nonascii_fuzz.py` uses random strings over a mixed ASCII,
Latin-1, CJK, emoji and combining-character alphabet. `nonascii_fuzz.py`
should report no mismatches. `metric_fuzz.py` reports exactly one, the pair
of two empty strings: DuckDB's Jaro and Jaro-Winkler similarity of `''` and
`''` is 0 where ferrolink's functions return 1. ferrolink never calls a
metric on two identical values, and with `raw_values` it refuses a model
whose first level is a Jaro or Jaro-Winkler threshold when the column holds
an empty string, which is the one place the difference could show.

## Scores of a Splink model

Score the same data with the same Splink model on both sides and compare
pair by pair. `model.json` is a trained model from Splink's
`linker.misc.save_model_to_json()`:

    python3 bench/splink_parity/splink_predict.py people.parquet model.json splink_pairs.parquet none
    $BIN predict --model model.json --input people.parquet --output pairs.parquet --threshold 0 --gammas
    python3 bench/splink_parity/compare_pairs.py pairs.parquet splink_pairs.parquet

`splink_predict.py` keeps every pair with its gamma columns (pass a
probability in place of `none` to apply a threshold; Splink needs several GB
of memory from about a million records). `compare_pairs.py` prints how many
pairs are on one side only, the largest difference in match weight, and the
pairs whose gamma columns differ; give it two clusters files as third and
fourth argument to compare the clusterings as well. If the model has levels
without m/u probabilities, convert it first with
`ferrolink import-splink --missing defaults` and predict with the result.

"""The Splink (DuckDB backend) pipeline equivalent to examples/people.yaml
(or, with --large, examples/people_large.yaml).

Usage: python bench/splink_pipeline.py DATA.parquet OUT_DIR [--threads N] [--large]

Prints one JSON object with stage timings, like `ferrolink run` does, and
writes pairs.parquet / clusters.parquet / model.json into OUT_DIR.
"""

import argparse
import json
import logging
import os
import time

import duckdb
import splink.comparison_library as cl
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("out_dir")
parser.add_argument("--threads", type=int, default=os.cpu_count())
parser.add_argument("--u-max-pairs", type=float, default=5e6)
parser.add_argument("--em-max-pairs", type=float, default=5e7, help="same cap as ferrolink's em_max_pairs")
parser.add_argument("--large", action="store_true", help="use the blocking rules of people_large.yaml")
args = parser.parse_args()
logging.getLogger("splink").setLevel(logging.WARNING)

timings = {"threads": args.threads}
clock = time.perf_counter()


def lap(stage):
    global clock
    now = time.perf_counter()
    timings[f"{stage}_seconds"] = round(now - clock, 3)
    clock = now


start = time.perf_counter()
con = duckdb.connect()
con.execute(f"SET threads = {args.threads}")
con.execute(f"CREATE TABLE people AS SELECT * EXCLUDE (cluster) FROM read_parquet('{args.data}')")
db_api = DuckDBAPI(con)
people = db_api.register("people")
timings["records"] = con.execute("SELECT count(*) FROM people").fetchall()[0][0]
lap("load")

if args.large:
    rules = [
        block_on("first_name", "surname", "substr(dob, 1, 4)"),
        block_on("dob", "city"),
        block_on("dob", "surname"),
        block_on("email"),
    ]
else:
    rules = [block_on("first_name", "surname"), block_on("dob"), block_on("email")]

settings = SettingsCreator(
    link_type="dedupe_only",
    unique_id_column_name="unique_id",
    blocking_rules_to_generate_predictions=rules,
    comparisons=[
        cl.JaroWinklerAtThresholds("first_name", [0.92, 0.8]).configure(term_frequency_adjustments=True),
        cl.JaroWinklerAtThresholds("surname", [0.92, 0.8]).configure(term_frequency_adjustments=True),
        cl.LevenshteinAtThresholds("dob", [1, 2]),
        cl.ExactMatch("city").configure(term_frequency_adjustments=True),
        cl.LevenshteinAtThresholds("email", [2]),
    ],
    retain_intermediate_calculation_columns=False,
    retain_matching_columns=False,
)
linker = Linker(people, settings)

# Splink has no automatic prior, so give it the usual deterministic-rule estimate.
linker.training.estimate_probability_two_random_records_match(
    [block_on("first_name", "surname", "dob"), block_on("email")], recall=0.8
)
linker.training.estimate_u_using_random_sampling(max_pairs=args.u_max_pairs, seed=1)
for rule in rules:
    linker.training.estimate_parameters_using_expectation_maximisation(rule, max_pairs=args.em_max_pairs)
lap("train")

predictions = linker.inference.predict(threshold_match_probability=0.5)
timings["pairs_kept"] = con.execute(f"SELECT count(*) FROM {predictions.physical_name}").fetchall()[0][0]
lap("predict")

clusters = linker.clustering.cluster_pairwise_predictions_at_threshold(predictions, threshold_match_probability=0.9)
timings["clusters"] = con.execute(f"SELECT count(DISTINCT cluster_id) FROM {clusters.physical_name}").fetchall()[0][0]
lap("cluster")

os.makedirs(args.out_dir, exist_ok=True)
con.execute(f"COPY (SELECT unique_id_l, unique_id_r, match_weight, match_probability FROM {predictions.physical_name}) TO '{args.out_dir}/pairs.parquet'")
con.execute(f"COPY (SELECT unique_id, cluster_id FROM {clusters.physical_name}) TO '{args.out_dir}/clusters.parquet'")
linker.misc.save_model_to_json(f"{args.out_dir}/model.json", overwrite=True)
lap("write")

timings["total_seconds"] = round(time.perf_counter() - start, 3)
print(json.dumps(timings))

"""Score predicted pairs and clusters against the generator's ground truth.

Usage: python bench/evaluate.py DATA.parquet PAIRS.parquet CLUSTERS.parquet
Prints one JSON object.
"""

import json
import sys

import duckdb

data, pairs, clusters = sys.argv[1:4]
con = duckdb.connect()
con.execute(f"CREATE TABLE truth AS SELECT unique_id, cluster FROM read_parquet('{data}')")
true_pairs = con.execute(
    "SELECT sum(c * (c - 1) / 2) FROM (SELECT count(*) c FROM truth GROUP BY cluster)"
).fetchall()[0][0]
predicted, correct = con.execute(
    f"""SELECT count(*), sum((a.cluster = b.cluster)::int)
        FROM read_parquet('{pairs}') p
        JOIN truth a ON a.unique_id = p.unique_id_l
        JOIN truth b ON b.unique_id = p.unique_id_r"""
).fetchall()[0]
# Pairwise cluster metrics: pairs of records placed in the same cluster.
cluster_pairs, cluster_correct = con.execute(
    f"""WITH joined AS (SELECT cluster_id, cluster, count(*) c
                        FROM truth JOIN read_parquet('{clusters}') USING (unique_id) GROUP BY ALL)
        SELECT (SELECT sum(s * (s - 1) / 2) FROM (SELECT sum(c) s FROM joined GROUP BY cluster_id)),
               sum(c * (c - 1) / 2)
        FROM joined"""
).fetchall()[0]
print(json.dumps({
    "true_pairs": int(true_pairs),
    "predicted_pairs": predicted,
    "pair_precision": round(correct / predicted, 4),
    "pair_recall": round(correct / true_pairs, 4),
    "cluster_precision": round(cluster_correct / cluster_pairs, 4),
    "cluster_recall": round(cluster_correct / true_pairs, 4),
}))

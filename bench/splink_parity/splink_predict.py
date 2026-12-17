"""Run Splink 5 predict from a settings/model JSON on a parquet file, writing all pairs with gammas.
usage: splink_predict.py DATA SETTINGS_JSON OUT_PARQUET [threshold_prob|none] [chart.json]
A `cluster` column in DATA (the ground truth of `ferrolink generate`) is left out."""
import sys, json, time, logging, duckdb
if len(sys.argv) < 4:
    sys.exit(__doc__)
from splink import DuckDBAPI, Linker
logging.getLogger("splink").setLevel(logging.ERROR)
data, settings, out = sys.argv[1:4]
thr = None if len(sys.argv) < 5 or sys.argv[4] == 'none' else float(sys.argv[4])
con = duckdb.connect(); con.execute("SET threads=4")
cols = "* EXCLUDE (cluster)" if 'cluster' in [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{data}')").fetchall()] else "*"
con.execute(f"CREATE TABLE people AS SELECT {cols} FROM read_parquet('{data}')")
db = DuckDBAPI(con)
s = json.load(open(settings))
s["retain_intermediate_calculation_columns"] = True
s["retain_matching_columns"] = True
linker = Linker(db.register("people"), s)
t = time.perf_counter()
pred = linker.inference.predict(threshold_match_probability=thr)
names = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM {pred.physical_name}").fetchall()]
keep = [n for n in names if n in ("unique_id_l", "unique_id_r", "match_weight", "match_probability") or n.startswith("gamma_")]
con.execute(f"COPY (SELECT {', '.join(keep)} FROM {pred.physical_name}) TO '{out}'")
print("splink predict rows:", con.execute(f"SELECT count(*) FROM {pred.physical_name}").fetchall()[0][0], "columns:", names, "seconds: %.2f" % (time.perf_counter() - t))
if len(sys.argv) > 5:
    chart = linker.visualisations.match_weights_chart()
    spec = chart.chart_dict
    json.dump(spec, open(sys.argv[5], "w"), default=str)
    vals = spec["data"]["values"]
    print("match_weights_chart ok:", type(chart).__name__, "rows:", len(vals), "example:", {k: vals[1][k] for k in ("comparison_name", "label_for_charts", "m_probability", "u_probability", "log2_bayes_factor") if k in vals[1]})
    mu = linker.visualisations.m_u_parameters_chart(); print("m_u_parameters_chart ok:", len(mu.chart_dict["data"]["values"]), "rows")

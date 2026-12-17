"""Pair-by-pair comparison of two pairs.parquet files (and optionally two clusters.parquet files).
usage: compare_pairs.py A_pairs B_pairs [A_clusters B_clusters]"""
import sys, duckdb
if len(sys.argv) not in (3, 5):
    sys.exit(__doc__)
a, b = sys.argv[1], sys.argv[2]
con = duckdb.connect()
con.execute("SET threads=2")
def norm(p):
    return f"(SELECT least(unique_id_l, unique_id_r) l, greatest(unique_id_l, unique_id_r) r, * EXCLUDE (unique_id_l, unique_id_r) FROM read_parquet('{p}'))"
q = lambda s: con.execute(s).fetchall()
na, nb = q(f"SELECT count(*) FROM {norm(a)}")[0][0], q(f"SELECT count(*) FROM {norm(b)}")[0][0]
da = q(f"SELECT count(*) FROM (SELECT l, r FROM {norm(a)} GROUP BY ALL HAVING count(*) > 1)")[0][0]
print(f"pairs: A={na} B={nb} duplicate pairs in A={da}")
only_a = q(f"SELECT count(*) FROM {norm(a)} x ANTI JOIN {norm(b)} y USING (l, r)")[0][0]
only_b = q(f"SELECT count(*) FROM {norm(b)} x ANTI JOIN {norm(a)} y USING (l, r)")[0][0]
print(f"only in A: {only_a}, only in B: {only_b}")
if only_a or only_b:
    print(" sample only-A:", q(f"SELECT x.l, x.r, x.match_weight FROM {norm(a)} x ANTI JOIN {norm(b)} y USING (l, r) ORDER BY abs(x.match_weight) LIMIT 5"))
    print(" sample only-B:", q(f"SELECT x.l, x.r, x.match_weight FROM {norm(b)} x ANTI JOIN {norm(a)} y USING (l, r) ORDER BY abs(x.match_weight) LIMIT 5"))
r = q(f"""SELECT count(*), max(d), quantile_cont(d, 0.99), quantile_cont(d, 0.5), avg(d),
          count(*) FILTER (d > 1e-6), count(*) FILTER (d > 1e-5), count(*) FILTER (d > 1e-4), count(*) FILTER (d > 1e-9), count(*) FILTER (d > 1e-12),
          max(dp)
          FROM (SELECT abs(x.match_weight - y.match_weight) d, abs(x.match_probability - y.match_probability) dp FROM {norm(a)} x JOIN {norm(b)} y USING (l, r))""")[0]
print("common pairs: %d | |d match_weight|: max %.3e p99 %.3e median %.3e mean %.3e | >1e-6: %d  >1e-5: %d  >1e-4: %d  >1e-9: %d  >1e-12: %d | max |d match_probability| %.3e" % r)
cols = [c[0] for c in q(f"DESCRIBE SELECT * FROM read_parquet('{a}')") if c[0].startswith('gamma_')]
colsb = [c[0] for c in q(f"DESCRIBE SELECT * FROM read_parquet('{b}')") if c[0].startswith('gamma_')]
for c in cols:
    if c in colsb:
        d = q(f"SELECT count(*) FROM {norm(a)} x JOIN {norm(b)} y USING (l, r) WHERE x.{c} <> y.{c}")[0][0]
        print(f"  {c}: {d} pairs differ")
if len(sys.argv) > 4:
    ca, cb = sys.argv[3], sys.argv[4]
    r = q(f"""WITH j AS (SELECT a.cluster_id ca, b.cluster_id cb FROM read_parquet('{ca}') a JOIN read_parquet('{cb}') b USING (unique_id))
              SELECT count(*), count(DISTINCT ca), count(DISTINCT cb), count(DISTINCT (ca, cb)), count(*) FILTER (ca <> cb) FROM j""")[0]
    print("clusters: records %d | clusters A %d B %d | distinct (A,B) cluster pairs %d (equal to both counts => identical partition) | records whose cluster_id value differs %d" % r)

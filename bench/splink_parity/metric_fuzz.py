"""Compare ferrolink's string metrics with DuckDB's on real near-match pairs + edge cases.
usage: metric_fuzz.py FERROLINK_BINARY PEOPLE_PARQUET
PEOPLE_PARQUET is data from `ferrolink generate` (columns first_name, surname, email, city, dob)."""
import duckdb, subprocess, random, sys
if len(sys.argv) != 3:
    sys.exit(__doc__)
BIN, DATA = sys.argv[1], sys.argv[2]
con=duckdb.connect(); con.execute("SET threads=2")
pairs=set()
for col in ['first_name','surname','email','city']:
    rows=con.execute(f"""SELECT DISTINCT l.{col}, r.{col} FROM read_parquet('{DATA}') l JOIN read_parquet('{DATA}') r
        ON l.dob=r.dob AND l.unique_id<r.unique_id WHERE l.{col} IS NOT NULL AND r.{col} IS NOT NULL AND l.{col}<>r.{col} LIMIT 400000""").fetchall()
    pairs|=set(rows)
rows=con.execute(f"""SELECT DISTINCT l.dob, r.dob FROM read_parquet('{DATA}') l JOIN read_parquet('{DATA}') r
        ON l.email=r.email AND l.unique_id<r.unique_id WHERE l.dob<>r.dob""").fetchall()
pairs|=set(rows)
n_real=len(pairs)
# random short strings over a small alphabet (many transpositions / repeated letters)
rnd=random.Random(7)
for _ in range(300000):
    a=''.join(rnd.choice('abcde') for _ in range(rnd.randint(0,12)))
    b=list(a)
    for _ in range(rnd.randint(0,3)):
        op=rnd.randint(0,3)
        if op==0 and b: b.pop(rnd.randrange(len(b)))
        elif op==1: b.insert(rnd.randint(0,len(b)), rnd.choice('abcde'))
        elif op==2 and len(b)>1:
            i=rnd.randrange(len(b)-1); b[i],b[i+1]=b[i+1],b[i]
        elif b: b[rnd.randrange(len(b))]=rnd.choice('abcde')
    pairs.add((a,''.join(b)))
edge=[('José','Jose'),('Müller','Muller'),('Müller','Mueller'),('Zoë','Zoe'),('naïve','naive'),('Ünal','Unal'),('Łukasz','Lukasz'),('李小龙','李小龍'),('Дмитрий','Дмитри'),
      ('ABC','abc'),('Smith','SMITH'),('a',''),('','') ,('ab','ba'),('abcd','acbd'),('ca','abc'),('abcdef','abcfed'),('éa','aé'),('ñandú','nandu'),('😀a','a😀'),('été','ete'),
      ('x'*70,'x'*69+'y'),('ab'*40,'ba'*40), ('rasicheton','riasichecton'),('stweekoman','sbteweekoman'), ('O’Brien',"O'Brien"), ('é','é')]
pairs|=set(edge)
pairs=[p for p in pairs if '\t' not in p[0] and '\t' not in p[1] and '\n' not in p[0]+p[1]]
print('pairs:', len(pairs), 'real:', n_real)
inp='\n'.join(f'{a}\t{b}' for a,b in pairs)+'\n'
out=subprocess.run([BIN,'metrics'],input=inp.encode(),capture_output=True,check=True).stdout.decode().split('\n')[:-1]
assert len(out)==len(pairs)
import pyarrow as pa
con.register('pt', pa.table({'i':list(range(len(pairs))),'a':[p[0] for p in pairs],'b':[p[1] for p in pairs]}))
duck=con.execute("SELECT i, levenshtein(a,b), damerau_levenshtein(a,b), jaro_similarity(a,b), jaro_winkler_similarity(a,b) FROM pt ORDER BY i").fetchall()
stats={'lev':0,'dl':0,'jaro_exact':0,'jw_exact':0,'jaro_1e-12':0,'jw_1e-12':0}
maxd=[0,0]; ex={k:[] for k in stats}
ths=[0.7,0.8,0.85,0.88,0.9,0.92,0.95]
flips={'jaro':0,'jw':0}; flipex=[]
nonascii={'n':0,'lev':0,'dl':0,'jaro':0,'jw':0}
for (a,b),o,d in zip(pairs,out,duck):
    lev,dl,j,jw=o.split('\t')[:4]; lev=int(lev); dl=int(dl); j=float(j); jw=float(jw)
    asc=a.isascii() and b.isascii()
    if not asc: nonascii['n']+=1
    if lev!=d[1]:
        stats['lev']+=1; ex['lev'].append((a,b,lev,d[1])); nonascii['lev']+= (not asc)
    if dl!=d[2]:
        stats['dl']+=1; ex['dl'].append((a,b,dl,d[2])); nonascii['dl']+= (not asc)
    if j!=d[3]:
        stats['jaro_exact']+=1; nonascii['jaro']+= (not asc)
        if len(ex['jaro_exact'])<5 or not asc: ex['jaro_exact'].append((a,b,j,d[3]))
    if jw!=d[4]:
        stats['jw_exact']+=1; nonascii['jw']+= (not asc)
        if len(ex['jw_exact'])<5 or not asc: ex['jw_exact'].append((a,b,jw,d[4]))
    if abs(j-d[3])>1e-12: stats['jaro_1e-12']+=1; ex['jaro_1e-12'].append((a,b,j,d[3]))
    if abs(jw-d[4])>1e-12: stats['jw_1e-12']+=1; ex['jw_1e-12'].append((a,b,jw,d[4]))
    maxd[0]=max(maxd[0],abs(j-d[3])); maxd[1]=max(maxd[1],abs(jw-d[4]))
    for t in ths:
        if (j>=t)!=(d[3]>=t): flips['jaro']+=1; flipex.append(('jaro',t,a,b,j,d[3]))
        if (jw>=t)!=(d[4]>=t): flips['jw']+=1; flipex.append(('jw',t,a,b,jw,d[4]))
print('mismatch counts:', stats)
print('max abs diff jaro, jw:', maxd)
print('threshold flips at', ths, ':', flips)
print('non-ascii pairs:', nonascii)
for k,v in ex.items():
    print(k, len(v), v[:12])
print('flip examples:', flipex[:10])

"""Extra fuzz: random strings over a mixed ASCII / Latin-1 / CJK / emoji / combining alphabet.
usage: nonascii_fuzz.py FERROLINK_BINARY"""
import duckdb, subprocess, random, sys, pyarrow as pa
if len(sys.argv) != 2:
    sys.exit(__doc__)
BIN=sys.argv[1]
rnd=random.Random(11)
alph=list('abcAB éñüÿ李龍😀́ß')
pairs=set()
for _ in range(200000):
    a=[rnd.choice(alph) for _ in range(rnd.randint(0,10))]
    b=list(a)
    for _ in range(rnd.randint(0,3)):
        op=rnd.randint(0,3)
        if op==0 and b: b.pop(rnd.randrange(len(b)))
        elif op==1: b.insert(rnd.randint(0,len(b)), rnd.choice(alph))
        elif op==2 and len(b)>1:
            i=rnd.randrange(len(b)-1); b[i],b[i+1]=b[i+1],b[i]
        elif b: b[rnd.randrange(len(b))]=rnd.choice(alph)
    pairs.add((''.join(a),''.join(b)))
pairs=[p for p in pairs if p!=('','')]
out=subprocess.run([BIN,'metrics'],input=('\n'.join(f'{a}\t{b}' for a,b in pairs)+'\n').encode(),capture_output=True,check=True).stdout.decode().split('\n')[:-1]
con=duckdb.connect(); con.execute("SET threads=1")
con.register('pt', pa.table({'i':list(range(len(pairs))),'a':[p[0] for p in pairs],'b':[p[1] for p in pairs]}))
duck=con.execute("SELECT i, levenshtein(a,b), damerau_levenshtein(a,b), jaro_similarity(a,b), jaro_winkler_similarity(a,b) FROM pt ORDER BY i").fetchall()
bad=[0,0,0,0]; ex=[]; na=0
for (a,b),o,d in zip(pairs,out,duck):
    lev,dl,j,jw=o.split('\t')[:4]; v=(int(lev),int(dl),float(j),float(jw))
    na+= not (a.isascii() and b.isascii())
    for k in range(4):
        if v[k]!=d[k+1]:
            bad[k]+=1
            if len(ex)<8: ex.append((a,b,k,v[k],d[k+1]))
print('pairs',len(pairs),'non-ascii',na,'mismatches lev/dl/jaro/jw',bad,ex)

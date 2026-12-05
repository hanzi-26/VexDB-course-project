"""Adversarial randomized check of the BM25 saturation upper-bound proof."""
import random

rng=random.Random(20261203)
for _ in range(10000):
    terms=[(rng.random()*12+.0001,rng.randint(0,5000)) for _ in range(rng.randint(1,50))]
    dl=max(1,sum(tf for idf,tf in terms));avg=rng.random()*1000+.001
    score=sum(idf*(tf*2.2)/(tf+1.2*(.25+.75*dl/avg)) for idf,tf in terms)
    scale=sum(idf for idf,tf in terms)
    assert 0<=score<=2.2*scale+1e-10
    assert score/(score+scale)<=11/16+1e-12
for _ in range(1000):
    alpha=rng.choice((.1,.3));dense=sorted([rng.random() for _ in range(100)],reverse=True)
    lexical=[rng.random()*11/16 for _ in dense]
    true=[(1-alpha)*d+alpha*l for d,l in zip(dense,lexical)]
    threshold=(1-alpha)*dense[9]
    retained=[i for i,d in enumerate(dense) if (1-alpha)*d+alpha*11/16+1e-12>=threshold]
    exact=sorted(range(100),key=lambda i:(-true[i],i))[:10]
    assert set(exact)<=set(retained)
print('BM25 upper bound and fixed-pool Top10 pruning adversarial checks passed.')

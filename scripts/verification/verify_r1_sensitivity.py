#!/usr/bin/env python3
"""Verify the released R1 descriptive tables, not the original neural retrieval.

This checks source-level arithmetic and previously stored independent row-level
recomputations. It is not an independent model training or dataset-license audit.
"""
from pathlib import Path
from collections import defaultdict
import csv, math

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / 'results' / 'aggregated'

def get(name):
    with (AGG / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

r = get('r1_postreview_source_seed_policy_recompute.csv')
assert len(r) == 3780, f'Expected 3780 independent cross-archive rows, got {len(r)}'
for a in r:
    assert int(a['n_test_new']) == int(a['n_test'])
    assert math.isclose(float(a['ndcg10_new']), float(a['ndcg10']), abs_tol=1e-12, rel_tol=0)
    assert math.isclose(float(a['fraction_new']), float(a['rrf60_fraction']), abs_tol=1e-12, rel_tol=0)
assert len({(x['source'], x['seed']) for x in r}) == 35
assert {x['seed'] for x in r} == {'17','23','41','59','83'}
assert {x['policy'] for x in r} == {'local_only','median','size_weighted','unweighted'}
assert {x['percentile'] for x in r} == {'0.5','0.75','0.9'}
assert {x['donor_count'] for x in r} == {'2','4','6'}
assert {x['dirichlet_alpha'] for x in r} == {'0.1','1.0','10.0'}

sums = defaultdict(list)
for x in r:
    key=(x['source'],x['percentile'],x['donor_count'],x['dirichlet_alpha'],x['policy'])
    sums[key].append(x)
source = get('r1_postreview_source_means.csv')
assert len(source)==756
for x in source:
    key=(x['source'],x['percentile'],x['donor_count'],x['dirichlet_alpha'],x['policy'])
    rr=sums[key]
    assert len(rr)==5,(key,len(rr))
    for f,target in [('ndcg10','ndcg10'),('rrf60_fraction','rrf60_fraction')]:
        m=sum(float(y[f]) for y in rr)/len(rr)
        assert math.isclose(m,float(x[target]),abs_tol=2e-12,rel_tol=0),(key,f,m,x[target])

byfactor=defaultdict(list)
for x in source:
    key=(x['percentile'],x['donor_count'],x['dirichlet_alpha'],x['policy'])
    byfactor[key].append(x)
fac=get('r1_postreview_factorial_mean.csv')
assert len(fac)==108
for x in fac:
    key=(x['percentile'],x['donor_count'],x['dirichlet_alpha'],x['policy'])
    rr=byfactor[key]
    assert len(rr)==7
    for f,outcol in [('ndcg10','mean_ndcg10'),('rrf60_fraction','mean_rrf60_fraction')]:
        m=sum(float(y[f]) for y in rr)/7
        assert math.isclose(m,float(x[outcol]),abs_tol=2e-12,rel_tol=0),(key,f,m,x[outcol])

inv=get('r1_postreview_quota_invariance.csv')
assert len(inv)==35
assert all(x['scalar_threshold_policy_invariant'].lower()=='true' for x in inv)
print('PASS: 3,780 source/seed/policy rows, 756 source summaries, 108 factorial means, 35 quota checks')
print('Scope: arithmetic and archive consistency only; no original pipeline rerun or single-grid DP claim.')

#!/usr/bin/env python3
"""Recompute source-level Table 6 statistics offline using only Python's standard library.
This verifies published aggregates, not query-level retrieval or model fitting.
"""
import csv, hashlib, itertools, json, math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'reproduction/verified_outputs';out.mkdir(exist_ok=True)
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
means_path=root/'results/aggregated/coldstart_source_means.csv'
means=read(means_path)
expected=read(root/'results/aggregated/coldstart_all_comparators_source_tests.csv')
bases=['local5','bm25_margin','permuted_peer','bm25_ensemble_3','bm25_nqc']
records=[]
for dataset,n in [('CQADupStack',9),('MedQuAD',8)]:
    rows=[r for r in means if r['dataset']==dataset]
    assert len(rows)==n and len({r['source'] for r in rows})==n
    for b in bases:
        d=[float(r['fed_private'])-float(r[b]) for r in rows]
        effect=sum(d)/n
        p=sum(abs(sum(v*s for v,s in zip(d,signs))/n)>=abs(effect)-1e-12 for signs in itertools.product([-1,1],repeat=n))/(2**n)
        records.append(dict(dataset=dataset,baseline=b,source_count=n,fed_mean=sum(float(r['fed_private']) for r in rows)/n,baseline_mean=sum(float(r[b]) for r in rows)/n,effect=effect,raw_p=p))
def holm(rows,key):
    running=0
    for rank,r in enumerate(sorted(rows,key=lambda r:r['raw_p'])):
        running=max(running,min(1,(len(rows)-rank)*r['raw_p']));r[key]=running
for dataset in ['CQADupStack','MedQuAD']:holm([r for r in records if r['dataset']==dataset],'holm_5_per_dataset')
holm(records,'holm_10_pooled_sensitivity')
for r in records:
    old=next(x for x in expected if x['dataset']==r['dataset'] and x['baseline']==r['baseline'])
    for new,key in [('fed_mean','fed_mean'),('baseline_mean','baseline_mean'),('effect','delta_ndcg10'),('raw_p','p_signflip_2sided'),('holm_5_per_dataset','holm_5_per_dataset'),('holm_10_pooled_sensitivity','holm_10_pooled_sensitivity')]:
        assert math.isclose(r[new],float(old[key]),abs_tol=1e-12), (r['dataset'],r['baseline'],new)
cqa=next(r for r in records if r['dataset']=='CQADupStack' and r['baseline']=='bm25_ensemble_3')
assert abs(cqa['fed_mean']-0.6223835853388454)<1e-12
assert cqa['holm_5_per_dataset']==0.03125 and cqa['holm_10_pooled_sensitivity']==0.09375
with (out/'table6_contrasts_recomputed.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
(out/'per_source_means.csv').write_bytes(means_path.read_bytes())
receipt={'status':'PASS','scope':'17 archived source means; 10 exact source-level contrasts and both Holm families. No per-query/model replay.','CQADupStack_private_mean':cqa['fed_mean'],'ensemble_raw_p':cqa['raw_p'],'holm_within':cqa['holm_5_per_dataset'],'holm_across':cqa['holm_10_pooled_sensitivity'],'aggregate_input_sha256':hashlib.sha256(means_path.read_bytes()).hexdigest()}
(out/'verification_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))

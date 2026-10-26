from pathlib import Path
import pandas as pd, numpy as np, hashlib, itertools, json, math, zipfile
P=Path('/mnt/data/feduq_f12_final_audit/FedUQ_F12_MATCHED_BUDGET_RESULTS')
OUT=Path('/mnt/data/feduq_f12_final_audit')
assert zipfile.ZipFile('/mnt/data/FedUQ_F12_MATCHED_BUDGET_RESULTS.zip').testzip() is None
manifest=pd.read_csv(P/'SHA256_MANIFEST.csv')
hash_errors=[]
for row in manifest.itertuples(index=False):
 f=P/row.file
 if not f.exists() or f.stat().st_size!=row.bytes or hashlib.sha256(f.read_bytes()).hexdigest()!=row.sha256: hash_errors.append(row.file)
assert not hash_errors,hash_errors
site=pd.read_csv(P/'ALL_SITE_BUDGET_SWEEP.csv')
tests=pd.read_csv(P/'ALL_SITE_CLUSTER_TESTS.csv')
protocol=json.loads((P/'LOCKED_PROTOCOL.json').read_text())
primary=pd.read_csv(P/'FROZEN_PRIMARY_FAMILY_TESTS.csv')
ref=pd.read_csv(P/'FIXED_RETRIEVER_CONTEXT_NOT_BUDGET_MATCHED.csv')
ledger=pd.read_csv(P/'DP_RELEASE_LEDGER.csv')
key=['dataset','site','seed','epsilon','budget']
controlled=site[site.budget_category=='EXACT_MATCHED_DENSE_BUDGET']
assert controlled.groupby(key)['dense_calls'].nunique().eq(1).all()
assert controlled.groupby(key)['n_test'].nunique().eq(1).all()
assert len(site)==9360
assert len(tests)==144
# Every method, same n per site, with exactly round-half-up k.
for row in controlled.itertuples(index=False):
 expected=int(np.floor(row.n_test*row.budget+0.5))
 assert row.dense_calls == expected
 assert abs(row.dense_fraction-row.dense_calls/row.n_test)<1e-10
assert (site.ndcg10>=0).all() and (site.ndcg10<=1).all()
assert set(site.dataset)=={'mentalchat16k','fiqa'}
assert (site.groupby(['dataset','site','epsilon','budget','method']).seed.nunique()==5).all()
# reference independent from eps/budget and constant over seed for each site
non=site[site.budget_category=='NOT_BUDGET_MATCHED_REFERENCE']
assert non.groupby(['dataset','site','method']).ndcg10.nunique().eq(1).all()
for row in ref.itertuples(index=False):
 z=site[(site.dataset==row.dataset)&(site.epsilon==4)&(site.budget==.5)&(site.method=={'ndcg_bm25':'always_sparse','ndcg_dense':'always_dense','ndcg_rrf60':'rrf60','ndcg_scorefusion':'score_fusion'}[row.reference])]
 # equal n per site within dataset so avg same
 assert abs(z.ndcg10.mean()-row.full_corpus_nDCG10_mean)<1e-10

results=[]
for (name,eps,budget), z in site.groupby(['dataset','epsilon','budget']):
 pivot=z.pivot(index=['site','source_group','seed'],columns='method',values='ndcg10')
 assert not pivot.isna().any().any()
 bysite=pivot.groupby(level=['site','source_group']).mean()
 assert len(bysite)==8
 for baseline in ['local_bin','local_ridge','public_ridge','bm25_margin','dp_shuffled','dp_signflip','nonprivate_peer','random_budget']:
  d=(bysite.dp_peer-bysite[baseline]).to_numpy()
  obs=float(d.mean())
  vals=[]
  for signs in itertools.product([-1,1],repeat=8):
   vals.append(abs(float(np.dot(d,signs)/8)))
  p=float(np.mean(np.array(vals)>=abs(obs)-1e-12))
  src=tests[(tests.dataset==name)&(tests.epsilon==eps)&(tests.budget==budget)&(tests.baseline==baseline)]
  assert len(src)==1
  x=src.iloc[0]
  assert abs(obs-x.difference_in_ndcg10)<1e-10,(name,eps,budget,baseline,obs,x.difference_in_ndcg10)
  assert abs(p-x.p_two_sided_exact_site_signflip)<1e-10,(name,eps,budget,baseline,p,x.p_two_sided_exact_site_signflip)
  assert int(sum(d>0))==int(x.positive_sites)
  results.append({'dataset':name,'epsilon':eps,'budget':budget,'baseline':baseline,'effect_recomputed':obs,'p_recomputed':p,'positive_sites':int(sum(d>0))})
pd.DataFrame(results).to_csv(OUT/'INDEPENDENT_RECOMPUTED_ALL_144_TESTS.csv',index=False)
# Holm exact on 5 primary comparisons
pri=primary[primary.baseline.isin(protocol['primary_comparators'])].copy()
ps=pri.p_two_sided_exact_site_signflip.to_numpy()
order=np.argsort(ps,kind='stable')
adj=np.empty(len(ps));running=0.
for j,idx in enumerate(order):
 running=max(running,(len(ps)-j)*ps[idx]);adj[idx]=min(1.,running)
assert np.max(np.abs(adj-pri.holm_p_family.to_numpy()))<1e-10
# Independently regenerate site-stratified CIs, primary.
ciouts=[]
for comparator in protocol['primary_comparators']:
 z=site[(site.dataset=='mentalchat16k')&(site.epsilon==4)&(site.budget==0.5)]
 pivot=z.pivot(index=['site','source_group','seed'],columns='method',values='ndcg10')
 grouped=pivot.groupby(level=['site','source_group']).mean().reset_index()
 grouped['difference']=grouped.dp_peer-grouped[comparator]
 # as in experiment: reuse same 10k sampling seed for each comparison
 arr=[t['difference'].to_numpy(dtype=float) for _,t in grouped.groupby('source_group')]
 assert len(arr)==2 and all(len(x)==4 for x in arr)
 rng=np.random.default_rng(13991)
 means=[]
 for x in arr:
  take=rng.integers(0,len(x),size=(10000,len(x)));means.append(x[take].mean(axis=1))
 ci=np.quantile(np.mean(means,axis=0),[.025,.975])
 pp=primary[primary.baseline==comparator].iloc[0]
 assert max(abs(ci[0]-pp.ci_low_site_stratified),abs(ci[1]-pp.ci_high_site_stratified))<1e-10
 ciouts.append({'baseline':comparator,'ci_low_recomputed':ci[0],'ci_high_recomputed':ci[1]})
pd.DataFrame(ciouts).to_csv(OUT/'INDEPENDENT_RECOMPUTED_PRIMARY_CI.csv',index=False)
# Actual primary means and source group directions
mid=site[(site.dataset=='mentalchat16k')&(site.epsilon==4)&(site.budget==.5)]
summ=mid.groupby('method',as_index=False).agg(mean_ndcg=('ndcg10','mean'),mean_mse=('mse_gain_prediction','mean'),dense_fraction=('dense_fraction','mean'),n_site_seed=('site','size'))
summ.to_csv(OUT/'INDEPENDENT_RECOMPUTED_PRIMARY_MEANS.csv',index=False)
grp=mid.groupby(['source_group','method'],as_index=False).agg(mean_ndcg=('ndcg10','mean'),mse=('mse_gain_prediction','mean'))
grp.to_csv(OUT/'INDEPENDENT_RECOMPUTED_SUBGROUP_MEANS.csv',index=False)
# Privacy upper bound consistency
lpos=ledger[ledger.epsilon>0]
assert lpos.groupby(['dataset','site']).epsilon.sum().eq(13.0).all()
assert lpos.l1_sensitivity.eq(2).all()
assert np.allclose(lpos.laplace_scale.to_numpy(),2.0/lpos.epsilon.to_numpy())
assert ledger.sequential_epsilon_upper_bound.eq(13.).all()
# generate summary JSON
summary={'archive_crc':'pass','sha256_manifest_entries':len(manifest),'sha256_errors':hash_errors,
 'site_rows':len(site),'site_level_tests_recomputed':len(results),'primary_CI_recomputed':len(ciouts),
 'matched_budget_checks':'pass','primary_gate_recomputed':bool((pri.difference_in_ndcg10>0).all() and (pri.ci_low_site_stratified>0).all() and (adj<=.05).all()),
 'DP_epsilon_composition_bound':13.,'source':{'mentalchat_test_queries':2160,'fiqa_test_queries':408},
 'warning':'Parquet record-level recalculation unavailable in container (no parquet engine); independent verification covers CSV-based statistics, manifest, budgets, exact p, Holm and primary CIs.'}
(OUT/'INDEPENDENT_AUDIT_SUMMARY.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
print(summ.to_string(index=False))
print('Primary mean 8 site*5 draw',len(mid))

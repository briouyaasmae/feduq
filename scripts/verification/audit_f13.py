from pathlib import Path
from itertools import product
import pandas as pd, numpy as np, hashlib, json, math, zipfile, collections
p=Path('/mnt/data/f13_independent_audit/FedUQ_F13_REAL_SOURCE_SHADOW_DEPLOYMENT')
out=p.parent
manifest=pd.read_csv(p/'SHA256_MANIFEST.csv')
checks=[]
for r in manifest.itertuples(index=False):
 x=p/r.file
 checks.append(dict(file=r.file,exists=x.exists(),hash_ok=hashlib.sha256(x.read_bytes()).hexdigest()==r.sha256 if x.exists() else False,bytes_ok=x.stat().st_size==r.bytes if x.exists() else False))
pd.DataFrame(checks).to_csv(out/'INDEPENDENT_SHA256_VERIFICATION.csv',index=False)
print('manifest',len(checks),'all correct',all(a['hash_ok'] and a['bytes_ok'] for a in checks))
a=pd.read_csv(p/'ALL_SITE_BUDGET_GRID.csv')
assert a.shape[0]==8*5*3*10
assert a[['site','seed','budget','method']].duplicated().sum()==0
assert a['test_queries'].ge(65).all()
assert (a['fraction_dense'] - a['dense_calls']/a['test_queries']).abs().max()<1e-14
assert a.groupby(['site','seed','budget']).dense_calls.nunique().max()==1
assert a.groupby(['site','seed','budget']).test_queries.nunique().max()==1
expected=np.floor(a.test_queries*a.budget+.5).astype(int)
assert (a.dense_calls==expected).all()
assert a[['ndcg10','hit10','mean_bm25_ndcg','mean_dense_ndcg']].apply(lambda c:c.between(0,1).all()).all()
primary=a[a.budget.eq(.5)].pivot(index=['site','seed'],columns='method',values='ndcg10')
sm=primary.groupby(level='site').mean(); sm.to_csv(out/'INDEPENDENT_F13_PRIMARY_SOURCE_MEANS.csv')
record=[]
for base in ['bm25_margin','local_ridge','public_ridge','dp_shuffled','local_bin','dp_guard','dp_robust','nonprivate_peer']:
 d=(sm.dp_peer-sm[base]).values
 exact=float(np.mean([abs((d*np.asarray(s)).mean()) >= abs(d.mean())-1e-13 for s in product([-1,1],repeat=len(d))]))
 rng=np.random.default_rng(2391); boot=rng.choice(d,size=(8000,len(d)),replace=True).mean(axis=1)
 lo,hi=np.quantile(boot,[.025,.975])
 record.append(dict(baseline=base,delta=float(d.mean()),p_exact=exact,ci_low=float(lo),ci_high=float(hi),sources_positive=int((d>0).sum()),min_source_delta=float(d.min()),max_source_delta=float(d.max())))
st=pd.DataFrame(record)
ids=st.index[st.baseline.isin(['bm25_margin','local_ridge','public_ridge','dp_shuffled','local_bin'])]
pv=st.loc[ids,'p_exact'].values
adj=np.zeros(len(ids));order=np.argsort(pv,kind='stable');run=0.
for i,j in enumerate(order):run=max(run,(len(ids)-i)*pv[j]);adj[j]=min(1,run)
st.loc[ids,'p_holm']=adj
st.to_csv(out/'INDEPENDENT_F13_FROZEN_TESTS.csv',index=False)
g=pd.read_csv(p/'FROZEN_SITE_LEVEL_TESTS.csv')
for r in st.itertuples(index=False):
 t=g[g.baseline==r.baseline].iloc[0]
 for metric,a1,b1 in [('effect',r.delta,t.site_average_delta_ndcg10),('p',r.p_exact,t.p_exact_two_sided_site),('ci lower',r.ci_low,t.ci_site_low),('ci upper',r.ci_high,t.ci_site_high)]:
  assert abs(a1-b1)<1e-12,(r.baseline,metric,a1,b1)
 print(r.baseline,'d',round(r.delta,6),'p',r.p_exact,'holm',r.p_holm,'ci',round(r.ci_low,6),round(r.ci_high,6))
rec=pd.read_csv(p/'PUBLIC_DATA_QUERY_LEVEL_COUNTERFACTUALS.csv')
query=pd.read_csv(p/'PUBLIC_QUERY_LEVEL_MATCHED_ACTIONS.csv')
# Query-level recomputation for all seed17 policies from true independently computed counterfactual ranking metrics.
rec['qid_hash']=rec['qid'].astype(str).map(lambda s:hashlib.sha256(s.encode('utf8')).hexdigest())
assert rec.qid_hash.is_unique
j=query.merge(rec[['site','qid_hash','bm25_ndcg10','dense_ndcg10','gain']],on=['site','qid_hash'],validate='many_to_one',indicator=True)
assert (j._merge=='both').all()
expected=np.where(j.action_dense,j.dense_ndcg10,j.bm25_ndcg10)
err=float(np.max(np.abs(expected-j.nDCG10)))
print('per query exact',len(j),'max_err',err,'avg_error',np.mean(np.abs(expected-j.nDCG10)))
assert err < 1e-12
rj=j.groupby(['site','method']).agg(n=('nDCG10','size'),ndcg10=('nDCG10','mean'),dense_calls=('action_dense','sum')).reset_index()
rj.to_csv(out/'INDEPENDENT_F13_SEED17_QUERY_RECOMPUTATION.csv',index=False)
first=a[a.seed.eq(17)&a.budget.eq(.5)].merge(rj,on=['site','method'],suffixes=('_archive','_recomputed'),validate='one_to_one')
assert np.allclose(first.ndcg10_archive,first.ndcg10_recomputed,rtol=0,atol=1e-12)
assert (first.dense_calls_archive==first.dense_calls_recomputed).all()
print('seed17 means: 80 rows validated')
# Test serial release ledger and consistency
l=pd.read_csv(p/'DP_RELEASE_LEDGER.csv')
assert len(l)==40 and (l.epsilon_single_vector==4).all() and (l.l1_sensitivity==2).all() and (l.noise_scale==.5).all()
assert l.groupby('site').seed.nunique().eq(5).all()
assert l.number_of_bins.eq(3).all()
assert l.public_counts_json.map(lambda x:sum(json.loads(x))).eq(20).all()
assert l.noisy_sum_json.map(lambda x:len(json.loads(x))).eq(3).all()
print('ledger',len(l),'eps',l.epsilon_single_vector.sum()/8,'and stress +4')
# HTTP telem by site and all request means. 
h=pd.read_csv(p/'LIVE_LOOPBACK_HTTP_REQUEST_TELEMETRY.csv')
srv=pd.read_csv(p/'LIVE_HTTP_SITE_METHOD_SUMMARY.csv')
assert len(h)==8*4*32
assert h[['site','method','arrival']].duplicated().sum()==0
q=h.groupby(['site','method']).agg(mean_latency_ms=('end_to_end_ms','mean'),p95_latency_ms=('end_to_end_ms',lambda x:np.quantile(x,.95)),p95_server_ms=('retrieval_server_ms',lambda x:np.quantile(x,.95)),realized_ndcg10=('ndcg10','mean'),realized_dense_fraction=('dense','mean'),requests=('arrival','size')).reset_index()
comp=q.merge(srv,on=['site','method'],suffixes=('_recalc','_logged'))
for c in ['mean_latency_ms','p95_latency_ms','p95_server_ms','realized_ndcg10','realized_dense_fraction','requests']:
 err=np.max(np.abs(comp[c+'_recalc']-comp[c+'_logged']))
 print('HTTP',c,'max_diff',err)
 assert err<1e-9
q.to_csv(out/'INDEPENDENT_F13_LIVE_HTTP_RECALCULATION.csv',index=False)
print('http pooled per method')
print(h.groupby('method').agg(n=('ndcg10','size'),ndcg=('ndcg10','mean'),dense=('dense','mean'),lat_ms=('end_to_end_ms','mean'),dense_ms=('dense_ms','mean')).to_string())
print('guard equal offline',bool((sm.dp_guard-sm.dp_peer).abs().max()<1e-12),'guard trust min',pd.read_csv(p/'SITE_DIAGNOSTICS.csv').trusted_fraction.min())
# online quality/usage source-level deltas
m=srv.pivot(index='site',columns='method',values='realized_ndcg10')
d=srv.pivot(index='site',columns='method',values='realized_dense_fraction')
for comp in ['bm25_margin','local_ridge']:
 print('online',comp,'dp-peer minus',float((m.dp_peer-m[comp]).mean()),'denser used',float((d.dp_peer-d[comp]).mean()))
# poisoned study
po=pd.read_csv(p/'POISONED_PEER_POSTPROCESSING.csv')
pt=po.pivot(index='site',columns='method',values='nDCG10')
print('poison cols',pt.columns.tolist())
print('poison head',pt.head().to_string())
# group statistics on gold corpus
for s,ss in rec.groupby('site'):
 print(s, 'queries',len(ss),'bm25_mean',ss.bm25_ndcg10.mean(),'dense_mean',ss.dense_ndcg10.mean(),'same',np.mean(np.isclose(ss.dense_ndcg10,ss.bm25_ndcg10)), 'dense_gain_pos',(ss.gain>0).mean(),'dense_gain_neg',(ss.gain<0).mean())
print('All tests passed')

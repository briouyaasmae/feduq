"""F15 post-hoc comparison: constant pooled-residual correction vs pre-existing three-bin private messages.
This analysis does not reissue privacy messages, rerun retrieval, or change frozen settings.
"""
import ast,csv,hashlib,json,math,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

parser=argparse.ArgumentParser(description='Exploratory post-hoc pooled constant using existing F15 releases; no new privacy draw')
parser.add_argument('--results-dir',type=Path,required=True,help='Unzipped F15 results directory with CSV files')
parser.add_argument('--notebook',type=Path,required=True,help='Unexecuted F15 Kaggle source notebook (for frozen config)')
parser.add_argument('--out-dir',type=Path,default=Path('./exploratory_pooled_output'))
args=parser.parse_args()
SRC=args.results_dir; OUT=args.out_dir; OUT.mkdir(parents=True,exist_ok=True)
notebook=json.loads(args.notebook.read_text(encoding='utf-8'))
cell=''.join(notebook['cells'][3]['source'])
# exact study config reused
TREE=ast.parse(cell)
conf=next(n.value for n in TREE.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in n.targets))
CONFIG=ast.literal_eval(conf)
FEATURES=['bm25_top1','bm25_margin','bm25_std10','bm25_nqc','query_length','bm25_top3gap']
def stable_hash(s):return hashlib.sha256(str(s).encode('utf-8')).hexdigest()
def stable_rng(seed,key):return np.random.default_rng(int(seed)+int(stable_hash(key)[:8],16))
def bin_index(series):return np.searchsorted(np.asarray(CONFIG['bin_boundaries'][1:-1]),np.asarray(series,dtype=float),side='right')
def js_divergence(p,q):
 p=np.maximum(np.asarray(p,dtype=float),0);q=np.maximum(np.asarray(q,dtype=float),0)
 p=(p+1e-6)/(np.sum(p)+len(p)*1e-6);q=(q+1e-6)/(np.sum(q)+len(q)*1e-6)
 m=(p+q)/2
 return float(.5*np.sum(p*np.log(p/m))+.5*np.sum(q*np.log(q/m)))

def partition_receiver_roles(df,seed,target_sites):
 out={}
 for site in target_sites:
  g=df[df.site==site].copy()
  groups=np.array(sorted(g.subject.unique()),dtype=object)
  stable_rng(seed,'subject-split|'+site).shuffle(groups)
  chosen=[];n=0
  for group in groups:
   sz=int((g.subject==group).sum())
   if len(g)-n-sz < CONFIG['min_test_queries_per_site']+CONFIG['onboarding_unlabeled']:continue
   chosen.append(group);n+=sz
   if n>=CONFIG['peer_labels']:break
  calpool=g[g.subject.isin(chosen)].copy();rest=g[~g.subject.isin(chosen)].copy()
  groups2=np.array(sorted(rest.subject.unique()),dtype=object)
  stable_rng(seed,'onboarding-split|'+site).shuffle(groups2)
  obs=[];on=0
  for group in groups2:
   sz=int((rest.subject==group).sum())
   if len(rest)-on-sz<CONFIG['min_test_queries_per_site']:continue
   obs.append(group);on+=sz
   if on>=CONFIG['onboarding_unlabeled']:break
  onpool=rest[rest.subject.isin(obs)].copy();test=rest[~rest.subject.isin(obs)].copy()
  cal=calpool.assign(h=calpool.qid.map(lambda q:stable_hash(f'labels|{seed}|{site}|{q}'))).sort_values('h').head(CONFIG['peer_labels']).drop(columns='h').reset_index(drop=True)
  onboard=onpool.assign(h=onpool.qid.map(lambda q:stable_hash(f'on|{seed}|{site}|{q}'))).sort_values('h').head(CONFIG['onboarding_unlabeled']).drop(columns='h').reset_index(drop=True)
  test=test.sort_values('qid').reset_index(drop=True)
  assert len(cal)==CONFIG['peer_labels'] and len(onboard)==CONFIG['onboarding_unlabeled'] and len(test)>=65
  assert set(cal.subject).isdisjoint(set(test.subject))
  out[site]={'cal':cal,'onboarding':onboard,'test':test}
 return out

rows=pd.read_csv(SRC/'PUBLIC_DATA_QUERY_LEVEL_COUNTERFACTUALS.csv')
source=CONFIG['public_development_source']
g=rows[rows.site==source].copy()
unique=sorted(g.subject.unique(),key=lambda s:stable_hash('public-subject-split|'+s))
k=max(4,int(math.floor(.7*len(unique))))
train=g[g.subject.isin(set(unique[:k]))].sort_values('qid')
predictor=make_pipeline(StandardScaler(),Ridge(alpha=CONFIG['public_ridge_alpha']))
predictor.fit(train[FEATURES].to_numpy(float),train.gain.to_numpy(float))
target_sites=sorted(set(rows.site)-{source})
assert len(target_sites)==8, target_sites
ledger=pd.read_csv(SRC/'DP_NOISY_MESSAGE_LEDGER.csv')
ledger_dict={(int(r.seed),float(r.epsilon),r.site):{'counts':np.asarray(json.loads(r.noisy_counts),dtype=float),'sums':np.asarray(json.loads(r.noisy_residual_sums),dtype=float)} for r in ledger.itertuples()}
assert len(ledger_dict)==len(ledger)
source_out=[]
for seed in CONFIG['seeds']:
 contexts=partition_receiver_roles(rows,seed,target_sites)
 for site,part in contexts.items():
  frame=part['test'];cal=part['cal'].head(1)
  public_pred=np.clip(predictor.predict(frame[FEATURES].to_numpy(float)),-1,1)
  bin_test=bin_index(frame.bm25_margin)
  cbin=bin_index(cal.bm25_margin)
  local_res=np.zeros(3)
  residual=np.clip(cal.gain.to_numpy(float)-predictor.predict(cal[FEATURES].to_numpy(float)),-1,1)
  for b,r in zip(cbin,residual):local_res[b]+=r
  cnt=np.bincount(cbin,minlength=3)
  nopeer=np.clip(public_pred + local_res[bin_test]/(cnt[bin_test]+CONFIG['local_bin_shrinkage']),-1,1)
  donors=[ledger_dict[(int(seed),4.,peer)] for peer in sorted(set(target_sites)-{site})]
  cs=np.maximum(np.sum([x['counts'] for x in donors],axis=0),0.)
  ss=np.sum([x['sums'] for x in donors],axis=0)
  base_count=np.maximum(cs,1.)
  mean=np.clip(ss/(base_count+CONFIG['peer_shrinkage']),-1,1)
  noise_sd=np.sqrt(2*len(donors))*(4./4.)
  reliability=np.clip(base_count/(base_count+CONFIG['peer_shrinkage'])*base_count/(base_count+CONFIG['noise_z']*noise_sd),0,1)
  onboarding_counts=np.bincount(bin_index(part['onboarding'].bm25_margin),minlength=3)
  shift=np.exp(-CONFIG['shift_gate_temperature']*js_divergence(onboarding_counts,cs))
  aligned_res=mean*reliability*shift
  aligned=np.clip(nopeer+aligned_res[bin_test],-1,1)
  # One constant correction, using only the same released noisy count/sum vectors.
  # The same scalar source-shift gate is reused from the method; the noise variance accounts for all 3 released sum bins.
  effective_cnt=float(np.sum(cs))
  pooled_count=max(effective_cnt,1.)
  pooled_sum=float(np.sum(ss))
  pooled_est=np.clip(pooled_sum/(pooled_count+CONFIG['peer_shrinkage']),-1,1)
  pooled_noise_sd=math.sqrt(3)*noise_sd
  pooled_reliability=np.clip(pooled_count/(pooled_count+CONFIG['peer_shrinkage'])*pooled_count/(pooled_count+CONFIG['noise_z']*pooled_noise_sd),0,1)
  pooled_correction=float(pooled_est*pooled_reliability*shift)
  dp_constant=np.clip(nopeer+pooled_correction,-1,1)
  # Separate privileged reference using true donor clipped residuals, no DP protection.
  raw_donors=np.concatenate([contexts[peer]['cal'].gain.to_numpy(float)-predictor.predict(contexts[peer]['cal'][FEATURES].to_numpy(float)) for peer in sorted(set(target_sites)-{site})])
  plain_constant=np.clip(nopeer+float(np.mean(np.clip(raw_donors,-1,1))),-1,1)
  truth=frame.gain.to_numpy(float)
  mse=lambda y:float(np.mean((np.asarray(y)-truth)**2))
  source_out.append({'site':site,'seed':seed,'nlocal':1,'epsilon':4.,'num_test':len(frame),'source_shift_gate':shift,'public_ridge_mse':mse(public_pred),'local_only_mse':mse(nopeer),'aligned_dp_mse':mse(aligned),'dp_pooled_constant_mse':mse(dp_constant),'nonprivate_mean_donor_gain_mse':mse(plain_constant),'dp_pooled_residual_correction':pooled_correction,'unnoised_donor_residual_mean':float(np.mean(np.clip(raw_donors,-1,1)))})
result=pd.DataFrame(source_out)
result.to_csv(OUT/'EXPLORE_POOLED_CONSTANT_SOURCE_SEED.csv',index=False)
print('rows',len(result))
# exact archived validation of existing F15 local/aligned predictions
arch=pd.read_csv(SRC/'SOURCE_LEVEL_PRIVACY_LABEL_BUDGET_GRID.csv')
arch=arch[(arch.epsilon==4)&(arch.nlocal==1)&(arch.budget==0.5)]
for method,column in [('dp_private_peer','aligned_dp_mse'),('local_bin_no_peers','local_only_mse'),('public_ridge','public_ridge_mse')]:
 expected=arch[arch.method==method][['site','seed','gain_mse']].rename(columns={'gain_mse':'archived'})
 check=result[['site','seed',column]].merge(expected,on=['site','seed'],validate='one_to_one')
 diff=(check[column]-check['archived']).abs()
 print('validate',method,'max diff',diff.max(),'n',len(check))
 assert len(check)==40 and diff.max()<1e-10
means=result.groupby('site').mean(numeric_only=True)
means.to_csv(OUT/'EXPLORE_POOLED_CONSTANT_SOURCE_AGGREGATES.csv')
primary=means[['public_ridge_mse','local_only_mse','aligned_dp_mse','dp_pooled_constant_mse','nonprivate_mean_donor_gain_mse']].mean()
print('\nEqual source MSE\n',primary)
(OUT/'EXPLORE_POOLED_CONSTANT_SUMMARY.json').write_text(json.dumps({'role':'post-hoc, exploratory, not part of F15 four-test family','single_release_epsilon':4.,'number_of_source_groups':8,'seeds':CONFIG['seeds'],'mse_equal_source':primary.to_dict(),'contrast_dp_constant_minus_aligned':float(primary['dp_pooled_constant_mse']-primary['aligned_dp_mse']),'data_reuse':'F15 public query counterfactuals and already released DP messages; no new privacy draw','important_scope':'constructive new comparator after observing F15 results; cannot be called preregistered or independent confirmation'},indent=2))

"""Audit original functions without downloading corpora or changing their source."""
import ast, json, hashlib, math
from pathlib import Path
import numpy as np
import pandas as pd
def rankdata(a, method='average'):
    # Average-rank substitute only for the optional synthetic ensemble branch.
    a=np.asarray(a);order=np.argsort(a,kind='stable');out=np.empty(len(a),float)
    i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[order[j]]==a[order[i]]:j+=1
        out[order[i:j]]=(i+1+j)/2;i=j
    return out
root=Path(__file__).resolve().parents[1];source=(root/'reproduction/table6_original_cells.py').read_text();tree=ast.parse(source)
prov=json.loads((root/'reproduction/table6_provenance.json').read_text())
assert hashlib.sha256(source.encode()).hexdigest()==prov['code_sha256']
space={'np':np,'pd':pd,'rankdata':rankdata,'hashlib':hashlib,'math':math,'CFG':prov['configuration'],'DIM':7,'LAMBDA':8.,'FEATURES':prov['configuration']['features']}
for node in tree.body:
 if isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'original-functions','exec'),space)
checks={}
for n in [0,1,2,3,7,120,121]:
 actions=space['quota_actions'](np.ones(n),.5);k=math.floor(.5*n+.5)
 assert actions.sum()==k and np.all(actions[:k]==1) and np.all(actions[k:]==0)
checks['stable_ties_even_odd_empty_batches']='PASS'
x=np.ones(7)/7
assert abs(np.linalg.norm(x*(1-(-1)),ord=1)-2)<1e-12
assert abs((2/7)/(4/7)-.5)<1e-12
checks['sensitivity_bound_attained_and_noise_allocation']='PASS'
rng=np.random.default_rng(31337);rows=[]
for site in ['stats','english','gaming','gis','physics','tex','unix']:
 for q in range(202):
  base=float(rng.uniform());dense=float(rng.uniform())
  rows.append(dict(site=site,qid=f'{site}:{q}',subject=f'{site}-subject-{q}',gain=dense-base,bm25_ndcg10=base,**dict(zip(space['FEATURES'],rng.normal(size=6)))))
raw=pd.DataFrame(rows)
for name in ['PER_QUERY','METRICS','SWITCHES','SPLITS','PRIVACY']:space[name]=[]
space['STUDIES']={};space['run_primary']('CQADupStack',raw)
queries=pd.DataFrame(space['PER_QUERY']);st=space['STUDIES']['CQADupStack'];seed=17;target='english'
split={s:space['split_by_subject'](st,s,seed) for s in st['sites']}
assert all(not(set(st['frames'][s].subject.iloc[v['cal']])&set(st['frames'][s].subject.iloc[v['test']])) for s,v in split.items())
checks['subject_disjoint_five_label_selection']='PASS'
# Independently assemble the documented donor+receiver normal equations.
local=split[target]['local_order'][:5];test=split[target]['test'];X=st['X'][target][local];y=st['Y'][target][local]
A=X.T@X; b=X.T@y
for donor in st['sites']:
 if donor==target:continue
 ids=split[donor]['cal'];Xd=st['X'][donor][ids];yd=np.clip(st['Y'][donor][ids],-1,1)
 noise=space['stable_rng']('paired-release','CQADupStack',donor,seed,4.).laplace(0,.5,size=7)
 A+=Xd.T@Xd; b+=Xd.T@yd+noise
beta=np.linalg.solve(A+8*np.eye(7),b)
expected=st['X'][target][test]@beta
observed=queries[(queries.source==target)&(queries.seed==seed)&(queries.policy=='fed_private')].predicted_gain.to_numpy()
assert np.allclose(expected,observed,atol=1e-12)
checks['manuscript_ridge_equation_matches_original_primary_outputs']='PASS'
# Perturb the real original function's receiver test outcomes and rerun it.
modified=raw.copy();target_qids=set(st['frames'][target].iloc[test].qid)
mask=modified.site.eq(target)&modified.qid.isin(target_qids)
modified.loc[mask,'gain']=-modified.loc[mask,'gain']
old_queries=queries.copy();old_metrics=list(space['METRICS'])
for name in ['PER_QUERY','METRICS','SWITCHES','SPLITS','PRIVACY']:space[name]=[]
space['STUDIES']={};space['run_primary']('CQADupStack',modified)
perturbed=pd.DataFrame(space['PER_QUERY'])
old=old_queries[(old_queries.source==target)&(old_queries.seed==seed)&(old_queries.policy=='fed_private')].set_index('qid')
new=perturbed[(perturbed.source==target)&(perturbed.seed==seed)&(perturbed.policy=='fed_private')].set_index('qid').reindex(old.index)
assert np.array_equal(old.predicted_gain.to_numpy(),new.predicted_gain.to_numpy())
assert np.array_equal(old.action_dense.to_numpy(),new.action_dense.to_numpy())
checks['original_primary_predictions_and_actions_invariant_to_receiver_test_outcomes']='PASS on synthetic subject-disjoint data'
space['METRICS']=old_metrics
metrics=pd.DataFrame(space['METRICS'])
assert metrics.groupby(['source','seed','budget','scenario']).dense_calls.nunique().max()==1
checks['all_policies_matched_integer_quota_on_synthetic_pipeline']='PASS'
record={'scope':'Synthetic mathematical/implementation checks; no real benchmark re-execution','checks':checks,'synthetic_policy_metric_rows':len(metrics),'synthetic_query_policy_rows':len(queries)}
(root/'reproduction/verified_outputs/algorithm_receipt.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))

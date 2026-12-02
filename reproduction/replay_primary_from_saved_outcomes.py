from pathlib import Path
import ast,json,hashlib,math
import numpy as np
import pandas as pd
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('RUN/FedUQ_Table6_Reproduction/neural_results')
source=(Path(__file__).resolve().parent/'table6_original_cells.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest()=='9217ab55b9df0720c3dadb3eb9e52df97127f32ce3e0d942e58d77898a19708c'
cfg=json.loads((root/'FROZEN_PROTOCOL.json').read_text());features=cfg['features']
functions=['stable_rng','prepare_study','split_by_subject','donor_release','ridge_beta','quota_actions','policy_score','paired_switch_audit','run_primary']
module=ast.Module(body=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in functions],type_ignores=[])
ns={'np':np,'pd':pd,'hashlib':hashlib,'math':math,'CFG':cfg,'FEATURES':features,'DIM':7,'LAMBDA':8.,'PER_QUERY':[],'METRICS':[],'SWITCHES':[],'SPLITS':[],'PRIVACY':[],'STUDIES':{},'rankdata':lambda a,method='average':pd.Series(a).rank(method=method).to_numpy()}
exec(compile(module,'retained_original_functions','exec'),ns)
for kind in ['CQADupStack','MedQuAD']:
 raw=pd.read_csv(root/f'BUILT_{kind}_QUERY_COUNTERFACTUALS.csv.gz',float_precision='round_trip')
 assert not raw.duplicated(['site','qid']).any()
 assert np.isfinite(raw[features+['gain','bm25_ndcg10','dense_ndcg10']].to_numpy()).all()
 assert np.max(np.abs(raw.gain-(raw.dense_ndcg10-raw.bm25_ndcg10)))<1e-12
 ns['run_primary'](kind,raw)
metrics=pd.DataFrame(ns['METRICS']);saved=pd.read_csv(root/'ALL_SOURCE_SEED_POLICY_METRICS.csv',float_precision='round_trip')
keys=['dataset','scenario','source','seed','epsilon','receiver_labels','budget','policy']
join=metrics.merge(saved,on=keys,suffixes=('_replay','_saved'),validate='one_to_one',how='outer',indicator=True);assert (join._merge=='both').all()
for col in ['dense_calls','n_queries']:assert (join[col+'_replay']==join[col+'_saved']).all()
md=float(np.abs(join.ndcg10_replay-join.ndcg10_saved).max());assert md<1e-12
q=pd.DataFrame(ns['PER_QUERY']);old=pd.read_csv(root/'PUBLIC_BENCHMARK_QUERY_DECISIONS.csv.gz',float_precision='round_trip')
k=['dataset','source','seed','qid','policy'];x=q.merge(old,on=k,suffixes=('_replay','_saved'),validate='one_to_one',how='outer',indicator=True);assert (x._merge=='both').all()
assert (x.action_dense_replay==x.action_dense_saved).all()
pred=float(np.abs(x.predicted_gain_replay-x.predicted_gain_saved).max());assert pred<1e-12
assert float(np.abs(x.observed_ndcg_replay-x.observed_ndcg_saved).max())<1e-12
split=pd.DataFrame(ns['SPLITS']);olds=pd.read_csv(root/'GROUP_DISJOINT_SPLIT_AUDIT.csv');assert not split.subject_leakage.any()
for c in ['calibration','test_queries','calibration_subjects','test_subjects']:
 z=split.merge(olds,on=['dataset','seed','source'],suffixes=('_replay','_saved'),validate='one_to_one');assert (z[c+'_replay']==z[c+'_saved']).all()
# Also check odd-batch occurrence and exact half-up allocation in saved metrics.
odd=saved[(saved.budget==.5)&(saved.policy=='fed_private')&((saved.n_queries%2)==1)]
assert (odd.dense_calls==np.floor(.5*odd.n_queries+.5)).all()
record={'status':'PASS','scope':'CPU replay from saved BM25/dense outcomes and sparse features; no new embeddings/retrieval','original_source_sha256':hashlib.sha256(source.encode()).hexdigest(),'full_primary_metric_rows_matched':len(join),'query_policy_rows_with_identical_actions':len(x),'subject_disjoint_splits_matched':len(split),'max_metric_difference':md,'max_prediction_difference':pred,'odd_half_quota_source_seed_cases':len(odd),'primary_actions_reconstructed_from_features_local_labels_and_seeded_donor_summaries':True,'rankdata_implementation':'Independent pandas average ranks in place of SciPy rankdata; final stored decisions exactly matched'}
Path('PRIMARY_REPLAY_RECEIPT.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))

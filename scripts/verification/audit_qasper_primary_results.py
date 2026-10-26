#!/usr/bin/env python3
"""Independent F16 numerical audit: works only from the user-uploaded output archive.
Does not re-run the QASPER retrievers, infer missing labels, or inspect unseen data.
"""
from pathlib import Path
from itertools import product
import hashlib, json, zipfile
import numpy as np
import pandas as pd

ROOT=Path('/mnt/data/f16_independent_audit')
D=ROOT/'FedUQ_QASPER_INDEPENDENT_REPLICATION_RESULTS'
MEAS=['local_no_peer','dp_aligned','dp_bin_permuted','public_ridge','nonprivate_reference']
EPS=1e-10

def close(actual,expected,name,tol=1e-12):
    if not np.isclose(actual, expected, rtol=0, atol=tol):
        raise AssertionError(f'{name}: computed {actual}, archived {expected}')

manifest=pd.read_csv(D/'SHA256_MANIFEST.csv')
checks=[]
for row in manifest.itertuples(index=False):
    f=D/row.relative_path
    got=hashlib.sha256(f.read_bytes()).hexdigest()
    checks.append({'relative_path':row.relative_path,'sha256_match':got==row.sha256,'size_match':f.stat().st_size==row.bytes})
assert all(x['sha256_match'] and x['size_match'] for x in checks)
assert set(x.name for x in D.iterdir() if x.is_file())==set(manifest.relative_path)|{'SHA256_MANIFEST.csv'}
assert hashlib.sha256((D/'FROZEN_PROTOCOL.json').read_bytes()).hexdigest()==json.loads((D/'FREEZE_BEFORE_TEST.json').read_text())['protocol_sha256']
assert hashlib.sha256((D/'FROZEN_PUBLIC_MODEL.json').read_bytes()).hexdigest()==json.loads((D/'FREEZE_BEFORE_TEST.json').read_text())['public_model_sha256']
pd.DataFrame(checks).to_csv(ROOT/'INDEPENDENT_FILE_HASH_CHECKS.csv',index=False)

rows=pd.read_csv(D/'PUBLIC_TEST_QUERY_RESULTS.csv.gz')
source=pd.read_csv(D/'SOURCE_ROLE_SUMMARY_ALL_METHODS.csv')
provenance=json.loads((D/'SOURCE_PROVENANCE.json').read_text())
assert len(rows)==36824
assert not rows.duplicated(['seed','client','qid_sha256','method']).any()
assert rows[['seed','client','qid_sha256']].drop_duplicates().shape[0]*8==len(rows)
assert rows.paper_sha256.nunique()==400 and rows.qid_sha256.nunique()==1200
assert set(rows.method)==set(MEAS)|{'local_ridge_or_public_fallback','bm25_margin','frozen_anchored_policy'}
assert set(rows.seed)=={17,23,41,59,83} and set(rows.client)==set(range(8))

# Integrity check: predicted action gains are scored against the same saved gold gain.
valid=rows[rows.method.isin(MEAS)].copy()
assert valid.squared_error.notna().all()
computed=(valid.predicted_action_gain_or_rank_score-valid.gold_action_gain)**2
assert np.allclose(computed.to_numpy(),valid.squared_error.to_numpy(),rtol=0,atol=2e-14)

# Equal-paper MSE: average queries by paper in each seed, then seeds and papers equally.
paper_seed=valid.groupby(['paper_sha256','seed','method'],as_index=False).squared_error.mean()
paper_means=paper_seed.groupby(['paper_sha256','method'],as_index=False).squared_error.mean()
paper_wide=paper_means.pivot(index='paper_sha256',columns='method',values='squared_error').dropna()
assert len(paper_wide)==400
archived_papers=pd.read_csv(D/'PAPER_BLOCK_PRIMARY_MSE.csv').set_index('paper_sha256').sort_index()
for m in MEAS:
    assert np.allclose(paper_wide[m].sort_index().to_numpy(),archived_papers[m].to_numpy(),atol=1e-14,rtol=0)
verdict=json.loads((D/'SCIENTIFIC_VERDICT.json').read_text())
for m in MEAS:close(paper_wide[m].mean(),verdict['paper_equal_MSE'][m],f'paper MSE {m}')
pd.DataFrame({'method':MEAS,'paper_equal_MSE':[paper_wide[m].mean() for m in MEAS]}).to_csv(ROOT/'INDEPENDENT_PAPER_EQUAL_MEANS.csv',index=False)

# Primary (not 400-paper sensitivity): average all test questions per client-seed, then five seeds per client.
client_seed=valid.groupby(['client','seed','method'],as_index=False).squared_error.mean()
client_wide=client_seed.groupby(['client','method'],as_index=False).squared_error.mean().pivot(index='client',columns='method',values='squared_error')
assert len(client_wide)==8
archived_client=pd.read_csv(D/'PSEUDOCLIENT_PRIMARY_MSE.csv').set_index('client').sort_index()
for m in MEAS:
    assert np.allclose(client_wide[m].to_numpy(),archived_client[m].to_numpy(),atol=1e-14,rtol=0)
client_wide.reset_index().to_csv(ROOT/'INDEPENDENT_CLIENT_MEANS.csv',index=False)

signs=np.array(list(product([-1.,1.],repeat=8)),dtype=float)
def p_exact(x):
    x=np.asarray(x,dtype=float)
    obs=abs(float(x.mean()))
    if obs<=1e-14:return 1.0
    return float(np.mean(np.abs((signs*x[None,:]).mean(axis=1))>=obs-1e-12))

contrasts=[('DP aligned versus local only','local_no_peer'),('DP aligned versus bin-permuted private messages','dp_bin_permuted')]
audit=[]
for label,control in contrasts:
    d=(client_wide[control]-client_wide.dp_aligned).to_numpy()
    pdiff=(paper_wide[control]-paper_wide.dp_aligned).to_numpy()
    p=p_exact(d)
    audit.append({'contrast':label,'client_equal_MSE_decrease':float(d.mean()),
                 'favorable_of_eight':int((d>1e-12).sum()),'exact_2s_p':p,
                 'paper_equal_MSE_decrease_sensitivity':float(pdiff.mean()),
                 'paper_favorable_of_400':int((pdiff>0).sum())})
order=sorted(range(2),key=lambda i:audit[i]['exact_2s_p'])
holm_max=0
for rank,j in enumerate(order):
    holm_max=max(holm_max,min(1,(2-rank)*audit[j]['exact_2s_p']))
    audit[j]['holm_p']=holm_max
for t in verdict['two_primary_tests']:
    a=next(x for x in audit if x['contrast']==t['contrast'])
    close(a['client_equal_MSE_decrease'],t['effect_mse_decrease_equal_clients'],'primary effect')
    close(a['exact_2s_p'],t['exact_8client_two_sided_p'],'raw p')
    close(a['holm_p'],t['holm_adjusted_p'],'holm p')
    close(a['paper_equal_MSE_decrease_sensitivity'],t['paper_equal_effect_sensitivity'],'paper effect')
    assert a['favorable_of_eight']==t['positive_simulated_clients']
pd.DataFrame(audit).to_csv(ROOT/'INDEPENDENT_PRIMARY_FROZEN_TESTS.csv',index=False)

# Matched query-actions per client-seed and exact anchored==BM25 baseline.
budget=[]
for (seed,client),g in rows.groupby(['seed','client']):
    n=g.qid_sha256.nunique()
    for method,df in g.groupby('method'):
        k=int(df.dense_called.sum())
        assert len(df)==n
        assert k==int(np.floor(n*0.5+0.5)), (seed,client,method,n,k)
        budget.append({'seed':seed,'client':client,'method':method,'n_queries':n,'dense_calls':k,'budget_ratio':k/n})
    bm=g[g.method=='bm25_margin'].set_index('qid_sha256').sort_index()
    anchored=g[g.method=='frozen_anchored_policy'].set_index('qid_sha256').sort_index()
    assert np.array_equal(bm.dense_called.to_numpy(),anchored.dense_called.to_numpy())
    assert np.allclose(bm.selected_action_ndcg10.to_numpy(),anchored.selected_action_ndcg10.to_numpy(),atol=0,rtol=0)
    assert np.allclose(bm.predicted_action_gain_or_rank_score.to_numpy(),anchored.predicted_action_gain_or_rank_score.to_numpy(),atol=0,rtol=0)
pd.DataFrame(budget).to_csv(ROOT/'INDEPENDENT_MATCHED_BUDGET_CHECKS.csv',index=False)

# Same method-specific client-seed MSE / nDCG in summary (for 1 label).
for (seed,client,method),g in rows.groupby(['seed','client','method']):
    entry=source.loc[(source.seed==seed)&(source.client==client)&(source.labels==1)&(source.method==method)]
    assert len(entry)==1
    close(g.selected_action_ndcg10.mean(),float(entry.iloc[0].nDCG10_at_frozen_budget),'nDCG summary')
    if method in MEAS+['local_ridge_or_public_fallback']:
        close(g.squared_error.mean(),float(entry.iloc[0].MSE_gain),'MSE summary')

# Paper coverage with recorded mapping exclusions.
counts=provenance['test_mapping']
assert rows.qid_sha256.nunique()==counts['retained_queries']==1200
assert rows.paper_sha256.nunique()==counts['papers_with_questions']==400
assert counts['excluded_reasons']['partially_unmatched_evidence_question']==110
assert counts['excluded_reasons']['no_text_evidence']==141
assert (D/'RELEASED_PRIVATE_MESSAGES_LEDGER.csv').exists()
ledger=pd.read_csv(D/'RELEASED_PRIVATE_MESSAGES_LEDGER.csv')
assert len(ledger)==40 and ledger.groupby('simulated_client').size().eq(5).all()
assert ledger.epsilon.eq(4).all()
assert ledger.noise_scale_each_component.eq(1).all()
assert ledger.count_L1_sensitivity.eq(2).all()
assert ledger.sum_L1_sensitivity.eq(2).all()
assert json.loads((D/'PRIVACY_ACCOUNTING_AND_SCOPE.json').read_text())['worst_sequential_eps_per_overlapping_donor_record']==20.0

summary={
 'archive_files_including_manifest':len(list(D.iterdir())),
 'manifest_entries_verified':len(checks),
 'query_method_rows':len(rows),
 'unique_seed_client_query_instances':int(rows[['seed','client','qid_sha256']].drop_duplicates().shape[0]),
 'unique_test_query_ids':int(rows.qid_sha256.nunique()),
 'unique_heldout_papers_represented':int(rows.paper_sha256.nunique()),
 'test_gold_questions_excluded':int(sum(counts['excluded_reasons'].values())),
 'privacy_noisy_releases':len(ledger),
 'budget_rows_checked':len(budget),
 'exact_anchored_matches_bm25_at_query_level':True,
 'raw_predicted_MSE_arithmetic_verified':True,
 'source_level_five_label_results_not_independently_reconstructed_from_query_level':True,
 'trained_model_and_retrieval_rerun':False,
 'test_archive_bytes_in_user_zip':False,
 'raw_p_deterministically_recomputed':True,
 'paper_bootstrap_rng_not_independently_rerun':True,
 'primary_positive_replication':False,
}
(ROOT/'INDEPENDENT_AUDIT_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
print(pd.DataFrame(audit).to_string(index=False))
print('paper means',paper_wide.mean().to_dict())
print('client means',client_wide.mean().to_dict())

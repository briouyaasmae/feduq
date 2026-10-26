"""Verify integrity, budget matching, and numeric consistency of an executed F15 result ZIP.
Usage: python verify_output_independently.py /path/to/FedUQ_F15_PRIVACY_COLDSTART_RESULTS.zip
This checks saved outputs, not independent embedding regeneration or private-implementation certification.
"""
import io,sys,json,hashlib,zipfile,math
from pathlib import PurePosixPath
import numpy as np,pandas as pd

def audit(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None, 'Corrupt ZIP archive'
        files={n:z.read(n) for n in z.namelist() if not n.endswith('/')}
        assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in files), 'Unsafe archive paths'
        names=lambda suffix:[n for n in files if n.endswith('/'+suffix)]
        def load(name,mode='csv'):
            paths=names(name)
            assert len(paths)==1,(name,paths)
            if mode=='json':return json.loads(files[paths[0]])
            return pd.read_csv(io.BytesIO(files[paths[0]]),compression='gzip' if name.endswith('.gz') else None)
        mani=load('SHA256_MANIFEST.csv')
        for row in mani.itertuples(index=False):
            paths=names(row.file);assert len(paths)==1,(row.file,paths)
            data=files[paths[0]]
            assert len(data)==int(row.bytes),row.file
            assert hashlib.sha256(data).hexdigest()==row.sha256,row.file
        config=load('FROZEN_PROTOCOL.json','json')
        privacy=load('PRIVACY_ACCOUNTING_AND_SCOPE.json','json')
        releases=load('DP_NOISY_MESSAGE_LEDGER.csv')
        sr=load('SOURCE_LEVEL_PRIVACY_LABEL_BUDGET_GRID.csv')
        pq=load('PRIMARY_QUERY_LEVEL_MATCHED_BUDGET.csv.gz')
        family=load('FROZEN_FOUR_COMPARISONS.csv')
        frozen=load('FROZEN_POLICY_CHOICE.json','json')
        result=load('SCIENTIFIC_VERDICT_AND_BOUNDARIES.json','json')
        print('PASS output manifest files:',len(mani))
        assert len(releases)==len(config['seeds'])*len(config['epsilons'])*sr.site.nunique()
        expected_eps=len(config['seeds'])*sum(config['epsilons'])
        assert abs(privacy['max_epsilon_sequential_all_grid_releases_per_source']-expected_eps)<1e-9
        print('PASS privacy composition per site epsilon:',expected_eps,'release records:',len(releases))
        assert not sr.duplicated(['site','seed','epsilon','nlocal','budget','method']).any()
        assert (sr.dense_calls==np.floor(sr.n_test*sr.budget+0.5).astype(int)).all()
        assert sr.groupby(['site','seed','epsilon','nlocal','budget']).dense_calls.nunique().max()==1
        n_methods=sr.method.nunique()
        expected=len(config['seeds'])*len(config['epsilons'])*len(config['local_labels'])*len(config['budgets'])*sr.site.nunique()*n_methods
        assert len(sr)==expected,(len(sr),expected)
        print('PASS all dense-action budgets:',len(sr),'rows; methods:',n_methods)
        # Independently reconstruct each printed source mean from query outcomes.
        primary=sr[(sr.epsilon==config['primary_epsilon']) &
                   (sr.budget==config['primary_budget']) &
                   sr.nlocal.isin([config['primary_calibration_labels'],config['primary_policy_labels']])]
        gp=pq.groupby(['site','seed','epsilon','nlocal','method'],as_index=False).agg(
            mean_q_ndcg=('nDCG10','mean'),n=('qid_sha256','size'),dense=('dense_call','sum'))
        joined=primary.merge(gp,on=['site','seed','epsilon','nlocal','method'],how='outer',validate='one_to_one',indicator=True)
        assert joined['_merge'].eq('both').all()
        assert np.allclose(joined.nDCG10,joined.mean_q_ndcg,atol=5e-12,rtol=0),abs(joined.nDCG10-joined.mean_q_ndcg).max()
        assert (joined.n==joined.n_test).all() and (joined.dense==joined.dense_calls).all()
        assert len(family)==4
        print('PASS query-level-to-source reconstruction for',len(joined),'primary policy cells')
        assert result['selected_peer_anchor_alpha']==frozen['alpha']
        assert bool(result['joint_privacy_utility_coldstart_and_retrieval_claim_passed'])==bool(
          result['calibration_claim_passed_adjusted_family'] and result['incremental_retrieval_claim_passed_adjusted_family'])
        print('PASS consistent frozen choice and declared verdict; alpha:',frozen['alpha'])
        print('AUDIT COMPLETE. Notes: this does not establish independently reproduced retrieval or independent institution-level inference.')

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python verify_output_independently.py OUTPUT.zip')
    audit(sys.argv[1])

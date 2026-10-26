#!/usr/bin/env python3
"""Independent arithmetic/integrity verifier of a F16 Kaggle output archive.
Requires pandas/numpy, and doesn't need external network or dataset downloads.
Usage: python verify_results_zip.py path/to/FedUQ_QASPER_INDEPENDENT_REPLICATION_RESULTS.zip
"""
import sys, zipfile, io, hashlib, itertools, json
import pandas as pd
import numpy as np

def verify(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None,'Corrupted ZIP member'
        entries={name.rsplit('/',1)[-1]:name for name in z.namelist() if not name.endswith('/')}
        def blob(n):
            if n not in entries:raise RuntimeError('Missing output '+n)
            return z.read(entries[n])
        manifest=pd.read_csv(io.BytesIO(blob('SHA256_MANIFEST.csv')))
        for r in manifest.itertuples(index=False):
            content=blob(r.relative_path)
            assert len(content)==int(r.bytes),'Size mismatch: '+r.relative_path
            assert hashlib.sha256(content).hexdigest()==r.sha256,'Hash mismatch: '+r.relative_path
        proto=json.loads(blob('FROZEN_PROTOCOL.json'))
        assert proto['epsilon_per_release']==4.0 and proto['local_labels']==[1,5]
        assert proto['anchored_alpha_frozen_from_prior_F15']==0
        assert proto['seeds']==[17,23,41,59,83]
        ledger=pd.read_csv(io.BytesIO(blob('RELEASED_PRIVATE_MESSAGES_LEDGER.csv')))
        assert len(ledger)==40 and ledger.simulated_client.nunique()==8
        assert set(ledger.epsilon.unique())=={4.0}
        assert set(ledger.noise_scale_each_component.unique())=={1.0}
        assert ledger.groupby(['seed','simulated_client']).size().eq(1).all()
        frozen=json.loads(blob('FREEZE_BEFORE_TEST.json'))
        assert hashlib.sha256(blob('FROZEN_PROTOCOL.json')).hexdigest()==frozen['protocol_sha256']
        assert hashlib.sha256(blob('FROZEN_PUBLIC_MODEL.json')).hexdigest()==frozen['public_model_sha256']
        role=pd.read_csv(io.BytesIO(blob('SOURCE_ROLE_SUMMARY_ALL_METHODS.csv')))
        assert role.groupby(['seed','client','labels']).budget_dense_calls.nunique().max()==1
        query=pd.read_csv(io.BytesIO(blob('PUBLIC_TEST_QUERY_RESULTS.csv.gz')),compression='gzip')
        methods=['local_no_peer','dp_aligned','dp_bin_permuted','public_ridge','nonprivate_reference']
        d=query[query.method.isin(methods)]
        assert d.squared_error.notna().all()
        cs=d.groupby(['client','seed','method'],as_index=False).squared_error.mean()
        cl=cs.groupby(['client','method'],as_index=False).squared_error.mean().pivot(index='client',columns='method',values='squared_error').dropna()
        assert len(cl)==8
        frozen_tests=pd.read_csv(io.BytesIO(blob('FROZEN_TWO_PRIMARY_COMPARISONS.csv')))
        for name,control in [('DP aligned versus local only','local_no_peer'),
                             ('DP aligned versus bin-permuted private messages','dp_bin_permuted')]:
            row=frozen_tests[frozen_tests.contrast==name].iloc[0]
            effect=(cl[control]-cl['dp_aligned']).values
            assert np.isclose(effect.mean(),row.effect_mse_decrease_equal_clients,atol=1e-12)
            assert int((effect>1e-12).sum())==int(row.positive_simulated_clients)
            observed=abs(effect.mean())
            allsigns=np.asarray(list(itertools.product([-1.,1.],repeat=8)),dtype=float)
            p=1.0 if observed<=1e-14 else float(np.mean(np.abs((allsigns*effect[None,:]).mean(axis=1))>=observed-1e-12))
            assert np.isclose(p,row.exact_8client_two_sided_p,atol=1e-12)
        assert frozen_tests.holm_adjusted_p.between(0,1).all()
        readout=json.loads(blob('SCIENTIFIC_VERDICT.json'))
        assert bool(readout['both_primary_calibration_contrasts_passed_Holm'])==bool(
           ((frozen_tests.holm_adjusted_p<.05)&(frozen_tests.effect_mse_decrease_equal_clients>0)).all())
        assert readout['privacy_composition_worst_eps_per_simulated_client']==20.0
        print('PASS: archive hashes',len(manifest),' DP releases',len(ledger),
              ' budget matches, frozen alpha=0, two exact eight-client tests and verdict.')
        print(frozen_tests[['contrast','effect_mse_decrease_equal_clients','exact_8client_two_sided_p','holm_adjusted_p']].to_string(index=False))

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python verify_results_zip.py RESULTS.zip')
    verify(sys.argv[1])

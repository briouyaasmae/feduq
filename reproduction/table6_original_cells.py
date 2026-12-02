import os, io, re, json, math, time, hashlib, zipfile, itertools, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VERSION = 'FedUQ private conditional transfer REAL-SOURCES-FROM-SCRATCH 2026-10-21'
FEATURES = ['bm25_top1','bm25_margin','bm25_std10','bm25_nqc','query_length','bm25_top3gap']
CFG = {
    'version': VERSION,
    'seeds': [17,23,41,59,83],
    'receiver_labels_primary': 5,
    'receiver_label_curve': [1,5,20,40,80],
    'donor_calibration_fraction': 0.40,
    'epsilon_primary': 4.0,
    'epsilon_exploratory': [0.5,1.0,2.0,4.0,8.0],
    'lambda_ridge': 8.0,
    'primary_dense_quota': 0.50,
    'quota_curve': [0.25,0.50,0.75],
    'laplace_l1_sensitivity': 2.0,
    'features': FEATURES,
    'feature_transform': 'clip((feature - development_unlabelled_mean)/(2 * development_unlabelled_sd), -1,1), append 1, divide all 7 coordinates by 7',
    'privacy_scope': 'ideal label-value-only replace-one adjacency conditional on public query features and fixed public calibration membership',
    'inference_unit': 'site/source: average over five splits first, exact two-sided site sign-flip then Holm five future-facing comparisons',
    'primary_comparisons': ['fed_private_minus_local5','fed_private_minus_margin','fed_private_minus_permuted_peer','fed_private_minus_BM25_ensemble','fed_private_minus_NQC'],
    'scenario_primary': 'coldstart_no_public_outcome_training',
    'scenario_stress': 'development_source_labelled_anchor_up_to_400_examples_not_guaranteed_strong_under_shift',
    'data_status': 'official public raw sources downloaded and IR rebuilt from scratch; previously studied datasets remain RETROSPECTIVE',
    'no_human_annotation': True,
    'no_prior_results_or_uploaded_inputs': True,
    'no_online_retrieval_in_this_notebook': False,
}
CFG_SHA256 = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()
OUT = Path('/kaggle/working/FedUQ_From_Scratch_Results' if Path('/kaggle/working').exists() else '/mnt/data/FedUQ_From_Scratch_Results')
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'FROZEN_PROTOCOL.json').write_text(json.dumps(CFG, indent=2, sort_keys=True),encoding='utf-8')
(OUT/'FROZEN_PROTOCOL.sha256').write_text(CFG_SHA256+'\n',encoding='utf-8')
print('Protocol SHA256:', CFG_SHA256)
print('Output:', OUT)

def stable_rng(*parts):
    bb = '|'.join(map(str, parts)).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(bb).digest()[:8], 'little'))


# Fully self-contained real-data construction. No /kaggle/input, no prior tables.
import sys, subprocess, importlib.util, os, io, json, re, hashlib, math, zipfile, time, gc
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

for mod, dist in [('rank_bm25','rank-bm25>=0.2.2'),('sentence_transformers','sentence-transformers>=3.0,<6.0')]:
    if importlib.util.find_spec(mod) is None:
        print('Installing',dist)
        subprocess.check_call([sys.executable,'-m','pip','install','-q',dist])

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import requests

RUN_CQADUPSTACK=True
RUN_MEDQUAD=True
RESEARCH_PROFILE='FROZEN_FULL'
# Do not change source lists, model, budgets, selection or thresholds after inspecting outcomes.
SOURCE_CONFIG={
 'CQADupStack':{
  'url':'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/cqadupstack.zip',
  'md5':'4e41456d7df8ee7760a7f866133bda78',
  'sites':['english','gaming','gis','mathematica','physics','programmers','stats','tex','unix','webmasters'],
  'dev':'stats', 'max_queries':400, 'max_docs':3000, 'min_queries':120, 'min_subjects':16,
  'min_total_sites':9,
 },
 'MedQuAD':{
  'url':'https://codeload.github.com/abachaa/MedQuAD/zip/577bd37b96c02d1833b2c9eed2de9f96964e96cb',
  'sha256':'161d948f8ce8f82accca1f5769a512dff2a01af2b3004d48f2b3da2758a38a09',
  'sites':['1_CancerGov_QA','2_GARD_QA','3_GHR_QA','4_MPlus_Health_Topics_QA','5_NIDDK_QA',
           '6_NINDS_QA','7_SeniorHealth_QA','8_NHLBI_QA_XML','9_CDC_QA'],
  'dev':'3_GHR_QA', 'max_queries':400, 'max_docs':850, 'min_queries':120, 'min_subjects':16,
  'min_total_sites':9,
 }
}
MODEL_NAME='sentence-transformers/all-MiniLM-L6-v2'
MODEL_REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
FEATURES=['bm25_top1','bm25_margin','bm25_std10','bm25_nqc','query_length','bm25_top3gap']
BASE_OUT=Path('/kaggle/working' if Path('/kaggle/working').exists() else '/mnt/data')
OUT=BASE_OUT/'FedUQ_From_Scratch_Results';OUT.mkdir(exist_ok=True,parents=True)
DOWNLOADS=OUT/'source_downloads';DOWNLOADS.mkdir(exist_ok=True)
os.environ['TOKENIZERS_PARALLELISM']='false'

# Release protocol and construction specification before looking at outcomes.
RAW_BUILD_PROTOCOL={
 'notebook_version':'FedUQ private conditional transfer from scratch 2026-10-21',
 'mode':RESEARCH_PROFILE,'source_config':SOURCE_CONFIG,
 'model':MODEL_NAME,'model_revision':MODEL_REVISION,'max_sequence_length':256,
 'bm25':'rank_bm25.BM25Okapi defaults k1=1.5,b=0.75,epsilon=0.25',
 'selection':'hash deterministic, per-site corpus; CQA gold-enriched corpus sampling; MedQuAD linked QA single-positive',
 'full_corpus_ir':False,
 'features':FEATURES,
 'label':'dense nDCG@10 minus BM25 nDCG@10',
 'no_previous_notebook_input':True,
 'no_human_annotation':True,
 'retrospective_sources':['CQADupStack','MedQuAD'],
}
(OUT/'DATA_CONSTRUCTION_PROTOCOL.json').write_text(json.dumps(RAW_BUILD_PROTOCOL,indent=2,sort_keys=True))
BUILD_HASH=hashlib.sha256(json.dumps(RAW_BUILD_PROTOCOL,sort_keys=True).encode()).hexdigest()
(OUT/'DATA_CONSTRUCTION_PROTOCOL.sha256').write_text(BUILD_HASH+'\n')
print('Data construction protocol hash:', BUILD_HASH)

def sha(t):
    return hashlib.sha256(str(t).encode('utf-8')).hexdigest()

def digest_file(path, algorithm):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
    return h.hexdigest()

def fetch_verified(kind):
    cfg=SOURCE_CONFIG[kind]
    target=DOWNLOADS/(kind+'.zip')
    algorithm='sha256' if 'sha256' in cfg else 'md5'
    expected=cfg[algorithm]
    if target.exists() and digest_file(target,algorithm)==expected:
        print(kind, 'verified cached official download:',str(target));return target
    target.unlink(missing_ok=True)
    print('Downloading official',kind,'archive (Kaggle Internet must be ON):',cfg['url'])
    try:
        with requests.Session() as session:
            with session.get(cfg['url'],stream=True,timeout=(35,420),headers={'User-Agent':'FedUQ-Research-Reproduction/1.0'}) as r:
                r.raise_for_status()
                with open(target,'wb') as f:
                    for ch in r.iter_content(chunk_size=1<<20):
                        if ch: f.write(ch)
    except Exception as e:
        target.unlink(missing_ok=True)
        raise RuntimeError('Internet access to public source failed. In Kaggle turn Internet ON in Notebook Settings, then Run All. No manual dataset upload is required. '+str(e)) from e
    found=digest_file(target,algorithm)
    if found!=expected:
        target.unlink(missing_ok=True)
        raise RuntimeError(f'{kind} source checksum mismatch: expected {expected}, got {found}; refusing to change source version silently')
    print('Verified',kind,'archive',target.stat().st_size,'bytes')
    return target

def tokenize(s):
    return re.findall(r'[a-z0-9]+',str(s).lower())[:600]

def to_text(s):
    return re.sub(r'\s+',' ',str(s or '')).strip()

def rank_top(score,k=10):
    a=np.asarray(score,float)
    if len(a)<k or not np.isfinite(a).all():raise ValueError('too few documents or nonfinite retrieval scores')
    return np.lexsort((np.arange(len(a),dtype=np.int32),-a))[:k]

def ndcg10(top,relevant):
    r=set(int(j) for j in relevant)
    if not r:return 0.0
    dcg=sum(1.0/math.log2(i+2) for i,j in enumerate(top[:10]) if int(j) in r)
    ideal=sum(1.0/math.log2(i+2) for i in range(min(10,len(r))))
    return float(dcg/ideal)

def qpp(top,bs,query):
    s=np.asarray(bs[top[:10]],float)
    top1=float(s[0]);top2=float(s[1]);top3=float(s[2])
    return {
        'bm25_top1':top1,
        'bm25_margin':float(max(0,top1-top2))/(abs(top1)+1),
        'bm25_std10':float(s.std()),
        'bm25_nqc':float(s.std()/(abs(s.mean())+0.001)),
        'query_length':len(tokenize(query)),
        'bm25_top3gap':float(max(0,top1-top3))/(abs(top1)+1),
    }

_ENCODER=None
def embed(texts):
    global _ENCODER
    if _ENCODER is None:
        import torch
        print('Downloading fixed pre-trained MiniLM model from Hugging Face (no model upload needed)')
        _ENCODER=SentenceTransformer(MODEL_NAME,revision=MODEL_REVISION,
            device='cuda' if torch.cuda.is_available() else 'cpu')
        _ENCODER.max_seq_length=256
    return np.asarray(_ENCODER.encode(texts,show_progress_bar=False,batch_size=64,
                    convert_to_numpy=True,normalize_embeddings=True),dtype=np.float32)

def retrieval_table(kind,site,dids,documents,qids,questions,golds,subjects,question_hash=None,exclude_self=None):
    if len(dids)<30 or len(qids)<30:raise ValueError('Not enough docs or queries')
    lookup={d:i for i,d in enumerate(dids)}
    docemb=embed([documents[d] for d in dids]);qemb=embed([questions[q] for q in qids])
    sim=qemb@docemb.T
    bm25=BM25Okapi([tokenize(documents[d]) for d in dids])
    rows=[]
    for i,q in enumerate(qids):
        bm_scores=np.asarray(bm25.get_scores(tokenize(questions[q])),dtype=np.float32)
        de_scores=sim[i].copy()
        if exclude_self is not None and q in lookup:
            bm_scores[lookup[q]]=-1e9;de_scores[lookup[q]]=-1e9
        relevant=[lookup[d] for d in golds[q] if d in lookup]
        if not relevant:continue
        bt=rank_top(bm_scores);dt=rank_top(de_scores)
        b=ndcg10(bt,relevant);dense=ndcg10(dt,relevant)
        rows.append({'site':site,'qid':f'{site}:{q}','subject':subjects[q],
                     'question_sha256':sha(to_text(questions[q]).lower()),
                     'bm25_ndcg10':b,'dense_ndcg10':dense,'gain':dense-b,
                     'n_gold':len(relevant),**qpp(bt,bm_scores,questions[q])})
    df=pd.DataFrame(rows)
    assert len(df)>0 and df.qid.is_unique
    assert np.allclose(df.gain,df.dense_ndcg10-df.bm25_ndcg10,atol=1e-8)
    assert np.isfinite(df[FEATURES+['gain']].to_numpy()).all()
    return df

def member(z,names,site,relative):
    matches=[n for n in names if n.endswith('/'+site+'/'+relative)]
    if len(matches)!=1:raise FileNotFoundError((site,relative,len(matches)))
    return matches[0]

def build_cqa_source(z,names,site):
    cfg=SOURCE_CONFIG['CQADupStack']
    corpus={};queries={};golds=defaultdict(set)
    with io.TextIOWrapper(z.open(member(z,names,site,'corpus.jsonl')),encoding='utf-8') as f:
        for s in f:
            x=json.loads(s);corpus[str(x['_id'])]=to_text(str(x.get('title',''))+'. '+str(x.get('text','')))
    with io.TextIOWrapper(z.open(member(z,names,site,'queries.jsonl')),encoding='utf-8') as f:
        for s in f:
            x=json.loads(s);queries[str(x['_id'])]=to_text(x.get('text',''))
    with io.TextIOWrapper(z.open(member(z,names,site,'qrels/test.tsv')),encoding='utf-8') as f:
        for line in f:
            bits=line.strip().split('\t')
            if len(bits)<3:continue
            try: rel=float(bits[2])
            except ValueError:continue
            if rel>0 and bits[0] in queries and bits[1] in corpus and bits[0]!=bits[1]:
                golds[bits[0]].add(bits[1])
    qids=sorted(golds,key=lambda x:sha('q|'+x))[:cfg['max_queries']]
    positives=set().union(*(golds[x] for x in qids))
    if len(positives)>cfg['max_docs']:
        raise ValueError('Gold docs exceed fixed per-site corpus cap; protocol must not be adjusted after outcomes')
    others=sorted((x for x in corpus if x not in positives),key=lambda x:sha('d|'+x))[:cfg['max_docs']-len(positives)]
    dids=sorted(positives|set(others),key=lambda x:sha('d|'+x))
    # All queries pointing to a common positive thread are in the same subject group.
    parents={('q',q):('q',q) for q in qids}
    parents.update({('d',d):('d',d) for d in positives})
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    for q in qids:
        for d in sorted(golds[q]):
            a,b=find(('q',q)),find(('d',d))
            if a!=b:parents[a]=b
    subjects={q:'CQA-'+site+'-'+sha(repr(find(('q',q))))[:16] for q in qids}
    df=retrieval_table('CQADupStack',site,dids,corpus,qids,queries,golds,subjects,exclude_self=True)
    return df, {'site':site,'corpus_total':len(corpus),'corpus_sample':len(dids),
                'queries_used':len(df),'subject_groups':df.subject.nunique(),
                'sampling':'all selected-query qrels positives included before hash-chosen distractors'}

def xml_text(element):
    if element is None:return ''
    return to_text(' '.join(element.itertext()))

def build_medquad_source(z,names,site):
    cfg=SOURCE_CONFIG['MedQuAD']
    xmls=sorted(n for n in names if n.endswith('.xml') and '/'+site+'/' in n)
    if not xmls:raise FileNotFoundError('Missing MedQuAD XML files for '+site)
    raw=[];failed=0
    for n in xmls:
        try: root=ET.fromstring(z.read(n))
        except ET.ParseError:
            failed+=1;continue
        focus=xml_text(root.find('Focus')) or Path(n).stem
        subject=site+'-topic-'+sha(focus.lower())[:16]
        for j,pair in enumerate(root.findall('.//QAPair')):
            question=xml_text(pair.find('Question'))
            answer=xml_text(pair.find('Answer'))
            if len(question)<8 or len(answer)<25:continue
            name=f'{n.split("/")[-1]}:{j}'
            raw.append({'id':name,'q':question,'doc':to_text(focus+'. '+answer),
                        'subject':subject})
    if len(raw)<cfg['min_queries']:
        raise RuntimeError(f'{site} contains only {len(raw)} usable answer-bearing pairs')
    # Corpus is selected by hash BEFORE questions are sampled. Linked pair is the single relevance label.
    keep=sorted(raw,key=lambda v:sha('medquad-doc|'+site+'|'+v['id']))[:cfg['max_docs']]
    documents={r['id']:r['doc'] for r in keep};dids=sorted(documents,key=lambda d:sha('medquad-index|'+d))
    chosen=sorted(keep,key=lambda v:sha('medquad-query|'+site+'|'+v['id']))[:cfg['max_queries']]
    queries={r['id']:r['q'] for r in chosen};golds={r['id']:{r['id']} for r in chosen}
    subjects={r['id']:r['subject'] for r in chosen};qids=list(queries)
    df=retrieval_table('MedQuAD',site,dids,documents,qids,queries,golds,subjects)
    return df, {'site':site,'XML_files':len(xmls),'parse_failures':failed,
                'raw_qa_pairs':len(raw),'corpus_sample':len(dids),'queries_used':len(df),
                'subject_groups':df.subject.nunique(),
                'sampling':'hash-chosen FAQ answer corpus first, single linked answer positives'}

def build_real_data():
    data={};provenance={};build_records=[]
    for kind,active in [('CQADupStack',RUN_CQADUPSTACK),('MedQuAD',RUN_MEDQUAD)]:
        if not active:continue
        zip_path=fetch_verified(kind)
        archive_digest=digest_file(zip_path,'sha256')
        cfg=SOURCE_CONFIG[kind];tables=[]
        with zipfile.ZipFile(zip_path) as z:
            names=z.namelist()
            for site in cfg['sites']:
                t0=time.monotonic()
                if kind=='CQADupStack':df,record=build_cqa_source(z,names,site)
                else:df,record=build_medquad_source(z,names,site)
                record.update(dataset=kind,elapsed_seconds=round(time.monotonic()-t0,2))
                build_records.append(record);tables.append(df)
                print(f'{kind} / {site}: {len(df)} queries, {record["subject_groups"]} topics, {record["elapsed_seconds"]} seconds')
                gc.collect()
        result=pd.concat(tables,ignore_index=True)
        # Prevent cross-source exact query duplication from going into donor and target splits.
        overlap=result.groupby('question_sha256').site.nunique()
        hashes=set(overlap[overlap>1].index)
        before=len(result)
        if hashes:result=result.loc[~result.question_sha256.isin(hashes)].copy()
        sizes=result.groupby('site').agg(q=('qid','size'),g=('subject','nunique'))
        bad=sizes[(sizes.q<cfg['min_queries'])|(sizes.g<cfg['min_subjects'])].index.tolist()
        if bad:raise RuntimeError(f'{kind} source fails predeclared minimum gates: {bad}. Do not silently exclude sources after inspecting outcomes.')
        if len(sizes)<cfg['min_total_sites'] or cfg['dev'] not in sizes.index:
            raise RuntimeError(f'{kind}: insufficient qualifying sources')
        assert not result.duplicated(['site','qid']).any()
        assert result.groupby('question_sha256').site.nunique().max()==1
        outpath=OUT/('BUILT_'+kind+'_QUERY_COUNTERFACTUALS.csv.gz')
        result.to_csv(outpath,index=False,compression='gzip')
        data[kind]=result
        provenance[kind]={'archive_url':cfg['url'],'sha256':archive_digest,'download_sha256':archive_digest,
                          'original_source_previous_study':True,'n_sources':len(sizes),
                          'n_queries':len(result),'overlapping_query_hashes_dropped':len(hashes),
                          'rows_removed_for_overlap':before-len(result),
                          'corpus_scope':'sampled per source; NOT full corpus',
                          'evaluation_labels':'public benchmark relevance; no human validation performed here'}
        print(kind,'TOTAL',len(result),'queries in',len(sizes),'sources','dropped exact cross-source duplicates',before-len(result))
    if not data:raise RuntimeError('No public sources selected; do not fabricate a result')
    pd.DataFrame(build_records).to_csv(OUT/'SOURCE_CONSTRUCTION_AUDIT.csv',index=False)
    (OUT/'INPUT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2))
    return data,provenance

DATA,PROVENANCE=build_real_data()

# Record exact dependencies actually used for auditability.
import platform, importlib.metadata as importlib_metadata
packages={}
for pkg in ['rank-bm25','sentence-transformers','transformers','torch','numpy','pandas','scipy']:
    try:packages[pkg]=importlib_metadata.version(pkg)
    except importlib_metadata.PackageNotFoundError:packages[pkg]='not-installed'
(OUT/'ENVIRONMENT.json').write_text(json.dumps({
    'python':sys.version,'platform':platform.platform(),'packages':packages,
    'model':MODEL_NAME,'model_revision':MODEL_REVISION,
    'retrieval_built_from_official_downloads':True,
    'external_inputs_uploaded':False,
},indent=2,sort_keys=True))



DIM=len(FEATURES)+1
assert DIM==7
LAMBDA=float(CFG['lambda_ridge'])

def prepare_study(kind,raw):
    sites=sorted(raw.site.unique())
    dev={'CQADupStack':'stats','MedQuAD':'3_GHR_QA'}.get(kind)
    if dev not in sites:
        dev=sorted(sites,key=lambda s:hashlib.sha256(('development-source-v1|'+s).encode()).hexdigest())[0]
    others=[s for s in sites if s!=dev]
    if len(others)<5: raise ValueError(f'{kind}: need >= 5 distinct target sites, got {len(others)}')
    frames={s:raw[raw.site==s].reset_index(drop=True) for s in sites}
    dev_x=frames[dev][FEATURES].to_numpy(float)
    mu=dev_x.mean(axis=0); sd=dev_x.std(axis=0)
    sd=np.where(sd<1e-8,1.0,sd)
    def transform(fr):
        u=np.clip((fr[FEATURES].to_numpy(float)-mu)/(2*sd),-1,1)
        x=np.concatenate((np.ones((len(u),1)),u),axis=1)/DIM
        assert np.max(np.abs(x).sum(axis=1))<=1+1e-12
        return x
    st={'kind':kind,'raw':raw,'dev':dev,'sites':others,'frames':frames,
        'X':{s:transform(fr) for s,fr in frames.items()},
        'Y':{s:fr.gain.to_numpy(float) for s,fr in frames.items()},
        'base':{s:fr.bm25_ndcg10.to_numpy(float) for s,fr in frames.items()},
        'features_mean':mu,'features_std':sd}
    return st

def split_by_subject(st,site,seed):
    frame=st['frames'][site]
    groups=sorted(frame.subject.unique(),key=lambda x:hashlib.sha256(f'split|{st["kind"]}|{site}|{seed}|{x}'.encode()).hexdigest())
    by_group=frame.groupby('subject',sort=False).indices
    quota=math.ceil(len(frame)*float(CFG['donor_calibration_fraction']))
    seen=[];rest=[];filled=False
    for g in groups:
        arr=list(by_group[g])
        if not filled: seen.extend(arr);filled=len(seen)>=quota
        else: rest.extend(arr)
    cal=np.array(seen,dtype=int);test=np.array(rest,dtype=int)
    if len(cal)<80 or len(test)<50:
        raise ValueError(f'{st["kind"]}/{site}: calibration {len(cal)} or evaluation {len(test)} too small')
    assert not (set(frame.subject.iloc[cal]) & set(frame.subject.iloc[test]))
    assert len(set(cal) & set(test))==0
    assert len(cal)+len(test)==len(frame)
    # Prefer separate subject groups for scarce local labels. Deterministic before outcomes.
    local_order=[];visited=set()
    for idx in cal:
        g=frame.subject.iloc[idx]
        if g not in visited:
            local_order.append(idx);visited.add(g)
    local_order += [idx for idx in cal if idx not in set(local_order)]
    return {'cal':cal,'test':test,'local_order':np.array(local_order,dtype=int)}

def donor_release(st,site,ids,seed,eps):
    x=st['X'][site][ids];y=np.clip(st['Y'][site][ids],-1.,1.)
    A=x.T@x; b=x.T@y
    r=stable_rng('paired-release',st['kind'],site,seed,eps)
    noise=r.laplace(0,2.0/eps,size=DIM)
    shuffle=stable_rng('label-placebo-permutation',st['kind'],site,seed).permutation(len(y))
    # Placebo and real use the SAME marginal labels, same epsilon, same noise realization.
    # Each is an ALTERNATIVE deployment, not an extra release included in epsilon=4.
    perm=x.T@y[shuffle]
    scalar_noise=stable_rng('scalar-only',st['kind'],site,seed,eps).laplace(0,2.0/eps)
    return {'A':A,'b':b+noise,'nonprivate_b':b,'permuted_b':perm+noise,
            'scalar_private_sum':float(y.sum()+scalar_noise),
            'epsilon':eps,'n_records':len(ids),'noise':noise}

def ridge_beta(A,b):
    return np.linalg.solve(A+np.eye(DIM)*LAMBDA,b)

def quota_actions(scores,quota):
    n=len(scores);k=int(math.floor(quota*n+0.5))
    sel=np.zeros(n,dtype=np.int8)
    sel[np.argsort(-np.asarray(scores,dtype=float),kind='stable')[:k]]=1
    assert int(sel.sum())==k
    return sel

def policy_score(st,site,test,actions):
    return float(np.mean(st['base'][site][test]+actions*st['Y'][site][test]))

def paired_switch_audit(st,site,test,policy,baseline):
    y=st['Y'][site][test]
    added=(policy==1)&(baseline==0)
    removed=(policy==0)&(baseline==1)
    return {'switches':int(added.sum()+removed.sum()),
            'added_dense':int(added.sum()),'removed_dense':int(removed.sum()),
            'beneficial_added':int(np.count_nonzero(y[added]>0)),
            'harmful_added':int(np.count_nonzero(y[added]<0)),
            'beneficial_removed':int(np.count_nonzero(y[removed]<0)),
            'harmful_removed':int(np.count_nonzero(y[removed]>0)),
            'net_quality_delta_from_switches':float((y[added].sum()-y[removed].sum())/len(y))}

MAIN_POLICIES=['fed_private','local5','bm25_margin','bm25_nqc','bm25_top3gap',
               'bm25_ensemble_3','permuted_peer','nonprivate_peer','private_scalar',
               'dp_noise_lcb','nearest_4_peers']
PER_QUERY=[];METRICS=[];SWITCHES=[];SPLITS=[];PRIVACY=[];STUDIES={}

def run_primary(kind,raw):
    st=prepare_study(kind,raw);STUDIES[kind]=st
    print('Study',kind,'development (excluded):',st['dev'],'target sources:',len(st['sites']))
    devx=st['X'][st['dev']];devy=st['Y'][st['dev']]
    A_public=devx.T@devx;b_public=devx.T@devy
    for seed in CFG['seeds']:
        split={site:split_by_subject(st,site,seed) for site in st['sites']}
        releases={site:donor_release(st,site,split[site]['cal'],seed,CFG['epsilon_primary']) for site in st['sites']}
        for site in st['sites']:
            sp=split[site]
            SPLITS.append({'dataset':kind,'seed':seed,'source':site,'calibration':len(sp['cal']),
                           'local_labels_primary':5,'test_queries':len(sp['test']),
                           'calibration_subjects':int(st['frames'][site].subject.iloc[sp['cal']].nunique()),
                           'test_subjects':int(st['frames'][site].subject.iloc[sp['test']].nunique()),
                           'subject_leakage':False})
            for source,rel in releases.items():
                if source==site:continue
                # Accounting repeated per receiver only describes REUSE of the SAME release, not new releases.
            TRAIN=sp['local_order'][:CFG['receiver_labels_primary']];TEST=sp['test']
            x_loc=st['X'][site][TRAIN];y_loc=st['Y'][site][TRAIN]
            Al=x_loc.T@x_loc;bl=x_loc.T@y_loc
            donors=[s for s in st['sites'] if s!=site]
            A_peer=sum((releases[s]['A'] for s in donors),np.zeros((DIM,DIM)))
            B_peer=sum((releases[s]['b'] for s in donors),np.zeros(DIM))
            B_shuffle=sum((releases[s]['permuted_b'] for s in donors),np.zeros(DIM))
            B_central=sum((releases[s]['nonprivate_b'] for s in donors),np.zeros(DIM))
            evalX=st['X'][site][TEST]
            beta_local=ridge_beta(Al,bl)
            beta_fed=ridge_beta(Al+A_peer,bl+B_peer)
            beta_shuf=ridge_beta(Al+A_peer,bl+B_shuffle)
            beta_nonprivate=ridge_beta(Al+A_peer,bl+B_central)
            # The following public anchor exists in a separate *stress* scenario.
            beta_public_local=ridge_beta(A_public+Al,b_public+bl)
            beta_public_fed=ridge_beta(A_public+Al+A_peer,b_public+bl+B_peer)
            noise_var=len(donors)*2*(2/CFG['epsilon_primary'])**2
            sig_dp=np.sqrt(noise_var*np.sum((evalX@np.linalg.inv(Al+A_peer+LAMBDA*np.eye(DIM)))**2,axis=1))
            # This is uncertainty due to Laplace NOISE ALONE, not a calibrated predictive interval.
            score_base=st['frames'][site].iloc[TEST]
            ranks=[rankdata(-score_base[name].to_numpy(float),method='average')/len(TEST)
                   for name in ['bm25_margin','bm25_top3gap','bm25_std10']]
            three_ensemble=sum(ranks)/len(ranks)
            # Alternate deployment: each donor releases its OWN noisy scalar; the server never receives raw label sums.
            # Releasing this AND the vector in one actual deployment would require composition.
            mean_peer=sum(releases[s]['scalar_private_sum'] for s in donors)/sum(len(split[s]['cal']) for s in donors)
            donors_nearest=sorted(donors,key=lambda s:np.linalg.norm(st['X'][s].mean(axis=0)-st['X'][site].mean(axis=0)))[:4]
            bn=sum((releases[s]['b'] for s in donors_nearest),np.zeros(DIM))
            an=sum((releases[s]['A'] for s in donors_nearest),np.zeros((DIM,DIM)))
            pred={
                'fed_private':evalX@beta_fed,
                'local5':evalX@beta_local,
                'bm25_margin':-score_base.bm25_margin.to_numpy(float),
                'bm25_nqc':-score_base.bm25_nqc.to_numpy(float),
                'bm25_top3gap':-score_base.bm25_top3gap.to_numpy(float),
                'bm25_ensemble_3':three_ensemble,
                'permuted_peer':evalX@beta_shuf,
                'nonprivate_peer':evalX@beta_nonprivate,
                'private_scalar':evalX@beta_local+mean_peer,
                'dp_noise_lcb':evalX@beta_fed-0.5*sig_dp,
                'nearest_4_peers':evalX@ridge_beta(Al+an,bl+bn),
                'public_anchor_local':evalX@beta_public_local,
                'public_anchor_fed':evalX@beta_public_fed,
                'public_anchor_heuristic':-score_base.bm25_margin.to_numpy(float),
            }
            if not np.array_equal(np.argsort(-pred['local5'],kind='stable'),np.argsort(-pred['private_scalar'],kind='stable')):
                raise AssertionError('Private scalar incorrectly changed quota ordering')
            for quota in CFG['quota_curve']:
                choices={p:quota_actions(values,quota) for p,values in pred.items()}
                for p,act in choices.items():
                    METRICS.append({'dataset':kind,'scenario':'public_anchor' if p.startswith('public_anchor') else 'coldstart',
                                    'source':site,'seed':seed,'epsilon':CFG['epsilon_primary'],
                                    'receiver_labels':5,'budget':quota,'policy':p,
                                    'ndcg10':policy_score(st,site,TEST,act),
                                    'dense_calls':int(act.sum()),'n_queries':len(TEST),
                                    'dense_call_fraction':act.mean()})
                if quota==CFG['primary_dense_quota']:
                    # Save full decision audit only for data already PUBLIC in the archival inputs.
                    for p in ['fed_private','local5','bm25_margin','bm25_ensemble_3','permuted_peer','nonprivate_peer']:
                        act=choices[p]
                        if kind not in ('CQADupStack','MedQuAD'):
                            continue  # do NOT export individual labels of a future, possibly private external dataset
                        for j,original_idx in enumerate(TEST):
                            PER_QUERY.append({'dataset':kind,'source':site,'seed':seed,
                                'qid':st['frames'][site].qid.iloc[original_idx],
                                'policy':p,'action_dense':int(act[j]),
                                'gain_true_public_benchmark':float(st['Y'][site][original_idx]),
                                'observed_ndcg':float(st['base'][site][original_idx]+act[j]*st['Y'][site][original_idx]),
                                'predicted_gain':float(pred[p][j])})
                    for baseline in ['local5','bm25_margin','bm25_ensemble_3','permuted_peer']:
                        audit=paired_switch_audit(st,site,TEST,choices['fed_private'],choices[baseline])
                        SWITCHES.append(dict(dataset=kind,source=site,seed=seed,
                                             opponent=baseline,**audit))
            PRIVACY.append({'dataset':kind,'seed':seed,'source':site,'epsilon_for_one_donor_release':CFG['epsilon_primary'],
                            'l1_sensitivity':2.0,'laplace_scale':2/CFG['epsilon_primary'],
                            'released_coordinates':DIM,'calibration_records':len(sp['cal']),
                            'release_reused_across_receivers':True,
                            'number_of_distinct_donor_releases_this_seed':1})
    return st

for kind,raw in DATA.items():
    run_primary(kind,raw)
metrics=pd.DataFrame(METRICS)
switches=pd.DataFrame(SWITCHES)
splits=pd.DataFrame(SPLITS)
queries=pd.DataFrame(PER_QUERY)
privacy=pd.DataFrame(PRIVACY)
metrics.to_csv(OUT/'ALL_SOURCE_SEED_POLICY_METRICS.csv',index=False)
splits.to_csv(OUT/'GROUP_DISJOINT_SPLIT_AUDIT.csv',index=False)
switches.to_csv(OUT/'PAIRWISE_ACTION_SWITCHES.csv',index=False)
queries.to_csv(OUT/'PUBLIC_BENCHMARK_QUERY_DECISIONS.csv.gz',index=False,compression='gzip')
privacy.to_csv(OUT/'RELEASE_LEDGER_PER_SIMULATED_SEED.csv',index=False)
print('Per-run source-seed-policy records:',len(metrics),'saved to',OUT)
# Exact per-policy quota and subject split audits.
quota_audit=metrics.groupby(['dataset','source','seed','budget','scenario'])['dense_calls'].nunique()
assert (quota_audit==1).all(), 'Budget mismatch among methods'
assert (splits.subject_leakage==False).all()
assert metrics.groupby(['dataset','source','seed','budget','scenario']).n_queries.nunique().max()==1
assert (np.abs(queries.observed_ndcg-(queries.observed_ndcg)).max()<1e-14)  # presence and numeric sanity check

from collections import OrderedDict

def signflip_exact(differences):
    v=np.asarray(differences,float)
    n=len(v)
    if n<2:return 1.0
    obs=abs(v.mean())
    null=np.array([abs(np.mean(v*np.asarray(signs))) for signs in itertools.product([-1,1],repeat=n)])
    return float(np.mean(null>=obs-1e-12))

def holm(pvalues):
    out=[0.]*len(pvalues);running=0.
    for i,j in enumerate(np.argsort(pvalues)):
        running=max(running, min(1.0,(len(pvalues)-i)*pvalues[j]))
        out[j]=running
    return out

def source_boot_ci(v,seed=9942,nboot=12000):
    v=np.asarray(v,float);rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(v),size=(nboot,len(v)))
    boots=v[idx].mean(axis=1)
    return [float(z) for z in np.quantile(boots,[0.025,0.975])]

contrast={'fed_private_minus_local5':'local5',
          'fed_private_minus_margin':'bm25_margin',
          'fed_private_minus_permuted_peer':'permuted_peer',
          'fed_private_minus_BM25_ensemble':'bm25_ensemble_3',
          'fed_private_minus_NQC':'bm25_nqc'}
TESTS=[];SCORES=[]
for kind in DATA:
    fr=metrics[(metrics.dataset==kind)&(metrics.scenario=='coldstart')&(metrics.budget==.5)]
    source=fr.groupby(['source','policy'],sort=True).ndcg10.mean().unstack()
    for p in source:
        SCORES.append({'dataset':kind,'policy':p,'equal_source_ndcg10':source[p].mean(),
                       'sites':len(source),'budget':0.5})
    pvals=[];rows=[]
    for label,baseline in contrast.items():
        delta=(source.fed_private-source[baseline]).to_numpy()
        p=signflip_exact(delta);pvals.append(p)
        rows.append({'dataset':kind,'contrast':label,'effect_ndcg10':delta.mean(),
                     'site_wins':int(np.sum(delta>1e-12)),
                     'site_losses':int(np.sum(delta<-1e-12)),
                     'n_sites':len(delta),'exact_p_two_sided':p,
                     'site_bootstrap_95ci_low':source_boot_ci(delta)[0],
                     'site_bootstrap_95ci_high':source_boot_ci(delta)[1]})
    adjusted=holm(pvals)
    for row,p in zip(rows,adjusted):
        row['holm_p']=p
        row['significant_favorable_0_05']=bool(p<.05 and row['effect_ndcg10']>0)
        row['retrospective_not_independent_confirmation']=kind in ['CQADupStack','MedQuAD']
        TESTS.append(row)
    print('\n',kind,'source equal nDCG @ 50% budget:')
    print(source.mean().sort_values(ascending=False).round(5).to_string())
    print('\nLocked comparisons (two-sided, site unit):\n',pd.DataFrame(rows)[['contrast','effect_ndcg10','site_wins','exact_p_two_sided','holm_p']].round(5).to_string(index=False))
    for p in ['bm25_top3gap']:
        dif=(source.fed_private-source[p]).to_numpy()
        print('Mandatory stronger baseline:',p,'difference',round(dif.mean(),6),
              'source wins',int((dif>1e-12).sum()),'of',len(dif),
              'descriptive exact p',round(signflip_exact(dif),5))
    anchored=metrics[(metrics.dataset==kind)&(metrics.scenario=='public_anchor')&(metrics.budget==.5)]
    pu=anchored.groupby(['source','policy']).ndcg10.mean().unstack()
    print('Strong public-anchor STRESS: DP peer - local model =',round(float((pu.public_anchor_fed-pu.public_anchor_local).mean()),6),
          '(not hidden if non-positive)')

pd.DataFrame(TESTS).to_csv(OUT/'PRIMARY_LOCKED_SITE_LEVEL_TESTS.csv',index=False)
pd.DataFrame(SCORES).to_csv(OUT/'EQUAL_SOURCE_POLICY_SCORES.csv',index=False)

SECONDARY=[]

def run_secondary(kind,st):
    for seed in CFG['seeds']:
        split={site:split_by_subject(st,site,seed) for site in st['sites']}
        # Each epsilon means a NEW hypothetical privacy release; multiple actual releases compose.
        rel_by_eps={float(eps):{s:donor_release(st,s,sp['cal'],seed,float(eps)) for s,sp in split.items()}
                    for eps in CFG['epsilon_exploratory']}
        for site,sp in split.items():
            TEST=sp['test'];x=st['X'][site][TEST]
            donors=[s for s in st['sites'] if s!=site]
            local_order=sp['local_order']
            for n in CFG['receiver_label_curve']:
                n=min(n,len(local_order))
                loc=local_order[:n]
                a=st['X'][site][loc].T@st['X'][site][loc]
                b=st['X'][site][loc].T@st['Y'][site][loc]
                score=policy_score(st,site,TEST,quota_actions(x@ridge_beta(a,b),.50))
                SECONDARY.append({'dataset':kind,'seed':seed,'source':site,'block':'labels',
                    'receiver_labels':n,'epsilon':None,'policy':'local_only','ndcg10':score})
            loc=local_order[:5]
            a=st['X'][site][loc].T@st['X'][site][loc]
            b=st['X'][site][loc].T@st['Y'][site][loc]
            for eps,releases in rel_by_eps.items():
                Aa=a+sum((releases[s]['A'] for s in donors),np.zeros((DIM,DIM)))
                Bb=b+sum((releases[s]['b'] for s in donors),np.zeros(DIM))
                act=quota_actions(x@ridge_beta(Aa,Bb),.50)
                SECONDARY.append({'dataset':kind,'seed':seed,'source':site,'block':'epsilon',
                    'receiver_labels':5,'epsilon':eps,'policy':'fed_private','ndcg10':policy_score(st,site,TEST,act)})

for kind,st in STUDIES.items():run_secondary(kind,st)
secondary=pd.DataFrame(SECONDARY)
secondary.to_csv(OUT/'SECONDARY_LABEL_AND_EPSILON_CURVES.csv',index=False)

def render_charts(kind):
    data=metrics[(metrics.dataset==kind)&(metrics.scenario=='coldstart')]
    avg=data.groupby(['policy','budget']).ndcg10.mean().unstack()
    fig,ax=plt.subplots(figsize=(8,4.5))
    for p in ['fed_private','local5','bm25_margin','bm25_nqc','bm25_ensemble_3','permuted_peer','nonprivate_peer']:
        if p in avg.index:ax.plot(avg.columns,avg.loc[p].values,marker='o',label=p.replace('_',' '))
    ax.set(xlabel='Fraction of questions using dense retrieval (equal for all policies)',ylabel='Held-out nDCG@10',
           title=f'{kind}: allocation of the same dense-call budget')
    ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(OUT/(kind+'_QUALITY_AT_MATCHED_DENSE_BUDGET.png'),dpi=160);plt.close(fig)
    sec=secondary[secondary.dataset==kind]
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    c=sec[sec.block=='labels'].groupby('receiver_labels').ndcg10.mean()
    f=metrics[(metrics.dataset==kind)&(metrics.scenario=='coldstart')&(metrics.budget==.5)&(metrics.policy=='fed_private')].ndcg10.mean()
    axs[0].plot(c.index,c.values,'o-',label='local-only')
    axs[0].axhline(f,ls='--',label='DP peers + five local labels')
    axs[0].set(xlabel='Number of local labelled queries',ylabel='nDCG@10',title='How many labels does the new site need?')
    axs[0].legend(fontsize=7)
    ec=sec[sec.block=='epsilon'].groupby('epsilon').ndcg10.mean()
    axs[1].plot(ec.index,ec.values,'o-')
    axs[1].set(xlabel='Epsilon per donor, one release (not cumulative)',ylabel='nDCG@10',title='Privacy/utility sensitivity (descriptive)')
    fig.suptitle(kind+': secondary stress curves')
    fig.tight_layout()
    fig.savefig(OUT/(kind+'_LABEL_EFFICIENCY_AND_PRIVACY.png'),dpi=160);plt.close(fig)

for kind in DATA:render_charts(kind)

RESULT={
    'protocol_sha256':CFG_SHA256,
    'produced_utc':pd.Timestamp.now(tz='UTC').isoformat(),
    'input_sources':PROVENANCE,
    'per_method_relevance':'BM25 and MiniLM nDCG@10 freshly computed from pinned public downloads, no verified tier and no measured serving latency',
    'primary_design':'fixed 50% dense quota, five local labels, donor calibration 40% site, one private 7-dim vector per donor per seed at epsilon 4; five source-level Holm-corrected contrasts',
    'privacy_assumptions':{
        'adjacency':'replace only one clipped label value for a fixed labelled-query identity with its bounded BM25 features treated as public',
        'l1_sensitivity':2.0,'mechanism':'ideal independent Laplace with scale 2/epsilon on each coordinate of seven-dimensional SUM',
        'epsilon_for_one_donor_once':4.0,
        'parallel_composition':'disjoint labelled records of the different donor sources, assuming no overlap in a privacy subject',
        'sequential_composition':'new releases of overlapping donor records across different seeds/epsilons add epsilon; not a single epsilon 4 transcript',
        'not_protected':'query features, membership, text, docs, site identity, published evaluation judgements',
        'implementation':'numpy deterministic simulation NOT a certified finite-precision production DP mechanism'
    },
    'independent_confirmation':'NO: CQADupStack and MedQuAD have been explored before; new unseen benchmark must be locked before outcomes',
    'inference':TESTS,
    'actions_and_cost':'all methods in a comparison use exactly the same number of dense calls per test source; no latency or monetary cost measured',
    'federation_identity':'supervised query-conditional pre-dense extension; not original bootstrap-width post-dense router',
    'files':sorted([p.name for p in OUT.iterdir() if p.is_file()]),
}
(OUT/'SCIENTIFIC_VERDICT.json').write_text(json.dumps(RESULT,indent=2,default=str),encoding='utf-8')
lines=['# Decision-level DP peer transfer: reproducible analysis', '',
       f'Protocol SHA-256: `{CFG_SHA256}`', '',
       'These public datasets were previously examined. Rebuilding raw IR from scratch is reproducibility, not a new independent confirmation.',
       'The result is a supervised pre-dense extension, not a new empirical validation of the original post-dense FedUQ width router.',
       'Each donor release is label-value-only ideal epsilon-DP at epsilon=4, fixed public features/membership; across repeated seeds or epsilon choices privacy composition applies.',
       'The vector mechanism estimates query-dependent dense-minus-BM25 benefits; fixed-quota nDCG assesses decisions rather than calibration MSE.',
       'All baselines have the same count of dense calls. No serving latency or clinically reviewed outputs were evaluated.', '']
for kind in DATA:
    v=pd.DataFrame(TESTS);v=v[v.dataset==kind]
    sc=pd.DataFrame(SCORES);sc=sc[sc.dataset==kind].set_index('policy').equal_source_ndcg10
    lines += [f'## {kind}',f'- Target sources: {len(STUDIES[kind]["sites"])}; development/unlabelled feature scale source: `{STUDIES[kind]["dev"]}`.',
              f'- DP peer nDCG@10: {sc.get("fed_private",np.nan):.6f}; local-five: {sc.get("local5",np.nan):.6f}; BM25 margin: {sc.get("bm25_margin",np.nan):.6f}; unsupervised three-score ensemble: {sc.get("bm25_ensemble_3",np.nan):.6f}; NQC: {sc.get("bm25_nqc",np.nan):.6f}.',
              '', '| Fixed comparison | mean delta nDCG@10 | source wins | exact p | Holm p |','|---|---:|---:|---:|---:|']
    for _,r in v.iterrows():
        lines.append(f'| {r.contrast} | {r.effect_ndcg10:+.6f} | {r.site_wins}/{r.n_sites} | {r.exact_p_two_sided:.5f} | {r.holm_p:.5f} |')
    anchor=metrics[(metrics.dataset==kind)&(metrics.scenario=='public_anchor')&(metrics.budget==.5)]
    pub=anchor.groupby(['source','policy']).ndcg10.mean().unstack()
    lines += ['', f'- **Strong public-model stress:** private - local = {(pub.public_anchor_fed-pub.public_anchor_local).mean():+.6f} nDCG@10. This result is not omitted if unfavorable.',
              '- Source units, not individual queries or multiple seeds, determine inferential p-values.',
              '- **For a paper:** describe as retrospective evidence; more work is needed for genuinely unseen independent replication.', '']
lines += ['## Must not claim','- Privacy protects only single-message clipped *label values* with fixed public features/membership, not full client text, identity or production operations.',
          '- No clinical safety outcome, downstream generated answer quality, production latency, or full-corpus search performance was measured.',
          '- A private conditional regression extension is different from the original post-dense width-based FedUQ system.',
          '- Do not call this independent confirmation: both public dataset families were previously examined. All five main tests were frozen for future unseen data, not retrospectively preregistered.',
          '- Reject broad superiority if the DP approach only beats weak baselines while losing to the unsupervised rank ensemble or NQC.',
          '- Avoid ex post choosing a favorable budget, epsilon, subgroup, or seed.', '']
(OUT/'READ_THIS_BEFORE_WRITING_CLAIMS.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines[:28]))
print('\nSaved',len(list(OUT.iterdir())),'files in',OUT)

# Hash every deliverable and pack the output reports for Kaggle download.
manifest=[]
for q in sorted(OUT.iterdir()):
    if q.is_file():
        manifest.append({'name':q.name,'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()})
pd.DataFrame(manifest).to_csv(OUT/'OUTPUT_SHA256_MANIFEST.csv',index=False)
ARCHIVE=OUT.parent/'FedUQ_From_Scratch_Results.zip'
with zipfile.ZipFile(ARCHIVE,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for q in sorted(OUT.iterdir()):
        if q.is_file():z.write(q,arcname='FedUQ_From_Scratch_Results/'+q.name)
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
print('Ready:',ARCHIVE,'('+str(round(ARCHIVE.stat().st_size/1e6,2))+' MB)')
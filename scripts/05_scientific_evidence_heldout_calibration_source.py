# Reproducible source mirror. For Kaggle use the self-contained notebook.
# Requires rank_bm25 and sentence_transformers installed; Internet to obtain pinned data.
# 1 config_helpers
import os, io, re, sys, math, json, tarfile, hashlib, html, secrets, time, zipfile, platform
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch

# All settings are defined before downloading the held-out test data.
C = {
    'study':'QASPER independent-dataset replication of pre-dense FedUQ supervised peer calibration',
    'method':'F15 fixed public-ridge + local residual bins + DP donor residual bins',
    'does_not_replicate':'original post-dense bootstrap-width RRF-label FedUQ controller',
    'dataset':'QASPER v0.3, official train/dev and untouched test split',
    'url_train_dev':'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz',
    'sha_train_dev':'a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a',
    'url_test':'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz',
    'sha_test':'72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72',
    'model':'sentence-transformers/all-MiniLM-L6-v2',
    'model_revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
    'encoder_max_seq_length':256,
    'min_paper_passages':6,
    'min_train_queries':250,
    'min_test_queries':150,
    'min_test_papers':85,
    'clients':8,
    'peer_labels':20,
    'onboarding_unlabeled':12,
    'min_remaining_eval_queries_per_client':25,
    'local_labels':[1,5],
    'primary_labels':1,
    'epsilon_per_release':4.0,
    'seeds':[17,23,41,59,83],
    'dense_budget':0.5,
    'topk':10,
    'bin_boundaries':[0.,0.035,0.10,1.001],
    'public_ridge_alpha':20.,
    'local_ridge_alpha':10.,
    'local_bin_shrinkage':8.,
    'peer_shrinkage':12.,
    'shift_gate_temperature':2.5,
    'noise_z':1.96,
    'anchored_alpha_frozen_from_prior_F15':0.0,
    'bootstrap_papers':6000,
    'permutation_signs':25000,
    'split_rule':'papers hashed to eight fixed pseudoclients; paper-disjoint calibration/onboarding/test per seed',
    'primary_contrasts':['DP aligned vs local bin no peers','DP aligned vs DP donor bin-permuted placebo'],
    'unit_of_inference':'eight paper-hash pseudoclient receiver groups; seed averages first; paper sensitivity separately',
    'scope':'one public dataset; published evidence annotations only, no new human assessment',
    'privacy':'ideal Laplace mechanism for noisy counts and clipped sums; NOT a whole-system DP claim',
}
# Prevent accidental post-hoc choice or changes through environment variables.
assert C['local_labels']==[1,5] and C['epsilon_per_release']==4.0
assert C['anchored_alpha_frozen_from_prior_F15']==0.0
assert C['seeds']==[17,23,41,59,83]
OUTPUT = Path('/kaggle/working' if Path('/kaggle/working').exists() else '/mnt/data') / 'FedUQ_QASPER_INDEPENDENT_REPLICATION_RESULTS'
OUTPUT.mkdir(parents=True,exist_ok=True)
CACHE=OUTPUT/'cache'; CACHE.mkdir(exist_ok=True)
def write_json(path, data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
def stable_hash(v): return hashlib.sha256(str(v).encode('utf-8')).hexdigest()
def stable_rng(seed,key): return np.random.default_rng(int(seed)+int(stable_hash(key)[:8],16))
def file_hash(path):
    s=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):s.update(b)
    return s.hexdigest()
def normalize_text(v):
    v=html.unescape(str(v or ''))
    return ' '.join(re.sub(r'\s+',' ',v).split()).strip().casefold()
def tokenize(text): return re.findall(r'[a-z0-9]+',str(text).lower())[:600]
def halfup(n,b): return int(math.floor(n*float(b)+0.5))
def take_budget(qids,score,b):
    n=len(qids);k=halfup(n,b);x=np.asarray(score,dtype=float)
    if len(x)!=n or not np.isfinite(x).all():raise RuntimeError('Bad budget input')
    idx=np.lexsort((np.asarray(qids).astype(str),-x))
    ans=np.zeros(n,dtype=bool);ans[idx[:k]]=True
    assert int(ans.sum())==k
    return ans
for N in range(1,24):
    assert take_budget([f'q{i}' for i in range(N)],np.ones(N),.5).sum()==halfup(N,.5)
assert halfup(5,.5)==3
# Freeze protocol, including retrieval and privacy settings, before touching the new test archive.
write_json(OUTPUT/'FROZEN_PROTOCOL.json',C)
print('Protocol fixed. No human annotation. Independent dataset: QASPER. One-label primary, epsilon=4.')


# 2 qasper_loader
# Strict official QASPER v0.3 loader. No fuzzy retrieval-label fabrication.
def stream_download(url,path,expected_sha,max_mb=60):
    path=Path(path)
    if path.exists() and file_hash(path)==expected_sha:return path
    partial=path.with_name(path.name+'.partial')
    nbytes=0
    try:
        with requests.get(url,headers={'User-Agent':'QASPER-FedUQ-replication/1.0'},stream=True,timeout=(25,180)) as response:
            response.raise_for_status()
            with open(partial,'wb') as fp:
                for block in response.iter_content(chunk_size=1<<20):
                    if not block:continue
                    nbytes+=len(block)
                    if nbytes>max_mb*1024**2:raise RuntimeError('Unexpected data archive size')
                    fp.write(block)
        if file_hash(partial)!=expected_sha:raise RuntimeError('Official archive SHA256 mismatch; do not continue')
        partial.replace(path)
    finally:
        if partial.exists():partial.unlink()
    return path

def read_official_split(archive,split):
    target={'train':'qasper-train-v0.3.json','validation':'qasper-dev-v0.3.json','test':'qasper-test-v0.3.json'}[split]
    with tarfile.open(archive,'r:gz') as t:
        matches=[m for m in t.getmembers() if m.isfile() and m.name.split('/')[-1]==target]
        if len(matches)!=1:raise RuntimeError(f'Expected one {target} in {archive}; found {len(matches)}')
        if matches[0].size>75*1024**2:raise RuntimeError('Unexpected uncompressed JSON size')
        raw=t.extractfile(matches[0]).read()
    data=json.loads(raw)
    if not isinstance(data,dict) or len(data)<80:raise RuntimeError(f'Invalid official {split} paper dictionary')
    return data

def paragraphs_for_paper(rec):
    v=rec.get('full_text',[])
    # Official JSON stores a list of sections; handle the HF columnar encoding too for compatibility.
    if isinstance(v,dict):
        sections=[{'section_name':n,'paragraphs':p} for n,p in zip(v.get('section_name',[]),v.get('paragraphs',[]))]
    elif isinstance(v,list):sections=v
    else:raise RuntimeError('Unknown full_text schema: '+str(type(v)))
    paragraphs=[];seen=set()
    for section in sections:
        if not isinstance(section,dict):continue
        for paragraph in section.get('paragraphs',[]):
            text=' '.join(str(paragraph).split());key=normalize_text(text)
            if len(key)<35 or key in seen:continue
            seen.add(key);paragraphs.append(text)
    return paragraphs

def qasper_to_examples(data,split):
    docs={};questions=[];skips=Counter()
    for paper_id,rec in sorted(data.items()):
        paragraphs=paragraphs_for_paper(rec)
        if len(paragraphs)<C['min_paper_passages']:
            skips['too_few_passages_papers']+=1;continue
        lookup={normalize_text(x):j for j,x in enumerate(paragraphs)}
        docs[str(paper_id)]=paragraphs
        qas=rec.get('qas',[])
        if isinstance(qas,dict):
            # Hugging Face Sequence-of-structures representation. Official QASPER raw should be list.
            keys=list(qas);qas=[dict(zip(keys,vals)) for vals in zip(*(qas[k] for k in keys))]
        for qno,q in enumerate(qas):
            prompt=' '.join(str(q.get('question','')).split())
            if len(prompt)<8:skips['short_question']+=1;continue
            evidences=[]
            for annot in (q.get('answers',[]) or []):
                if not isinstance(annot,dict):continue
                ans=annot.get('answer',annot)
                if not isinstance(ans,dict) or bool(ans.get('unanswerable',False)):continue
                for evidence in ans.get('evidence',[]) or []:
                    if not isinstance(evidence,str):continue
                    key=normalize_text(evidence)
                    if key and not key.startswith('float selected'):
                        evidences.append(key)
            if not evidences:
                skips['no_text_evidence']+=1;continue
            gold=set();missing=0;mapping='exact'
            for evidence in dict.fromkeys(evidences):
                ids=[]
                if evidence in lookup: ids=[lookup[evidence]]
                else:
                    # Accept only near-entire paragraph matches; never infer labels from BM25 or model scores.
                    ids=[j for j,txt in enumerate(paragraphs)
                         if len(evidence)>=60 and (evidence in normalize_text(txt) or normalize_text(txt) in evidence)
                         and min(len(evidence),len(normalize_text(txt)))/max(len(evidence),len(normalize_text(txt)))>=0.90]
                    if ids:mapping='strict_containment'
                if not ids:missing+=1
                gold.update(ids)
            # To avoid presenting incomplete gold as exhaustive, skip partially/unmatched evidence.
            if missing>0:
                skips['partially_unmatched_evidence_question']+=1;continue
            if not gold:
                skips['no_mapped_evidence_question']+=1;continue
            qid=str(q.get('question_id') or f'{paper_id}-{qno}')
            questions.append({'qid':f'{split}/{paper_id}/{qid}', 'paper_id':str(paper_id),
                 'question':prompt,'gold':sorted(gold),'mapping':mapping})
    result={'papers':len(docs),'retained_queries':len(questions),'excluded_reasons':dict(skips),
            'papers_with_questions':len(set(x['paper_id'] for x in questions)),
            'matched_via_containment':sum(x['mapping']=='strict_containment' for x in questions)}
    return docs,questions,result

# Only official train/validation archives are downloaded first.
train_archive=stream_download(C['url_train_dev'],CACHE/'qasper-train-dev-v0.3.tgz',C['sha_train_dev'])
raw_train=read_official_split(train_archive,'train')
raw_dev=read_official_split(train_archive,'validation')
train_docs,train_questions,train_parse=qasper_to_examples(raw_train,'train')
dev_docs,dev_questions,dev_parse=qasper_to_examples(raw_dev,'validation')
assert len(train_questions)>=C['min_train_queries'], 'No viable independent published training labels; stop'
assert not (set(train_docs)&set(dev_docs)), 'Official train/development paper overlap'
write_json(OUTPUT/'TRAIN_DEV_MAPPING_COUNTS.json',{'train':train_parse,'validation':dev_parse})
print('Official QASPER train/dev loaded:',train_parse,'; validation:',dev_parse)


# 3 retrieval_public_train
# Same 6 BM25-only pre-dense features, same all-MiniLM encoder and top-10 endpoint as F15.
FEATURES=['bm25_top1','bm25_margin','bm25_std10','bm25_nqc','query_length','bm25_top3gap']
def stable_top(arr,k):
    x=np.asarray(arr,dtype=float)
    if len(x)<1 or not np.isfinite(x).all():raise RuntimeError('Invalid retrieval score array')
    idx=np.argpartition(-x,min(k,len(x))-1)[:min(k,len(x))]
    return np.asarray(sorted((int(j) for j in idx),key=lambda j:(-float(x[j]),j)),dtype=np.int32)

def multi_ndcg(top,gold,k=10):
    r=set(gold)
    dcg=sum(1.0/math.log2(pos+2) for pos,di in enumerate(top[:k]) if int(di) in r)
    idcg=sum(1.0/math.log2(pos+2) for pos in range(min(len(r),k)))
    return float(dcg/idcg) if idcg>0 else 0.0

def f15_pre_dense(top,scores,question):
    x=np.asarray(scores[top[:10]],dtype=float)
    s1=float(x[0]);s2=float(x[1]) if len(x)>1 else 0.0
    sd=float(np.std(x));m=float(max(0,s1-s2))
    return {'bm25_top1':s1,'bm25_margin':m/(abs(s1)+1),
        'bm25_std10':sd,'bm25_nqc':sd/(abs(float(np.mean(x)))+0.001),
        'query_length':len(tokenize(question)),
        'bm25_top3gap':float(max(0,s1-x[min(2,len(x)-1)]))/(abs(s1)+1)}

ENCODER=None
def get_encoder():
    global ENCODER
    if ENCODER is None:
        ENCODER=SentenceTransformer(C['model'],revision=C['model_revision'],
            device='cuda' if torch.cuda.is_available() else 'cpu')
        ENCODER.max_seq_length=C['encoder_max_seq_length']
    return ENCODER

def retrieve_split(docs,questions,split):
    cache=CACHE/f'{split}_PUBLIC_COUNTERFACTUALS.csv.gz'
    if cache.exists():
        d=pd.read_csv(cache)
        required={'paper_id','qid','bm25_ndcg10','dense_ndcg10','gain'}|set(FEATURES)
        if len(d)>0 and required.issubset(d.columns):
            print('Loading cached',split,'query outcomes:',len(d));return d
    start=time.perf_counter()
    eligible=set(q['paper_id'] for q in questions)
    sorted_papers=sorted(eligible)
    doc_strings=[];paper_slice={}
    for paper in sorted_papers:
        par=docs[paper];beg=len(doc_strings);doc_strings.extend(par);paper_slice[paper]=(beg,len(doc_strings))
    print(f'Encoding {split} passages:',len(doc_strings),'questions:',len(questions),'GPU:',torch.cuda.is_available())
    encoder=get_encoder()
    doc_vec=encoder.encode(doc_strings,batch_size=64,normalize_embeddings=True,
                           convert_to_numpy=True,show_progress_bar=True)
    query_vec=encoder.encode([q['question'] for q in questions],batch_size=64,
                            normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
    bms={paper:BM25Okapi([tokenize(s) for s in docs[paper]]) for paper in sorted_papers}
    rows=[]
    for qi,q in enumerate(questions):
        paper=q['paper_id'];a,b=paper_slice[paper]
        bs=np.asarray(bms[paper].get_scores(tokenize(q['question'])),dtype=float)
        sim=np.asarray(doc_vec[a:b]@query_vec[qi],dtype=float)
        if len(bs)!=len(sim):raise RuntimeError('BM25/dense index alignment failed')
        if not np.isfinite(bs).all() or not np.isfinite(sim).all():
            raise RuntimeError('Nonfinite retrieval score: '+paper)
        bt=stable_top(bs,10);dt=stable_top(sim,10)
        bm=multi_ndcg(bt,q['gold']);de=multi_ndcg(dt,q['gold'])
        rows.append({'qid':q['qid'],'paper_id':paper,'client':int(stable_hash('paper-client-v1|'+paper)[:8],16)%C['clients'],
            'question':q['question'],'n_paper_passages':len(bs),
            'n_gold_evidence':len(q['gold']), 'evidence_mapping':q['mapping'],
            'bm25_ndcg10':bm,'dense_ndcg10':de,'gain':de-bm,
            **f15_pre_dense(bt,bs,q['question'])})
    d=pd.DataFrame(rows)
    assert d.qid.is_unique
    assert np.allclose(d.gain,d.dense_ndcg10-d.bm25_ndcg10,atol=1e-11,rtol=0)
    assert all(not f.startswith('dense') for f in FEATURES)
    assert d[FEATURES].apply(np.isfinite).all().all()
    d.to_csv(cache,index=False,compression='gzip')
    print(f'{split} retrieval complete: {len(d)} labeled queries, {len(sorted_papers)} papers,',
          'elapsed minutes',round((time.perf_counter()-start)/60,2))
    return d

TRAIN=retrieve_split(train_docs,train_questions,'train')
if len(TRAIN)<C['min_train_queries']:raise RuntimeError('Train gold-mapped sample too small')
PUBLIC_MODEL=make_pipeline(StandardScaler(),Ridge(alpha=C['public_ridge_alpha']))
PUBLIC_MODEL.fit(TRAIN[FEATURES].to_numpy(dtype=float),TRAIN.gain.to_numpy(dtype=float))
modeldata={'features':FEATURES,'ridge_alpha':C['public_ridge_alpha'],
   'scaler_mean':PUBLIC_MODEL.named_steps['standardscaler'].mean_.tolist(),
   'scaler_scale':PUBLIC_MODEL.named_steps['standardscaler'].scale_.tolist(),
   'ridge_coef':PUBLIC_MODEL.named_steps['ridge'].coef_.tolist(),
   'ridge_intercept':float(PUBLIC_MODEL.named_steps['ridge'].intercept_),
   'train_questions':len(TRAIN),'train_papers':int(TRAIN.paper_id.nunique()),
   'trained_on':'QASPER official train ONLY; method/hyperparameters fixed from earlier MedQuAD experiments',
   'trained_before_test_archive_download':True}
write_json(OUTPUT/'FROZEN_PUBLIC_MODEL.json',modeldata)
write_json(OUTPUT/'FROZEN_POLICY_CHOICE.json',{
   'policy_alpha':C['anchored_alpha_frozen_from_prior_F15'],
   'source':'prior F15 development selected alpha=0; NEVER tuned on QASPER',
   'primary_endpoint':'one-local-label gain MSE; routing only secondary descriptive',
   'test_split_not_read':True})
LOCK_ID=file_hash(OUTPUT/'FROZEN_PROTOCOL.json')+'|'+file_hash(OUTPUT/'FROZEN_PUBLIC_MODEL.json')
write_json(OUTPUT/'FREEZE_BEFORE_TEST.json',{
   'protocol_sha256':file_hash(OUTPUT/'FROZEN_PROTOCOL.json'),
   'public_model_sha256':file_hash(OUTPUT/'FROZEN_PUBLIC_MODEL.json'),
   'locked_before_reading_test':True,'train_source_archive_sha256':file_hash(train_archive),
   'test_source_loaded':False,
   'utc_time':datetime.now(timezone.utc).isoformat()})
print('FROZEN public ridge, 6 features, bins, donor protocol, eps=4, alpha=0 BEFORE TEST DOWNLOAD.')


# 4 load_untouched_test
# Held-out official test is accessed only after model and protocol freeze files exist.
assert (OUTPUT/'FREEZE_BEFORE_TEST.json').exists()
assert file_hash(OUTPUT/'FROZEN_PROTOCOL.json')==json.loads((OUTPUT/'FREEZE_BEFORE_TEST.json').read_text())['protocol_sha256']
assert file_hash(OUTPUT/'FROZEN_PUBLIC_MODEL.json')==json.loads((OUTPUT/'FREEZE_BEFORE_TEST.json').read_text())['public_model_sha256']
test_archive=stream_download(C['url_test'],CACHE/'qasper-test-and-evaluator-v0.3.tgz',C['sha_test'])
raw_test=read_official_split(test_archive,'test')
TEST_DOCS,TEST_QUESTIONS,test_parse=qasper_to_examples(raw_test,'test')
assert not (set(raw_train)&set(raw_test)) and not (set(raw_dev)&set(raw_test)), 'Test paper contamination'
write_json(OUTPUT/'HELDOUT_EVIDENCE_MAPPING_COUNTS.json',test_parse)
if len(TEST_QUESTIONS)<C['min_test_queries'] or test_parse['papers_with_questions']<C['min_test_papers']:
    raise RuntimeError('Insufficient exact/strict-matched official evidence labels. STOP; do not use inferred labels. '+repr(test_parse))
TEST=retrieve_split(TEST_DOCS,TEST_QUESTIONS,'official_test')
assert TEST.qid.is_unique and set(TEST.qid).isdisjoint(set(TRAIN.qid))
assert not set(TEST.paper_id).intersection(set(TRAIN.paper_id))
print('Held-out test prepared:',len(TEST),'queries across',TEST.paper_id.nunique(),'papers; match counts:',test_parse)


# 5 dp_and_client_partitions
# Paper-disjoint simulated receiver/donor roles. Client IDs are hashed research-paper
# partitions; they are NOT organizations, clinics, publishers, or independent sources.
SITES=list(range(C['clients']))
def partition_test(test,seed):
    out={}
    for site in SITES:
        frame=test[test.client==site].copy()
        ids=np.array(sorted(frame.paper_id.unique()),dtype=object)
        stable_rng(seed,'calibration-papers|'+str(site)).shuffle(ids)
        calpapers=[];n=0
        for paper in ids:
            size=int((frame.paper_id==paper).sum())
            if len(frame)-n-size<C['min_remaining_eval_queries_per_client']+C['onboarding_unlabeled']:continue
            calpapers.append(paper);n+=size
            if n>=C['peer_labels']:break
        pool=frame[frame.paper_id.isin(calpapers)].copy()
        rest=frame[~frame.paper_id.isin(calpapers)].copy()
        ons=np.array(sorted(rest.paper_id.unique()),dtype=object)
        stable_rng(seed,'unlabeled-papers|'+str(site)).shuffle(ons)
        onpapers=[];n=0
        for paper in ons:
            size=int((rest.paper_id==paper).sum())
            if len(rest)-n-size<C['min_remaining_eval_queries_per_client']:continue
            onpapers.append(paper);n+=size
            if n>=C['onboarding_unlabeled']:break
        onpool=rest[rest.paper_id.isin(onpapers)].copy()
        testframe=rest[~rest.paper_id.isin(onpapers)].sort_values('qid').reset_index(drop=True)
        pool=pool.assign(h=pool.qid.map(lambda q:stable_hash(f'F16-labels|{site}|{seed}|{q}'))).sort_values('h')
        onpool=onpool.assign(h=onpool.qid.map(lambda q:stable_hash(f'F16-onboarding|{site}|{seed}|{q}'))).sort_values('h')
        cal=pool.head(C['peer_labels']).drop(columns='h').reset_index(drop=True)
        onboarding=onpool.head(C['onboarding_unlabeled']).drop(columns='h').reset_index(drop=True)
        assert len(cal)==C['peer_labels'] and len(onboarding)==C['onboarding_unlabeled']
        assert len(testframe)>=C['min_remaining_eval_queries_per_client']
        assert not (set(cal.paper_id)&set(onboarding.paper_id))
        assert not (set(cal.paper_id)&set(testframe.paper_id))
        assert not (set(onboarding.paper_id)&set(testframe.paper_id))
        out[site]={'cal':cal,'onboarding':onboarding,'test':testframe}
    for a in SITES:
        for b in SITES:
            if a<b:assert not set(out[a]['test'].paper_id)&set(out[b]['test'].paper_id)
    return out

CONTEXTS={seed:partition_test(TEST,seed) for seed in C['seeds']}
partrows=[]
for seed,clients in CONTEXTS.items():
    for site,p in clients.items():
        partrows.append({'seed':seed,'simulated_client':site,'calibration_labels':len(p['cal']),
            'unlabeled_onboarding_queries':len(p['onboarding']),
            'test_queries':len(p['test']),'test_papers':p['test'].paper_id.nunique(),
            'n_disjoint_cal_papers':p['cal'].paper_id.nunique()})
pd.DataFrame(partrows).to_csv(OUTPUT/'SPLIT_COUNTS.csv',index=False)

# Match the original pre-dense supervised-extension mechanism; same bin boundaries,
# clipping, sensitivity, noise split, shrinkage, reliability and bin permutation.
def bins(series):
    return np.searchsorted(np.asarray(C['bin_boundaries'][1:-1]),np.asarray(series,dtype=float),side='right').astype(int)

def donor_hist(cal,public_model):
    b=bins(cal.bm25_margin)
    raw=public_model.predict(cal[FEATURES].to_numpy(dtype=float))
    residual=np.clip(cal.gain.to_numpy(dtype=float)-raw,-1,1)
    nb=len(C['bin_boundaries'])-1
    count=np.bincount(b,minlength=nb).astype(float)
    sums=np.bincount(b,weights=residual,minlength=nb).astype(float)
    assert int(count.sum())==len(cal)
    assert float(np.sum(np.abs(sums)))<=len(cal)+1e-10
    return count,sums

def secure_laplace(scale):
    u=(secrets.randbits(53)+0.5)/float(2**53)-0.5
    return float(-scale*np.sign(u)*np.log1p(-2*abs(u)))

DP_MESSAGES={}; NONPRIVATE={}; LEDGER=[]
eps=float(C['epsilon_per_release'])
for seed,groups in CONTEXTS.items():
    for site,part in groups.items():
        count,sums=donor_hist(part['cal'],PUBLIC_MODEL)
        NONPRIVATE[(seed,site)]=(count,sums)
        scale=4./eps  # count and sum vector L1 sensitivities 2, epsilon/2 each
        nc=count+np.asarray([secure_laplace(scale) for _ in count])
        ns=sums+np.asarray([secure_laplace(scale) for _ in sums])
        msg={'seed':seed,'simulated_client':site,'epsilon':eps,'epsilon_counts':eps/2.,
             'epsilon_clipped_residual_sum':eps/2.,'count_L1_sensitivity':2,
             'sum_L1_sensitivity':2,'noise_scale_each_component':scale,
             'noisy_counts':nc.tolist(),'noisy_clipped_residual_sums':ns.tolist(),
             'mechanism':'replace-one Laplace noisy count vector and noisy clipped-residual vector',
             'cryptographic_noise':'secrets.randbits 53-bit discrete approximation; formal finite-precision DP not verified'}
        DP_MESSAGES[(seed,site)]=(nc,ns)
        LEDGER.append(msg)
assert len(DP_MESSAGES)==C['clients']*len(C['seeds'])
pd.DataFrame(LEDGER).to_csv(OUTPUT/'RELEASED_PRIVATE_MESSAGES_LEDGER.csv',index=False)
privacy={'per_release_epsilon':eps,'per_release_delta':0,
 'neighboring':'replace one donor calibration record, including bin and clipped residual in [-1,1]',
 'L1_sensitivity_count_vector':2,'L1_sensitivity_sum_vector':2,
 'epsilon_allocation':'epsilon/2 counts and epsilon/2 clipped sums',
 'laplace_scale_each_vector':4./eps,
 'release_count_total_simulation':len(DP_MESSAGES),
 'per_pseudoclient_release_count':len(C['seeds']),
 'worst_sequential_eps_per_overlapping_donor_record':len(C['seeds'])*eps,
 'worst_sequential_delta':0,
 'composition':'basic sum across repeated seeds; no new release for each receiver or each local-label comparison',
 'limitations':'Ideal arithmetic Laplace guarantee, not formal finite precision DP; public model, raw benchmark documents, client identity, report outputs and query logs NOT protected; no participating real clients.'}
write_json(OUTPUT/'PRIVACY_ACCOUNTING_AND_SCOPE.json',privacy)
print('DP releases',len(DP_MESSAGES),'| max eps per simulated donor if records overlap:',len(C['seeds'])*eps)


# 6 calibration_and_routing
def js_divergence(p,q):
    p=np.maximum(np.asarray(p,dtype=float),0)
    q=np.maximum(np.asarray(q,dtype=float),0)
    p=(p+1e-6)/(np.sum(p)+len(p)*1e-6)
    q=(q+1e-6)/(np.sum(q)+len(q)*1e-6)
    m=(p+q)/2
    return float(0.5*np.sum(p*np.log(p/m))+0.5*np.sum(q*np.log(q/m)))

def peer_correction(part,receiver,seed,mode='dp_aligned'):
    donors=[s for s in SITES if s!=receiver]
    assert len(donors)==C['clients']-1
    cs=[];ss=[]
    for peer in donors:
        if mode=='nonprivate':cnt,sm=NONPRIVATE[(seed,peer)]
        else:cnt,sm=DP_MESSAGES[(seed,peer)]
        cnt=np.asarray(cnt,dtype=float).copy();sm=np.asarray(sm,dtype=float).copy()
        if mode=='dp_bin_permuted':
            # Same bin-permuted MESSAGE placebo as F15, not donor-identity shuffling.
            perm=stable_rng(seed,f'scrambled|{receiver}|{peer}|{eps}').permutation(len(cnt))
            cnt=cnt[perm];sm=sm[perm]
        cs.append(cnt);ss.append(sm)
    count=np.maximum(np.sum(cs,axis=0),0.0)
    sumvec=np.sum(ss,axis=0)
    denom=np.maximum(count,1.0)
    mean=np.clip(sumvec/(denom+C['peer_shrinkage']),-1,1)
    noise_sd=(np.sqrt(2*len(donors))*(4./eps)) if mode!='nonprivate' else 0.0
    reliability=np.clip(denom/(denom+C['peer_shrinkage'])*
       denom/(denom+C['noise_z']*noise_sd),0,1)
    shift=js_divergence(np.bincount(bins(part['onboarding'].bm25_margin),minlength=3),count)
    correction=mean*reliability*np.exp(-C['shift_gate_temperature']*shift)
    assert len(correction)==3 and np.isfinite(correction).all()
    return correction,shift

def predict_heldout(part,receiver,seed,nlocal):
    frame=part['test'];cal=part['cal'].head(int(nlocal))
    x=frame[FEATURES].to_numpy(dtype=float)
    pred=np.clip(PUBLIC_MODEL.predict(x),-1,1)
    b=bins(frame.bm25_margin)
    cnt=np.zeros(3);sums=np.zeros(3)
    if nlocal:cnt,sums=donor_hist(cal,PUBLIC_MODEL)
    local_res=sums/(cnt+C['local_bin_shrinkage'])
    nopeer=np.clip(pred+local_res[b],-1,1)
    aligned,shift=peer_correction(part,receiver,seed,'dp_aligned')
    permuted,_=peer_correction(part,receiver,seed,'dp_bin_permuted')
    nonprivate,_=peer_correction(part,receiver,seed,'nonprivate')
    dp=np.clip(nopeer+aligned[b],-1,1)
    perm=np.clip(nopeer+permuted[b],-1,1)
    oracle=np.clip(nopeer+nonprivate[b],-1,1)
    if nlocal>=2:
        lr=make_pipeline(StandardScaler(),Ridge(alpha=C['local_ridge_alpha']))
        lr.fit(cal[FEATURES].to_numpy(dtype=float),cal.gain.to_numpy(dtype=float))
        local_ridge=np.clip(lr.predict(x),-1,1)
    else:local_ridge=pred.copy()
    return {'public_ridge':pred,'local_no_peer':nopeer,'dp_aligned':dp,
            'dp_bin_permuted':perm,'nonprivate_reference':oracle,
            'local_ridge_or_public_fallback':local_ridge,'bm25_margin':-frame.bm25_margin.to_numpy(dtype=float)},shift

REPORT_ROWS=[];DECISION_ROWS=[];SPLIT_SUMMARY=[];UNCONSTRAINED=[]
for seed,clients in CONTEXTS.items():
    for receiver,part in clients.items():
        frame=part['test'];gain=frame.gain.to_numpy(dtype=float)
        UNCONSTRAINED.append({'seed':seed,'client':receiver,'test_papers':frame.paper_id.nunique(),
            'test_queries':len(frame),'always_bm25_ndcg10':float(frame.bm25_ndcg10.mean()),
            'always_dense_ndcg10':float(frame.dense_ndcg10.mean()),
            'mean_action_gain':float(np.mean(gain)),
            'nonzero_action_gain_fraction':float(np.mean(np.abs(gain)>1e-10)),
            'note':'unconstrained all-dense reference, NOT a matched 50pct-budget router'})
        for nlocal in C['local_labels']:
            predictors,shift=predict_heldout(part,receiver,seed,nlocal)
            decision_base=take_budget(frame.qid,predictors['bm25_margin'],C['dense_budget'])
            benchmark_base=np.where(decision_base,frame.dense_ndcg10,frame.bm25_ndcg10)
            # Pre-existing F15 selected anchored alpha=0. Never retune on test.
            anchored_scores=predictors['bm25_margin']+C['anchored_alpha_frozen_from_prior_F15']*(predictors['dp_aligned']-predictors['local_no_peer'])
            predictors['frozen_anchored_policy']=anchored_scores
            for name,scores in predictors.items():
                action=take_budget(frame.qid,scores,C['dense_budget'])
                outcome=np.where(action,frame.dense_ndcg10,frame.bm25_ndcg10)
                sqerr=(scores-gain)**2 if name not in ('bm25_margin','frozen_anchored_policy') else np.full(len(frame),np.nan)
                REPORT_ROWS.append({'seed':seed,'client':receiver,'labels':nlocal,'method':name,
                    'test_queries':len(frame),'test_papers':frame.paper_id.nunique(),
                    'MSE_gain':float(np.nanmean(sqerr)) if np.isfinite(sqerr).any() else np.nan,
                    'nDCG10_at_frozen_budget':float(np.mean(outcome)),
                    'budget_dense_calls':int(action.sum()),'js_shift':shift})
                if nlocal==C['primary_labels']:
                    for pid,qid,ge,yp,err,take,ndcg in zip(frame.paper_id,frame.qid,gain,scores,sqerr,action,outcome):
                        DECISION_ROWS.append({'seed':seed,'client':receiver,
                            'paper_sha256':stable_hash(pid),'qid_sha256':stable_hash(qid),
                            'method':name,'gold_action_gain':float(ge),
                            'predicted_action_gain_or_rank_score':float(yp),
                            'squared_error':float(err) if np.isfinite(err) else np.nan,
                            'dense_called':int(take),'selected_action_ndcg10':float(ndcg)})
            assert np.array_equal(decision_base,take_budget(frame.qid,predictors['frozen_anchored_policy'],C['dense_budget']))
        SPLIT_SUMMARY.append({'seed':seed,'client':receiver,'test_papers':frame.paper_id.nunique(),
                              'test_queries':len(frame),'baseline_50pct_ndcg':float(np.mean(benchmark_base))})
    print('Evaluated fixed-method held-out test seed',seed)
REPORT=pd.DataFrame(REPORT_ROWS);DETAIL=pd.DataFrame(DECISION_ROWS)
REPORT.to_csv(OUTPUT/'SOURCE_ROLE_SUMMARY_ALL_METHODS.csv',index=False)
pd.DataFrame(UNCONSTRAINED).to_csv(OUTPUT/'UNCONSTRAINED_DENSE_ONLY_REFERENCE.csv',index=False)
DETAIL.to_csv(OUTPUT/'PUBLIC_TEST_QUERY_RESULTS.csv.gz',compression='gzip',index=False)
assert REPORT.groupby(['seed','client','labels']).budget_dense_calls.nunique().max()==1
assert not REPORT.duplicated(['seed','client','labels','method']).any()
assert DETAIL.groupby(['seed','client','qid_sha256']).dense_called.sum().notna().all()
print('Fixed-budget checks passed. Role-level rows:',len(REPORT),'query-method rows:',len(DETAIL))


# 7 tests_and_output
# Evaluate source papers (not repeat-seeds or questions) as independent blocks.
MEASURABLE=['local_no_peer','dp_aligned','dp_bin_permuted','public_ridge','nonprivate_reference']
primary=DETAIL[DETAIL.method.isin(MEASURABLE)].copy()
assert primary['squared_error'].notna().all()
# Average questions within each paper and seed, THEN average repeat seeds within paper.
by_paper_seed=primary.groupby(['paper_sha256','seed','method'],as_index=False).squared_error.mean()
by_paper=by_paper_seed.groupby(['paper_sha256','method'],as_index=False).squared_error.mean()
wide=by_paper.pivot(index='paper_sha256',columns='method',values='squared_error').dropna()
if len(wide)<C['min_test_papers']:
    raise RuntimeError('Insufficient repeated paper clusters for predeclared inference: '+str(len(wide)))

rng=np.random.default_rng(20261020)
def paired_cluster_test(delta):
    arr=np.asarray(delta,dtype=float)
    assert len(arr)>=C['min_test_papers'] and np.isfinite(arr).all()
    obs=float(np.mean(arr));n=len(arr)
    B=int(C['bootstrap_papers']);Q=int(C['permutation_signs'])
    boot=np.empty(B,dtype=float)
    for k in range(0,B,300):
        count=min(300,B-k)
        ix=rng.integers(0,n,size=(count,n));boot[k:k+count]=arr[ix].mean(axis=1)
    tail=0
    for k in range(0,Q,300):
        count=min(300,Q-k)
        flip=rng.integers(0,2,size=(count,n),dtype=np.int8)*2-1
        sims=np.mean(flip*arr[None,:],axis=1)
        tail+=int(np.sum(np.abs(sims)>=abs(obs)-1e-12))
    return {'effect_mse_decrease':obs,'bootstrap_paper_95CI':list(np.quantile(boot,[.025,.975])),
       'signflip_mc_two_sided_p':float((1+tail)/(1+Q)),
       'n_independent_paper_blocks':n,'paper_blocks_favorable':int((arr>0).sum()),
       'note':'sign-flip Monte Carlo under paper-level sign symmetry; cluster bootstrap equal-paper weights'}

raw=[('DP aligned versus local only',wide['local_no_peer']-wide['dp_aligned']),
     ('DP aligned versus bin-permuted private messages',wide['dp_bin_permuted']-wide['dp_aligned'])]
PAPER_SENSITIVITY=[]
for desc,delta in raw:
    PAPER_SENSITIVITY.append({'contrast':desc,**paired_cluster_test(delta)})
pd.DataFrame(PAPER_SENSITIVITY).to_csv(OUTPUT/'PAPER_CLUSTER_SENSITIVITY_NOT_PRIMARY.csv',index=False)
wide.reset_index().to_csv(OUTPUT/'PAPER_BLOCK_PRIMARY_MSE.csv',index=False)

# Frozen PRIMARY inference is deliberately more conservative than a paper-level test:
# seven noisy donors are shared within each receiver/client. Averaging the five seeds
# and all questions within each of the eight simulated client roles avoids counting
# common donor messages as hundreds of independent confirmations.
client_seed=primary.groupby(['client','seed','method'],as_index=False).squared_error.mean()
client_av=client_seed.groupby(['client','method'],as_index=False).squared_error.mean()
client_wide=client_av.pivot(index='client',columns='method',values='squared_error').dropna()
assert len(client_wide)==C['clients']==8

def exact_8client_signflip(delta):
    from itertools import product
    x=np.asarray(delta,dtype=float)
    assert len(x)==8 and np.isfinite(x).all()
    obs=abs(float(x.mean()))
    if obs<=1e-14:return 1.0
    signs=np.asarray(list(product([-1.,1.],repeat=len(x))),dtype=float)
    return float(np.mean(np.abs(np.mean(signs*x[None,:],axis=1))>=obs-1e-12))

TESTS=[]
for desc,control in [('DP aligned versus local only','local_no_peer'),
                     ('DP aligned versus bin-permuted private messages','dp_bin_permuted')]:
    d=(client_wide[control]-client_wide['dp_aligned']).to_numpy(dtype=float)
    paper_d=wide[control]-wide['dp_aligned']
    TESTS.append({'contrast':desc,'effect_mse_decrease_equal_clients':float(d.mean()),
      'positive_simulated_clients':int((d>1e-12).sum()),'n_pseudoclients':len(d),
      'exact_8client_two_sided_p':exact_8client_signflip(d),
      'paper_equal_effect_sensitivity':float(paper_d.mean()),
      'inference_caveat':'8 simulated hash groups from one QASPER corpus; donor messages shared; NOT independent real institutions'})
ranked=np.argsort([t['exact_8client_two_sided_p'] for t in TESTS]);maxholm=0.
for i,idx in enumerate(ranked):
    raw_p=TESTS[idx]['exact_8client_two_sided_p']
    maxholm=max(maxholm,min(1.,(len(TESTS)-i)*raw_p))
    TESTS[idx]['holm_adjusted_p']=float(maxholm)
    TESTS[idx]['passes_two_primary_contrasts']=bool(TESTS[idx]['effect_mse_decrease_equal_clients']>0 and maxholm<0.05)

tests=pd.DataFrame(TESTS)
tests.to_csv(OUTPUT/'FROZEN_TWO_PRIMARY_COMPARISONS.csv',index=False)
client_wide.reset_index().to_csv(OUTPUT/'PSEUDOCLIENT_PRIMARY_MSE.csv',index=False)

# Publication-safe descriptive performance: equal paper weights, separately from tests.
paper_means={name:float(wide[name].mean()) for name in MEASURABLE}
from collections import defaultdict
mean_source=[]
for label,dd in REPORT.groupby(['labels','method']):
    mean_source.append({'nlocal':label[0],'method':label[1],
        'client_seed_equal_mean_MSE':float(dd.MSE_gain.mean()) if dd.MSE_gain.notna().any() else None,
        'client_seed_equal_mean_nDCG10_at_50pct':float(dd.nDCG10_at_frozen_budget.mean()),
        'simulated_receiver_runs':len(dd)})
pd.DataFrame(mean_source).to_csv(OUTPUT/'DESCRIPTIVE_METHOD_SUMMARY.csv',index=False)

# One-label paired gain is the PRIMARY evidence. Five-label results and routing are secondary.
status=bool(all(x['passes_two_primary_contrasts'] for x in TESTS))
verdict={'test_dataset':'QASPER official held-out test','study_is_independent_dataset':True,
    'study_is_independently_preregistered':False,
    'no_new_human_validation':True,
    'gold':'published QASPER human-authored evidence annotations scored automatically; no new manual ratings',
    'client_roles':'eight hash-based pseudoclients from one research-paper corpus, not independent institutions',
    'frozen_model':'public ridge trained only on QASPER training split with previously fixed structure and alpha',
    'original_FedUQ_claim':'not tested; this is supervised pre-dense action-benefit extension only',
    'n_test_papers_for_paper_sensitivity':len(wide),'n_simulated_clients_for_primary':len(client_wide),
    'paper_equal_MSE':paper_means,
    'two_primary_tests':TESTS,'paper_cluster_sensitivity':PAPER_SENSITIVITY,
    'both_primary_calibration_contrasts_passed_Holm':status,
    'frozen_anchored_alpha':C['anchored_alpha_frozen_from_prior_F15'],
    'routing_incremental_federation_established':False,
    'privacy_single_release_eps':eps,
    'privacy_composition_worst_eps_per_simulated_client':len(C['seeds'])*eps,
    'source_qrels_partial':'questions without fully mapped provided text evidence are excluded before retrieval',
    'source_warning':'within-paper evidence retrieval, not global medical RAG; one public corpus and simulated clients',
    'research_integrity':'report both contrasts whether favorable or not; no post-hoc epsilon/label search'}
write_json(OUTPUT/'SCIENTIFIC_VERDICT.json',verdict)
write_json(OUTPUT/'SOURCE_PROVENANCE.json',{
    'dataset':'QASPER v0.3','official_train_dev_url':C['url_train_dev'],
    'official_test_url':C['url_test'],
    'train_dev_sha256':file_hash(train_archive),'test_sha256':file_hash(test_archive),
    'source_license':'CC BY 4.0; dataset papers by Dasigi et al. (2021)',
    'train_mapping':train_parse,'dev_mapping':dev_parse,'test_mapping':test_parse,
    'test_is_disjoint_by_article':True,
    'retrieval_mode':'within each paper, top-10 paragraphs scored as evidence selection',
    'original_paper_doi':'10.18653/v1/2021.naacl-main.365',
    'caveat':'Existing dataset evidence was annotated historically; this notebook recruits no annotators and performs no new human validation.'})
write_json(OUTPUT/'RUNTIME_ENVIRONMENT.json',{
    'timestamp_utc':datetime.now(timezone.utc).isoformat(),
    'python':sys.version,'platform':platform.platform(),
    'numpy':np.__version__,'pandas':pd.__version__,
    'sklearn':__import__('sklearn').__version__,
    'torch':torch.__version__,'cuda':torch.cuda.is_available(),
    'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})

r=['# Independent QASPER low-label calibration replication','',
   'This file reports actual run outputs only; no synthetic software fixture values are used.',
   '', '## Primary: one local label, epsilon=4 per DP release',
   f'- Held-out independent research papers represented in paired tests: {len(wide)}',
   f'- Public-ridge baseline learned on disjoint official QASPER train split: {paper_means["public_ridge"]:.6f} MSE',
   f'- Local-only: {paper_means["local_no_peer"]:.6f} MSE',
   f'- Aligned private peers: {paper_means["dp_aligned"]:.6f} MSE',
   f'- Bin-permuted private peers: {paper_means["dp_bin_permuted"]:.6f} MSE',
   f'- Nonprivate peer reference: {paper_means["nonprivate_reference"]:.6f} MSE','',
   f'- Unconstrained dense-only reference mean (client-seed equal): {pd.DataFrame(UNCONSTRAINED).always_dense_ndcg10.mean():.6f} nDCG@10; not budget matched',
   f'- Nonzero per-query retrieval action benefit: {pd.DataFrame(UNCONSTRAINED).nonzero_action_gain_fraction.mean():.1%} (descriptive)','',
   '## Frozen primary: exact paired tests across eight simulated clients']
for t in TESTS:
    r.append(f'- {t["contrast"]}: equal-client effect MSE decrease={t["effect_mse_decrease_equal_clients"]:.6f}; '
             f'exact 8-client Holm p={t["holm_adjusted_p"]:.6f}; favorable simulated clients={t["positive_simulated_clients"]}/8')
r+=['',f'**Both primary tests favorable and Holm-adjusted <0.05: {status}**','',
    '## Mandatory caveats',
    '- This is a new-dataset follow-up, not independently preregistered.',
    '- Public QASPER evidence annotations are reused and automatically scored. No NEW human validation is performed.',
    '- Eight pseudoclients are partitions of one public scientific-paper corpus, not independent sites; shared donor messages create cross-client dependence.',
    '- Exact eight-client paired tests are primary. Paper-cluster bootstrap and sign flip are a secondary sensitivity analysis only, potentially optimistic due to shared donor messages.',
    '- Calibrator predicts sparse-versus-dense action benefit for *within-paper paragraph evidence selection*.',
    '- The protected data model is donor calibration records only; ideal Laplace assumptions apply to selected summaries.',
    f'- Each noisy count+sum release is epsilon={eps}; worst five-release basic composition is epsilon={eps*len(C["seeds"]):.1f} per overlapping donor record.',
    '- The complete tool, raw public inputs, query-level outputs, model training, and client-identities are not DP.',
    '- The anchored routing policy retained alpha=0 from F15. A calibration gain is not an incremental routing gain.',
    '- Do not claim latency savings, medical clinical generality, or independence of eight source institutions.',
    '- The test question gold mapping excludes partially matched evidence; check mapping counts and paper coverage.']
(OUTPUT/'START_HERE_REAL_RESULTS.md').write_text('\n'.join(r)+'\n',encoding='utf8')

# Audit reproducibility: independent recomputation from saved paper means and query rows.
for method in MEASURABLE:
    df=DETAIL[DETAIL.method==method]
    within=(df.groupby(['paper_sha256','seed']).squared_error.mean()
             .groupby('paper_sha256').mean())
    if not np.isclose(float(within.mean()),paper_means[method],atol=1e-12,rtol=0):
        raise RuntimeError('Primary paper mean fails reconstruction: '+method)

# Manifest contains only derived outputs. Source archives stay in Kaggle working cache,
# NOT included in result ZIP and NOT misrepresented as private source releases.
written=sorted(x for x in OUTPUT.iterdir() if x.is_file() and x.name not in ('SHA256_MANIFEST.csv',))
manifest=pd.DataFrame([{'relative_path':x.name,'sha256':file_hash(x),'bytes':x.stat().st_size} for x in written])
manifest.to_csv(OUTPUT/'SHA256_MANIFEST.csv',index=False)
zipfile_path=OUTPUT.parent/(OUTPUT.name+'.zip')
with zipfile.ZipFile(zipfile_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for x in sorted(OUTPUT.iterdir()):
        if x.is_file():z.write(x,arcname=f'{OUTPUT.name}/{x.name}')
with zipfile.ZipFile(zipfile_path) as z:
    assert z.testzip() is None
print('TESTS (real run):\n',tests[['contrast','effect_mse_decrease_equal_clients','exact_8client_two_sided_p','holm_adjusted_p','positive_simulated_clients']].to_string(index=False))
print('Result ZIP:',zipfile_path)

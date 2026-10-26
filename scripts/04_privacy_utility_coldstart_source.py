# ============= Runtime dependencies =============
import importlib.util, subprocess, sys
for mod,pkg in [('rank_bm25','rank-bm25>=0.2.2'),
                ('sentence_transformers','sentence-transformers>=3.0,<6'),
                ('sklearn','scikit-learn>=1.2'),
                ('pandas','pandas>=2.0'),
                ('scipy','scipy>=1.9'),
                ('requests','requests>=2.28')]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
print('Runtime dependencies verified.')


# ============= Setup and frozen protocol =============

import os, io, re, json, math, time, csv, sys, ssl, hashlib, secrets, zipfile, platform, warnings, threading, copy, traceback, subprocess
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
from itertools import product
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch


CONFIG = {
 'experiment':'privacy-utility and cold-start transfer, version 2026-10-20',
 'study_role':'additional exploratory evaluation of supervised pre-dense peer calibration, not original post-dense FedUQ width router',
 'medquad_repository':'abachaa/MedQuAD',
 'medquad_ref':'577bd37b96c02d1833b2c9eed2de9f96964e96cb',
 'model':'sentence-transformers/all-MiniLM-L6-v2',
 'model_revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
 'output_name':'FedUQ_F15_PRIVACY_COLDSTART_RESULTS',
 'source_dirs':['1_CancerGov_QA','2_GARD_QA','3_GHR_QA','4_MPlus_Health_Topics_QA','5_NIDDK_QA','6_NINDS_QA','7_SeniorHealth_QA','8_NHLBI_QA_XML','9_CDC_QA'],
 'exclude_no_answer_dirs':['10_MPlus_ADAM_QA','11_MPlusDrugs_QA','12_MPlusHerbsSupplements_QA'],
 'max_docs_per_source':850,'min_docs_per_source':180,'min_subject_groups_per_source':16,
 'min_eval_sites':8,'max_qa_queries_per_source':400,'min_test_queries_per_site':65,
 'public_development_source':'3_GHR_QA',
 'peer_labels':20,'onboarding_unlabeled':12,'local_labels':[0,1,2,5,10],
 'seeds':[17,23,41,59,83],
 'budgets':[0.25,0.50,0.75], 'primary_budget':0.5,
 'epsilons':[0.5,1.0,2.0,4.0,8.0],'primary_epsilon':4.0,
 'bin_boundaries':[0.0,0.035,0.10,1.001],
 'topk':10,'local_ridge_alpha':10.0,'public_ridge_alpha':20.0,
 'local_bin_shrinkage':8.0,'peer_shrinkage':12.0,
 'shift_gate_temperature':2.5,'noise_z':1.96,
 'anchor_alphas':[0.0,0.125,0.25,0.5,1.0,2.0],
 'dev_penalty_per_alpha':0.002,
 'primary_calibration_labels':1,'primary_policy_labels':5,
 'global_seed':93247, 'bootstrap_sites':6000,
 'data_mode':'fresh', # 'fresh' OR 'reuse_public_f13_counterfactuals' (must attach original F13 results as Kaggle Input)
 'no_new_human_annotation':True,
 'gold_relevance':'each published question has a linked answer (constructed single-positive nDCG, not clinical grading)',
 'dp_adjacency':'replace one (public-BM25-bin, clipped residual) calibration record; counts and sums both noisy',
 'dp_eps_allocation':'epsilon/2 for count vector and epsilon/2 for residual-sum vector; each L1 sensitivity 2',
 'dp_implementation_scope':'ideal-arithmetic Laplace guarantee; finite-precision sampler not formally verified for exact DP',
 'privacy_scope':'per-calibration-example in released histogram; not whole pipeline, public query exports, or downstream documents',
 'submission_rule':'Do not present this additional study as an independently preregistered replication; MedQuAD/F13/F14 were previously examined',
}
ROOT = Path('/kaggle/working' if Path('/kaggle/working').is_dir() else '/mnt/data') / CONFIG['output_name']
ROOT.mkdir(parents=True,exist_ok=True)
CACHE = ROOT/'source_cache'; CACHE.mkdir(exist_ok=True)
def json_default(v):
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(np.floating,)):return float(v)
    if isinstance(v,(np.ndarray,)):return v.tolist()
    if isinstance(v,Path):return str(v)
    if isinstance(v,(set,)):return sorted(v)
    raise TypeError(str(type(v)))
def save_json(p,v): Path(p).write_text(json.dumps(v,default=json_default,indent=2,ensure_ascii=False),encoding='utf-8')
def stable_hash(s):return hashlib.sha256(str(s).encode('utf-8')).hexdigest()
def file_sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for ch in iter(lambda:f.read(1<<20),b''):h.update(ch)
    return h.hexdigest()
def stable_rng(seed,key):return np.random.default_rng(int(seed)+int(stable_hash(key)[:8],16))
def norm(s):return ' '.join(re.findall(r'[a-z0-9]+',str(s).lower()))
def tokenize(s):return re.findall(r'[a-z0-9]+',str(s).lower())[:600]
def stamp():return datetime.now(timezone.utc).isoformat()
assert CONFIG['primary_budget'] in CONFIG['budgets']
assert CONFIG['primary_epsilon'] in CONFIG['epsilons']
assert CONFIG['primary_calibration_labels'] in CONFIG['local_labels']
assert CONFIG['primary_policy_labels'] in CONFIG['local_labels']
assert len(set(CONFIG['seeds'])) == len(CONFIG['seeds'])
save_json(ROOT/'FROZEN_PROTOCOL.json', CONFIG)
save_json(ROOT/'ENVIRONMENT.json', {'timestamp_utc':stamp(),'python':sys.version,'numpy':np.__version__,
    'pandas':pd.__version__,'torch':torch.__version__,'cuda':torch.cuda.is_available(),
    'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
print('F15 protocol locked; no human annotation. Data mode:', CONFIG['data_mode'])


# ============= Original MedQuAD data acquisition and extraction =============

def download(url,p,max_mb=600):
    p=Path(p)
    if p.exists() and p.stat().st_size>500:return p
    tmp=p.with_suffix(p.suffix+'.part')
    with requests.get(url,stream=True,timeout=(25,240),headers={'User-Agent':'FedUQ-F13-research/1.0'}) as r:
        r.raise_for_status()
        size=0
        with open(tmp,'wb') as f:
            for part in r.iter_content(1<<20):
                if part:
                    size+=len(part)
                    if size>max_mb*1024**2:raise RuntimeError(f'Download larger than {max_mb} MB: {url}')
                    f.write(part)
    tmp.replace(p)
    return p

def acquire_medquad():
    # GitHub resolves HEAD before fetching; archive is pinned to the resolved hash and SHA256 recorded.
    repo=CONFIG['medquad_repository'];branch=CONFIG['medquad_ref']
    resp=requests.get(f'https://api.github.com/repos/{repo}/commits/{branch}',timeout=30,
                      headers={'Accept':'application/vnd.github+json'})
    if not resp.ok:
        raise RuntimeError(f'Could not freeze source GitHub revision {resp.status_code}: {resp.text[:150]}')
    commit=resp.json()['sha']; assert re.fullmatch('[0-9a-f]{40}',commit)
    u=f'https://codeload.github.com/{repo}/zip/{commit}'
    p=download(u,CACHE/f'MedQuAD_{commit}.zip',max_mb=600)
    with zipfile.ZipFile(p) as z:
        bad=z.testzip()
        if bad:raise RuntimeError('Corrupted original-source archive: '+bad)
    save_json(ROOT/'SOURCE_PROVENANCE.json',{'repository':repo,'commit':commit,'archive_url':u,
        'sha256':file_sha256(p),'bytes':p.stat().st_size,'downloaded_utc':stamp(),
        'license':'CC BY 4.0 (refer to project LICENSE)','source_class':'NIH/CDC published FAQs; not individual institutional patient queries'})
    return p

def extract_xml_records(data,member,site):
    try:root=ET.fromstring(data)
    except ET.ParseError:return []
    def tag(v):return v.tag.rsplit('}',1)[-1].lower()
    pairs=[e for e in root.iter() if tag(e)=='qapair']
    out=[]
    for i,p in enumerate(pairs):
        qnodes=[e for e in p.iter() if tag(e)=='question']
        anodes=[e for e in p.iter() if tag(e)=='answer']
        if not qnodes or not anodes:continue
        q=' '.join(''.join(qnodes[0].itertext()).split())
        a=' '.join(''.join(anodes[0].itertext()).split())
        if len(q)<12 or len(a)<40:continue
        if len(a)>5000:a=a[:5000]
        key=stable_hash(norm(a))
        out.append({'site':site,'subject':member,'qid':stable_hash(site+'|'+member+'|'+str(i)+'|'+q)[:24],
                    'question':q,'answer':a,'did':site+'_'+key[:24],
                    'question_hash':stable_hash(norm(q)),'answer_hash':key,'source_file':member})
    return out

def parse_medquad(path):
    records=[];counts={}
    with zipfile.ZipFile(path) as z:
        xmls=[n for n in z.namelist() if n.lower().endswith('.xml') and not n.startswith('__MACOSX')]
        for site in CONFIG['source_dirs']:
            members=[n for n in xmls if any(part==site for part in n.split('/'))]
            rows=[]
            for member in sorted(members):rows.extend(extract_xml_records(z.read(member),member,site))
            counts[site]={'xml_files':len(members),'answer_bearing_qa_pairs':len(rows)}
            if rows:records.extend(rows)
    if not records:raise RuntimeError('No MedQuAD QAPairs parsed. Check upstream XML structure; do NOT fabricate a dataset.')
    df=pd.DataFrame(records)
    # No exact query reused across providers; stable priority by source name, then original question ID.
    df=df.sort_values(['site','qid']).drop_duplicates('question_hash',keep='first')
    # Decontaminate identical ANSWER passages across publisher collections.
    # Keep all within-site questions for each surviving document.
    first_for_answer=df.groupby('answer_hash')['site'].transform('min')
    cross_source_exact_answers=int((df['site']!=first_for_answer).sum())
    df=df[df['site']==first_for_answer].copy()
    counts['cross_source_exact_answers_removed']=cross_source_exact_answers
    # Within a site, no duplicate answer as separate index document, but multiple queries may map to one document.
    sources=[];skipped=[]
    for site,g in df.groupby('site'):
        if g.subject.nunique()<CONFIG['min_subject_groups_per_source']:
            skipped.append((site,'insufficient independent subject files',int(g.subject.nunique())));continue
        groups=sorted(g.subject.unique(),key=lambda s:stable_hash('docgroups|'+s))
        keep=[];seen=set()
        for group in groups:
            for row in g[g.subject==group].itertuples(index=False):
                if row.did in seen:continue
                seen.add(row.did);keep.append(row)
                if len(keep)>=CONFIG['max_docs_per_source']:break
            if len(keep)>=CONFIG['max_docs_per_source']:break
        selected=pd.DataFrame(keep)
        if len(selected)<CONFIG['min_docs_per_source'] or selected.subject.nunique()<CONFIG['min_subject_groups_per_source']:
            skipped.append((site,'insufficient indexed distinct answers or subjects',len(selected)));continue
        # Limit question labels to each selected answer ID. Query splits happen AFTER index construction.
        allowed=set(selected.did)
        cand=g[g.did.isin(allowed)].drop_duplicates('question_hash').copy()
        if len(cand)>CONFIG['max_qa_queries_per_source']:
            cand=cand.assign(rank=cand.qid.map(lambda q:stable_hash('candidate|'+q)))\
                     .sort_values('rank').head(CONFIG['max_qa_queries_per_source']).drop(columns='rank')
        if len(cand)<CONFIG['min_test_queries_per_site']+CONFIG['peer_labels']+max(CONFIG['local_labels']):
            skipped.append((site,'insufficient question pool',len(cand)));continue
        sources.append((site,selected,cand))
    counts['excluded_providers']=skipped
    save_json(ROOT/'MEDQUAD_PARSE_COUNTS.json',counts)
    if len(sources)<CONFIG['min_eval_sites']+1:
        raise RuntimeError(f'Only {len(sources)} eligible public sources; need at least {CONFIG["min_eval_sites"]+1}. No site duplication or synthetic substitution allowed.')
    wanted=CONFIG['public_development_source']
    public=wanted if wanted in [s for s,_,_ in sources] else sorted(s for s,_,_ in sources)[-1]
    out={site:{'documents':docs[['did','answer']].drop_duplicates('did').reset_index(drop=True),
               'questions':queries[['qid','question','did','subject']].drop_duplicates('qid').reset_index(drop=True)}
         for site,docs,queries in sources}
    save_json(ROOT/'SITE_PROVENANCE_COUNTS.json',{
         'public_development_source':public,'eligible_sites':{
             s:{'documents':len(v['documents']),'unique_queries':len(v['questions']),
                'unique_subject_files':int(v['questions'].subject.nunique())} for s,v in out.items()},
         'site_interpretation':'original publisher/source collection; NOT recruited hospitals or deployed organizations'})
    return out,public


# ============================================================


# ============= Fresh BM25 and MiniLM retrieval =============

MODEL = None
INDEX={}
ROW={}
BM25_FEATURES=['bm25_top1','bm25_margin','bm25_std10','bm25_nqc','query_length','bm25_top3gap']
def stable_top(scores,k):
    ar=np.asarray(scores,dtype=float);n=len(ar);k=min(max(1,int(k)),n)
    ind=np.argpartition(-ar,k-1)[:k]
    return np.asarray(sorted([int(j) for j in ind],key=lambda j:(-float(ar[j]),j)),dtype=np.int32)
def reciprocal_rank_fusion(a,b,k=60):
    d=defaultdict(float)
    for rank,i in enumerate(a,1):d[int(i)]+=1/(k+rank)
    for rank,i in enumerate(b,1):d[int(i)]+=1/(k+rank)
    return sorted(d,key=lambda i:(-d[i],i))
def score_qa(top,correct,k=10):
    for j,i in enumerate(top[:k]):
        if int(i)==int(correct):return 1/math.log2(j+2)
    return 0.0

def pre_dense_features(top,scores,query):
    x=np.asarray(scores[top[:10]],dtype=float); s1=float(x[0]);s2=float(x[1]) if len(x)>1 else 0.
    sd=float(np.std(x));margin=float(max(0,s1-s2))
    return {'bm25_top1':s1,'bm25_margin':margin/(abs(s1)+1),
            'bm25_std10':sd,'bm25_nqc':sd/(abs(float(np.mean(x)))+0.001),
            'query_length':len(tokenize(query)),'bm25_top3gap':float(max(0,s1-x[min(2,len(x)-1)]))/(abs(s1)+1)}

def retrieval_precompute(sources):
    global MODEL,INDEX,ROW
    MODEL=SentenceTransformer(CONFIG['model'],revision=CONFIG['model_revision'],
             device='cuda' if torch.cuda.is_available() else 'cpu')
    MODEL.max_seq_length=256
    allrows=[];stats=[]
    for site,v in sources.items():
        docs=v['documents'];qs=v['questions'];doc_ids=docs.did.tolist()
        bm25=BM25Okapi([tokenize(txt) for txt in docs.answer.tolist()])
        t0=time.perf_counter()
        demb=np.asarray(MODEL.encode(docs.answer.tolist(),batch_size=64,normalize_embeddings=True,
                                    show_progress_bar=False,convert_to_numpy=True),dtype='float32')
        qemb=np.asarray(MODEL.encode(qs.question.tolist(),batch_size=64,normalize_embeddings=True,
                                   show_progress_bar=False,convert_to_numpy=True),dtype='float32')
        embed_time=time.perf_counter()-t0
        document_idx={str(di):i for i,di in enumerate(doc_ids)}
        for j,rec in enumerate(qs.itertuples(index=False)):
            if rec.did not in document_idx:continue
            t=time.perf_counter();bs=np.asarray(bm25.get_scores(tokenize(rec.question)),dtype='float32')
            bs_time=time.perf_counter()-t
            bt=stable_top(bs,100)
            dt=stable_top(demb@qemb[j],100)
            correct=document_idx[rec.did]
            features=pre_dense_features(bt,bs,rec.question)
            allrows.append({'site':site,'qid':rec.qid,'subject':rec.subject,'question':rec.question,'did':rec.did,
                   'gold_index':correct,'bm25_ndcg10':score_qa(bt,correct),
                   'dense_ndcg10':score_qa(dt,correct),'rrf_ndcg10':score_qa(reciprocal_rank_fusion(bt,dt),correct),
                   'gain':float(score_qa(dt,correct)-score_qa(bt,correct)),
                   'bm25_scoring_ms':bs_time*1000,**features})
        INDEX[site]={'bm25':bm25,'doc_embeddings':demb,'doc_ids':doc_ids,'docs':docs,
                     'n_docs':len(docs)}
        stats.append({'site':site,'n_documents':len(docs),'n_questions':len(qs),
                       'offline_embedding_seconds':round(embed_time,3)})
        print('Indexed:',site,'docs',len(docs),'questions',len(qs),'embedding_seconds',round(embed_time,1))
    ROW=pd.DataFrame(allrows)
    assert not ROW.empty and ROW.qid.is_unique
    assert ROW.gain.between(-1,1).all()
    assert all(not col.startswith('dense_') and col!='gain' for col in BM25_FEATURES)
    pd.DataFrame(stats).to_csv(ROOT/'INDEX_BUILD_LOG.csv',index=False)
    # PUBLIC dataset only: query-level evaluation may be exported, not private patient data.
    ROW.assign(question_sha256=ROW.question.map(stable_hash)).drop(columns='question').to_csv(
        ROOT/'PUBLIC_DATA_QUERY_LEVEL_COUNTERFACTUALS.csv',index=False)
    return ROW


# ============================================================


# ============= Public predictive baseline =============
def build_public_predictor(public_rows):
    train=public_rows.sort_values('qid')
    pipe=make_pipeline(StandardScaler(),Ridge(alpha=CONFIG['public_ridge_alpha']))
    pipe.fit(train[BM25_FEATURES].to_numpy(dtype=float),train.gain.to_numpy(dtype=float))
    return pipe



# ============= LOAD =============

def validate_public_counterfactuals(df):
    needed=['site','qid','subject','bm25_ndcg10','dense_ndcg10','gain']+BM25_FEATURES
    missing=[c for c in needed if c not in df.columns]
    if missing:raise RuntimeError('Public retrieval counterfactual missing columns: '+repr(missing))
    df=df.copy()
    if df.qid.isna().any() or df.qid.duplicated().any():raise RuntimeError('Non-unique or missing question identifiers')
    if df[needed[3:]].isna().any().any():raise RuntimeError('Missing retrieval outcomes or policy features')
    if not np.allclose(df.gain,df.dense_ndcg10-df.bm25_ndcg10,rtol=0,atol=1e-8):
        raise RuntimeError('Gain does not equal dense nDCG minus BM25 nDCG')
    if (df[['bm25_ndcg10','dense_ndcg10']].to_numpy()<-1e-9).any() or (df[['bm25_ndcg10','dense_ndcg10']].to_numpy()>1+1e-9).any():
        raise RuntimeError('Invalid nDCG range')
    if df.site.nunique()<CONFIG['min_eval_sites']+1:raise RuntimeError('Not enough distinct source collections')
    if CONFIG['public_development_source'] not in set(df.site):raise RuntimeError('Frozen public source missing')
    if df.groupby('site').subject.nunique().min()<CONFIG['min_subject_groups_per_source']:
        raise RuntimeError('Source lacks enough independent original subject groups')
    df[BM25_FEATURES]=df[BM25_FEATURES].astype(float)
    return df

def find_prior_f13_public_csv():
    explicit=os.environ.get('FEDUQ_F15_PUBLIC_COUNTERFACTUAL_PATH','').strip()
    if explicit and Path(explicit).exists():return Path(explicit)
    roots=[Path('/kaggle/input'),Path('/mnt/data')]
    wanted={'PUBLIC_DATA_QUERY_LEVEL_COUNTERFACTUALS.csv','FedUQ_F13_REAL_SOURCE_SHADOW_DEPLOYMENT.zip'}
    candidates=[]
    for r in roots:
        if r.exists():
            candidates.extend(p for p in r.rglob('*') if p.is_file() and p.name in wanted)
    candidates=sorted(candidates,key=lambda p:(0 if p.name.endswith('.zip') else 1,str(p)))
    if not candidates:raise FileNotFoundError(
        'Attach the original F13 Kaggle output ZIP or the PUBLIC_DATA_QUERY_LEVEL_COUNTERFACTUALS.csv as Kaggle Input; '
        'otherwise set CONFIG["data_mode"]="fresh" to re-run source downloads and retrieval.')
    return candidates[0]

def load_previous_public_only(p):
    p=Path(p)
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            if z.testzip():raise RuntimeError('Damaged F13 ZIP')
            names=[x for x in z.namelist() if x.endswith('/PUBLIC_DATA_QUERY_LEVEL_COUNTERFACTUALS.csv')]
            if len(names)!=1:raise RuntimeError('Expected exactly one public retrieval counterfactual CSV in F13 ZIP')
            contents=z.read(names[0])
    else:contents=p.read_bytes()
    df=pd.read_csv(io.BytesIO(contents))
    save_json(ROOT/'SOURCE_PROVENANCE.json',{
        'mode':'reused_existing_public_counterfactuals', 'source_file':str(p),
        'file_sha256':file_sha256(p),'csv_sha256':hashlib.sha256(contents).hexdigest(),
        'warning':'previously evaluated MedQuAD queries, not an independent replication; no prior DP messages, methods, or statistics reused'})
    return validate_public_counterfactuals(df)

if CONFIG['data_mode']=='fresh':
    original_archive=acquire_medquad()
    SOURCE_COLLECTIONS,PUBLIC_SOURCE=parse_medquad(original_archive)
    PUBLIC_ROWS=validate_public_counterfactuals(retrieval_precompute(SOURCE_COLLECTIONS))
elif CONFIG['data_mode']=='reuse_public_f13_counterfactuals':
    source_path=find_prior_f13_public_csv()
    PUBLIC_ROWS=load_previous_public_only(source_path)
    PUBLIC_SOURCE=CONFIG['public_development_source']
else:raise ValueError('Unknown source mode; use fresh or reuse_public_f13_counterfactuals')
PUBLIC_ROWS=PUBLIC_ROWS.sort_values(['site','qid']).reset_index(drop=True)
PUBLIC_ROWS.to_csv(ROOT/'PUBLIC_RETRIEVAL_EVIDENCE.csv.gz',index=False,compression='gzip')
print('Public retrieval evidence:',len(PUBLIC_ROWS),'queries; source collections:',PUBLIC_ROWS.site.nunique(),
      'public development source:',PUBLIC_SOURCE)



# ============= PARTITION =============

def build_public_model_and_dev(df):
    g=df[df.site==PUBLIC_SOURCE].copy()
    # Subject-group disjoint ridge training and development; no qrels from final target sources used in tuning.
    unique=sorted(g.subject.unique(),key=lambda s:stable_hash('public-subject-split|'+s))
    k=max(4,int(math.floor(0.7*len(unique))))
    tr=set(unique[:k]);train=g[g.subject.isin(tr)].copy()
    dev=g[~g.subject.isin(tr)].copy()
    if len(train)<80 or len(dev)<35:raise RuntimeError('Insufficient subject-separated public train/development sets')
    # Development client: reserve some subject groups for 5-label calibration; remainder are tune-only evaluation.
    de_groups=sorted(dev.subject.unique(),key=lambda s:stable_hash('public-dev-cal|'+s))
    cal_groups=[];n=0
    for group in de_groups:
        sz=int((dev.subject==group).sum())
        if len(dev)-n-sz<25:continue
        cal_groups.append(group);n+=sz
        if n>=CONFIG['primary_policy_labels']:break
    dcal=dev[dev.subject.isin(cal_groups)].copy()
    dtest=dev[~dev.subject.isin(cal_groups)].copy()
    if len(dcal)<5 or len(dtest)<25:raise RuntimeError('Cannot form subject-disjoint public validation')
    dcal=dcal.assign(h=dcal.qid.map(lambda q:stable_hash('public-dev-label|'+q))).sort_values('h').head(5).drop(columns='h')
    assert set(train.subject).isdisjoint(set(dev.subject))
    assert set(dcal.subject).isdisjoint(set(dtest.subject))
    model=build_public_predictor(train)
    save_json(ROOT/'PUBLIC_TRAIN_DEVELOPMENT_SPLIT.json',{
        'source':PUBLIC_SOURCE, 'public_train_questions':len(train), 'public_train_subjects':train.subject.nunique(),
        'public_dev_calibration_questions':len(dcal),'public_dev_evaluation_questions':len(dtest),
        'public_dev_evaluation_subjects':dtest.subject.nunique(),
        'subject_disjoint':True,'policy_selection_uses_target_test_labels':False})
    return model,dcal,dtest,train

PUBLIC_MODEL,DEV_CAL,DEV_TEST,PUBLIC_TRAIN=build_public_model_and_dev(PUBLIC_ROWS)
TARGET_SITES=sorted(set(PUBLIC_ROWS.site)-{PUBLIC_SOURCE})
if len(TARGET_SITES)<8:
    print('WARNING:',len(TARGET_SITES),'source families, not the expected eight. Exact-test resolution may be limited.')
if len(TARGET_SITES)<CONFIG['min_eval_sites']:
    raise RuntimeError('Insufficient eligible held-out published sources')

def partition_receiver_roles(df,seed):
    out={}
    for site in TARGET_SITES:
        g=df[df.site==site].copy()
        groups=np.array(sorted(g.subject.unique()),dtype=object)
        stable_rng(seed,'subject-split|'+site).shuffle(groups)
        # Keep at least the frozen test minimum; select subject groups for 20 donor labels and 12 onboarding queries.
        chosen=[];n=0
        for group in groups:
            sz=int((g.subject==group).sum())
            if len(g)-n-sz < CONFIG['min_test_queries_per_site'] + CONFIG['onboarding_unlabeled']:continue
            chosen.append(group);n+=sz
            if n>=CONFIG['peer_labels']:break
        calpool=g[g.subject.isin(chosen)].copy()
        rest=g[~g.subject.isin(chosen)].copy()
        if len(calpool)<CONFIG['peer_labels']:raise RuntimeError('Insufficient donor labels: '+site)
        groups2=np.array(sorted(rest.subject.unique()),dtype=object)
        stable_rng(seed,'onboarding-split|'+site).shuffle(groups2)
        obs=[];on=0
        for group in groups2:
            sz=int((rest.subject==group).sum())
            if len(rest)-on-sz < CONFIG['min_test_queries_per_site']:continue
            obs.append(group);on+=sz
            if on>=CONFIG['onboarding_unlabeled']:break
        onpool=rest[rest.subject.isin(obs)].copy()
        test=rest[~rest.subject.isin(obs)].copy()
        if len(onpool)<CONFIG['onboarding_unlabeled'] or len(test)<CONFIG['min_test_queries_per_site']:
            raise RuntimeError(f'Unlabeled onboarding/test group split failed: {site} {len(onpool)} {len(test)}')
        cal=(calpool.assign(h=calpool.qid.map(lambda q:stable_hash(f'labels|{seed}|{site}|{q}')))
                 .sort_values('h').head(CONFIG['peer_labels']).drop(columns='h').reset_index(drop=True))
        onboarding=(onpool.assign(h=onpool.qid.map(lambda q:stable_hash(f'on|{seed}|{site}|{q}')))
                    .sort_values('h').head(CONFIG['onboarding_unlabeled']).drop(columns='h').reset_index(drop=True))
        test=test.sort_values('qid').reset_index(drop=True)
        assert set(cal.subject).isdisjoint(set(onboarding.subject))
        assert set(cal.subject).isdisjoint(set(test.subject))
        assert set(onboarding.subject).isdisjoint(set(test.subject))
        assert len(set(cal.qid)&set(test.qid))==0
        out[site]={'cal':cal,'onboarding':onboarding,'test':test}
    return out

CONTEXTS={seed:partition_receiver_roles(PUBLIC_ROWS,seed) for seed in CONFIG['seeds']}
save_json(ROOT/'ROLE_SPLIT_COUNTS.json',{
    str(seed):{site:{'peer_calibration':len(parts['cal']),'receiver_onboarding_unlabeled':len(parts['onboarding']),
     'heldout_test':len(parts['test']), 'subject_groups_disjoint':True}
         for site,parts in sites.items()} for seed,sites in CONTEXTS.items()})
print('Held-out source roles:',len(TARGET_SITES),'families x',len(CONTEXTS),'seed splits; public split disjoint')



# ============= PRIVATE =============

def secure_laplace(scale):
    u=(secrets.randbits(53)+0.5)/float(2**53)-0.5
    return float(-scale*np.sign(u)*np.log1p(-2*abs(u)))

def stable_bin(x):
    return int(np.searchsorted(CONFIG['bin_boundaries'][1:-1],float(x),side='right'))

def bin_index(series):
    out=np.searchsorted(np.asarray(CONFIG['bin_boundaries'][1:-1]),np.asarray(series,dtype=float),side='right')
    return np.asarray(out,dtype=int)

def poisson_clean_hist(cal,public_predictor):
    # Each (bin, label-residual) is a protected record; no contribution from held-out tests.
    b=bin_index(cal.bm25_margin)
    x=cal[BM25_FEATURES].to_numpy(dtype=float)
    res=np.clip(cal.gain.to_numpy(dtype=float)-public_predictor.predict(x),-1,1)
    nb=len(CONFIG['bin_boundaries'])-1
    cnt=np.bincount(b,minlength=nb).astype(float)
    sm=np.bincount(b,weights=res,minlength=nb).astype(float)
    assert cnt.sum()==len(cal) and np.abs(sm).sum()<=len(cal)+1e-8
    return cnt,sm

RELEASES={}        # Actual differentially private messages; allowed to be published.
TRUE_COMPARATORS={} # Privileged nonprivate experimental reference; never called a protected release.
RELEASE_LEDGER=[]
for seed,parts in CONTEXTS.items():
    for site,sub in parts.items():
        cnt,sums=poisson_clean_hist(sub['cal'],PUBLIC_MODEL)
        TRUE_COMPARATORS[(seed,site)]=(cnt,sums)
        for eps in CONFIG['epsilons']:
            e=float(eps)
            # Replace-one adjacency can move a record between bins: L1 sensitivity 2 for counts,
            # and at most 2 for [-1,1]-clipped sum vector. Each epsilon/2 -> Laplace scale 4/e.
            scale_count=2.0/(e/2.)
            scale_sum=2.0/(e/2.)
            noisy_count=cnt+np.asarray([secure_laplace(scale_count) for _ in cnt])
            noisy_sum=sums+np.asarray([secure_laplace(scale_sum) for _ in sums])
            dpmsg={'site':site,'seed':int(seed),'epsilon':e,
                 'noisy_counts':noisy_count.tolist(),'noisy_residual_sums':noisy_sum.tolist(),
                 'epsilon_count':e/2.,'epsilon_sum':e/2.,
                 'laplace_count_scale':scale_count,'laplace_sum_scale':scale_sum,
                 'neighboring':'replace-one any bin and clipped residual [-1,1]',
                 'source_class':'public FAQ source, simulated private peer'}
            RELEASES[(seed,e,site)]=dpmsg
            RELEASE_LEDGER.append(dpmsg)
release_df=pd.DataFrame(RELEASE_LEDGER)
release_df.to_csv(ROOT/'DP_NOISY_MESSAGE_LEDGER.csv',index=False)
per_source_max_epsilon=len(CONFIG['seeds'])*sum(CONFIG['epsilons'])
privacy_scope={
 'adjacency':'replace one (bin,residual) record where bin is a feature and residual clipped to [-1,1]',
 'L1_count_vector_sensitivity':2,'L1_sum_vector_sensitivity':2,
 'eps_split_count_sum':'eps/2 and eps/2, independent Laplace noise; each vector scale 4/eps',
 'per_source_number_of_releases':len(CONFIG['seeds'])*len(CONFIG['epsilons']),
 'max_epsilon_sequential_all_grid_releases_per_source':per_source_max_epsilon,
 'delta':0,'composition':'basic sequential composition across overlapping records; conservatively includes all seeds and budgets',
 'numerical_implementation_caveat':'The ideal continuous Laplace proof does not independently certify finite-precision floating-point DP; do not treat this as formal production certification.',
 'reuse':'one per-source, seed, epsilon DP message is reused across local-label and routing-budget sweeps; no additional releases',
 'notice':'private-predictor development choices and scored aggregate outcomes are post-processing of released DP summaries conditional on public model; raw/public query exports are NOT protected',
 'not_protected':'model training corpus, public-source queries, held-out relevance, per-query research exports, participation metadata, or end-to-end deployment',
 'rerun':'a separate execution generates new private messages, hence in a real private-data deployment this would add privacy budget',
}
save_json(ROOT/'PRIVACY_ACCOUNTING_AND_SCOPE.json',privacy_scope)
assert len(RELEASES)==len(TARGET_SITES)*len(CONFIG['epsilons'])*len(CONFIG['seeds'])
print('DP releases:',len(RELEASES),'| per-source basic epsilon across ALL releases =',per_source_max_epsilon)



# ============= POLICIES =============

def js_divergence(p,q):
    p=np.maximum(np.asarray(p,dtype=float),0);q=np.maximum(np.asarray(q,dtype=float),0)
    p=(p+1e-6)/(np.sum(p)+len(p)*1e-6);q=(q+1e-6)/(np.sum(q)+len(q)*1e-6)
    m=(p+q)/2
    return float(.5*np.sum(p*np.log(p/m))+.5*np.sum(q*np.log(q/m)))

def peer_projection(part,site,seed,eps,public_model,peer_subset=None,swap_bins=False,nonprivate=False):
    peer_sites=sorted(set(TARGET_SITES)-{site}) if peer_subset is None else sorted(peer_subset)
    if not peer_sites:raise RuntimeError('No donor peers available for '+site)
    count=[];sums=[]
    for peer in peer_sites:
        if nonprivate:c,s=TRUE_COMPARATORS[(seed,peer)]
        else:
            msg=RELEASES[(seed,float(eps),peer)]
            c=np.asarray(msg['noisy_counts'],dtype=float)
            s=np.asarray(msg['noisy_residual_sums'],dtype=float)
        if swap_bins:
            # Bin permutation is postprocessing of already released private messages.
            perm=stable_rng(seed,'scrambled|'+site+'|'+peer+'|'+str(eps)).permutation(len(c))
            c=c[perm];s=s[perm]
        count.append(c);sums.append(s)
    cs=np.maximum(np.sum(count,axis=0),0.0)
    ss=np.sum(sums,axis=0)
    # No true donor bin counts are used in DP mode (the nonprivate comparator is explicitly separate).
    base_count=np.maximum(cs,1.)
    mean=np.clip(ss/(base_count+CONFIG['peer_shrinkage']),-1,1)
    noise_sd=np.sqrt(2*len(peer_sites))*(4.0/float(eps)) if not nonprivate else 0.
    reliability=np.clip(base_count/(base_count+CONFIG['peer_shrinkage'])*
                        base_count/(base_count+CONFIG['noise_z']*noise_sd),0,1)
    # The receiving source's unlabeled onboarding examples determine a source-shift weight.
    onboarding_counts=np.bincount(bin_index(part['onboarding'].bm25_margin),
                                 minlength=len(CONFIG['bin_boundaries'])-1)
    divergence=js_divergence(onboarding_counts,cs)
    shift_gate=float(np.exp(-CONFIG['shift_gate_temperature']*divergence))
    rel=mean*reliability*shift_gate
    return rel,{'js_shift':divergence,'shift_gate':shift_gate,'donor_sites':len(peer_sites),
                'peer_reliability_mean':float(np.mean(reliability)),
                'estimated_donor_counts':float(np.sum(cs)),
                'uses_true_donor_counts':bool(nonprivate)}

def score_receiver(site,part,seed,eps,nlocal,peer_subset=None):
    frame=part['test']
    cal=part['cal'].head(int(nlocal))
    fp=np.clip(PUBLIC_MODEL.predict(frame[BM25_FEATURES].to_numpy(dtype=float)),-1,1)
    nb=len(CONFIG['bin_boundaries'])-1
    fb=bin_index(frame.bm25_margin)
    loc_cnt=np.zeros(nb);loc_sum=np.zeros(nb)
    if nlocal:
        loc_cnt,loc_sum=poisson_clean_hist(cal,PUBLIC_MODEL)
    local_res=loc_sum/(loc_cnt+CONFIG['local_bin_shrinkage'])
    nopeer=np.clip(fp+local_res[fb],-1,1)
    dp_res,diag=peer_projection(part,site,seed,eps,PUBLIC_MODEL,peer_subset=peer_subset)
    scrambled_res,_=peer_projection(part,site,seed,eps,PUBLIC_MODEL,
                                   peer_subset=peer_subset,swap_bins=True)
    nonprivate_res,_=peer_projection(part,site,seed,eps,PUBLIC_MODEL,
                                    peer_subset=peer_subset,nonprivate=True)
    # All donor influence is incremental to the public+local calibration estimate.
    dp_gain=np.clip(nopeer+dp_res[fb],-1,1)
    scrambled_gain=np.clip(nopeer+scrambled_res[fb],-1,1)
    nonprivate_gain=np.clip(nopeer+nonprivate_res[fb],-1,1)
    anchor=-frame.bm25_margin.to_numpy(dtype=float)
    if nlocal>=2:
        lr=make_pipeline(StandardScaler(),Ridge(alpha=CONFIG['local_ridge_alpha']))
        lr.fit(cal[BM25_FEATURES].to_numpy(dtype=float),cal.gain.to_numpy(dtype=float))
        local_ridge=np.clip(lr.predict(frame[BM25_FEATURES].to_numpy(dtype=float)),-1,1)
    else:local_ridge=fp.copy() # Explicit: no trained local ridge for 0 or 1 label.
    out={'bm25_margin':anchor,'local_ridge_or_public_fallback':local_ridge,'public_ridge':fp,
         'local_bin_no_peers':nopeer,'dp_private_peer':dp_gain,
         'dp_shuffled_peer':scrambled_gain,'nonprivate_peer':nonprivate_gain,
         'dp_incremental_correction':dp_gain-nopeer,
         'shuffled_incremental_correction':scrambled_gain-nopeer}
    if any(not np.isfinite(x).all() for x in out.values()):raise RuntimeError('Nonfinite routing scores '+site)
    return out,diag

def halfup_budget(n,b):return int(math.floor(n*float(b)+0.5))
def take_budget(qids,scores,budget):
    n=len(qids);k=halfup_budget(n,budget)
    scores=np.asarray(scores,dtype=float)
    idx=np.lexsort((np.asarray(qids).astype(str),-scores))
    arr=np.zeros(n,dtype=bool);arr[idx[:k]]=True
    assert arr.sum()==k
    return arr

def policy_quality(frame,action):
    return float(np.where(action,frame.dense_ndcg10,frame.bm25_ndcg10).mean())

# Guard against the previous Python round-to-even failure and nondeterministic ties.
for _n in range(1,18):
    for _b in CONFIG['budgets']:
        _ids=np.asarray([f'qa_{j:03d}' for j in range(_n)])
        _scores=np.ones(_n)
        _a=take_budget(_ids,_scores,_b)
        assert int(_a.sum())==int(math.floor(_n*_b+0.5))
        assert np.array_equal(_a,take_budget(_ids,_scores,_b))
assert int(take_budget(['a','b','c','d','e'],np.ones(5),0.5).sum())==3
print('Pre-evaluation budget and tie-breaking self-tests PASSED.')



# ============= SELECT =============

# Policy hyperparameter selection depends only on the subject-disjoint PUBLIC GHR validation cohort.
# No TARGET_SITES held-out qrel values are read or optimized in this block.
DEV_FRAME=DEV_TEST.sort_values('qid').reset_index(drop=True)
DEV_PUBLIC=np.clip(PUBLIC_MODEL.predict(DEV_FRAME[BM25_FEATURES]),-1,1)
DEV_MARGIN=-DEV_FRAME.bm25_margin.to_numpy(dtype=float)
# Dev client calibration uses only five labeled examples from subject-separated public-development pool.
_dev_tmp={'cal':DEV_CAL,'onboarding':DEV_FRAME.head(12)}
DEV_OBS=[]
for seed in CONFIG['seeds']:
    # Public dev client receives donor messages from eight target source families, but their
    # TARGET held-out retrieval outcomes are never accessed by policy selection.
    donor_sites=TARGET_SITES
    noisy_cnt=np.sum([np.asarray(RELEASES[(seed,4.0,s)]['noisy_counts'],dtype=float) for s in donor_sites],axis=0)
    noisy_sum=np.sum([np.asarray(RELEASES[(seed,4.0,s)]['noisy_residual_sums'],dtype=float) for s in donor_sites],axis=0)
    cnt=np.maximum(noisy_cnt,1.)
    npeer=len(donor_sites);std=np.sqrt(2*npeer)*(4./4.)
    rel=cnt/(cnt+CONFIG['peer_shrinkage'])*cnt/(cnt+CONFIG['noise_z']*std)
    shift=js_divergence(np.bincount(bin_index(DEV_FRAME.head(12).bm25_margin),minlength=3),
                       np.maximum(noisy_cnt,0))
    add=np.clip(noisy_sum/(cnt+CONFIG['peer_shrinkage']),-1,1)*rel*np.exp(-CONFIG['shift_gate_temperature']*shift)
    dev_cal_res=np.zeros(3)
    dc,ds=poisson_clean_hist(DEV_CAL,PUBLIC_MODEL)
    dev_cal_res=ds/(dc+CONFIG['local_bin_shrinkage'])
    baseline=DEV_PUBLIC+dev_cal_res[bin_index(DEV_FRAME.bm25_margin)]
    DEV_OBS.append({'seed':seed,'dev':DEV_FRAME,'corr':add[bin_index(DEV_FRAME.bm25_margin)],
                    'nopeer':np.clip(baseline,-1,1)})

DEV_GRID=[]
for alpha in CONFIG['anchor_alphas']:
    scores=[]
    for item in DEV_OBS:
        sc=DEV_MARGIN+float(alpha)*item['corr']
        act=take_budget(item['dev'].qid,sc,CONFIG['primary_budget'])
        scores.append(policy_quality(item['dev'],act))
    dev_mean=float(np.mean(scores))
    DEV_GRID.append({'alpha':float(alpha),'development_ndcg10':dev_mean,
                    'complexity_penalized_criterion':dev_mean-CONFIG['dev_penalty_per_alpha']*float(alpha)})
pd.DataFrame(DEV_GRID).to_csv(ROOT/'DEVELOPMENT_ONLY_ALPHA_GRID.csv',index=False)
DEV_GRID.sort(key=lambda z:(-z['complexity_penalized_criterion'],z['alpha']))
FROZEN_ALPHA=float(DEV_GRID[0]['alpha'])
save_json(ROOT/'FROZEN_POLICY_CHOICE.json',{'alpha':FROZEN_ALPHA,
    'selected_using':'only 3_GHR_QA subject-disjoint public development cohort at eps=4 nlocal=5',
    'development_ndcg10':DEV_GRID[0]['development_ndcg10'],
    'development_objective':DEV_GRID[0]['complexity_penalized_criterion'],
    'can_select_zero':True,
    'known limitation':'one public-source development cohort, not independent clinical evaluation'})
print('FROZEN BEFORE ANY HELDOUT SCORING: alpha',FROZEN_ALPHA,
      'public dev nDCG',DEV_GRID[0]['development_ndcg10'])



# ============= EVALUATE =============

SOURCE_ROWS=[];PRIMARY_ACTIONS=[];SITE_SHIFT=[]
METRIC_GAIN_METHODS={'local_bin_no_peers','public_ridge','local_ridge_or_public_fallback',
                     'dp_private_peer','dp_shuffled_peer','nonprivate_peer'}
ALL_SCORES=['bm25_margin','local_ridge_or_public_fallback','public_ridge','local_bin_no_peers',
            'dp_private_peer','dp_shuffled_peer','nonprivate_peer',
            'anchored_dp_private','anchored_dp_scrambled']
for seed in CONFIG['seeds']:
    parts=CONTEXTS[seed]
    for site in TARGET_SITES:
        part=parts[site]
        frame=part['test']
        oracle_gain=frame.gain.to_numpy(dtype=float)
        for eps in CONFIG['epsilons']:
            for nlocal in CONFIG['local_labels']:
                scores,diag=score_receiver(site,part,seed,eps,nlocal)
                methods={k:scores[k] for k in ALL_SCORES if k in scores}
                methods['anchored_dp_private']=scores['bm25_margin']+FROZEN_ALPHA*scores['dp_incremental_correction']
                methods['anchored_dp_scrambled']=scores['bm25_margin']+FROZEN_ALPHA*scores['shuffled_incremental_correction']
                for budget in CONFIG['budgets']:
                    best=take_budget(frame.qid,oracle_gain,budget)
                    oracle=policy_quality(frame,best)
                    for method,sc in methods.items():
                        decision=take_budget(frame.qid,sc,budget)
                        y=np.where(decision,frame.dense_ndcg10,frame.bm25_ndcg10)
                        mse=float(np.mean((frame.gain.to_numpy(dtype=float)-sc)**2)) if method in METRIC_GAIN_METHODS else np.nan
                        row={'site':site,'seed':seed,'epsilon':eps,'nlocal':nlocal,
                           'budget':budget,'method':method,'n_test':len(frame),'dense_calls':int(decision.sum()),
                           'nDCG10':float(np.mean(y)),'gain_mse':mse,
                           'oracle_regret':float(oracle-np.mean(y)),
                           'js_shift_unlabeled':diag['js_shift'],
                           'private_donor_source_count':diag['donor_sites'],
                           'private_reliability_mean':diag['peer_reliability_mean']}
                        assert row['dense_calls']==halfup_budget(len(frame),budget)
                        SOURCE_ROWS.append(row)
                        # Full per-query exports ONLY at prespecified primary eps/budget; seed context retained.
                        if eps==CONFIG['primary_epsilon'] and budget==CONFIG['primary_budget'] and nlocal in (
                             CONFIG['primary_calibration_labels'],CONFIG['primary_policy_labels']):
                            for q,yy,take,gold in zip(frame.qid,y,decision,frame.gain):
                                PRIMARY_ACTIONS.append({'site':site,'seed':seed,'epsilon':eps,
                                    'nlocal':nlocal,'qid_sha256':stable_hash(q),'method':method,
                                    'nDCG10':float(yy),'dense_call':int(take),'gold_action_gain':float(gold)})
                if eps==CONFIG['primary_epsilon'] and nlocal==CONFIG['primary_policy_labels']:
                    SITE_SHIFT.append({'site':site,'seed':seed,'js_shift_unlabeled':diag['js_shift'],
                                       'peer_reliability_mean':diag['peer_reliability_mean'],
                                       'onboarding_n':len(part['onboarding']),
                                       'heldout_n':len(part['test'])})
    print('Finished held-out receiver-role seed',seed)

SCORES_DF=pd.DataFrame(SOURCE_ROWS)
SCORES_DF.to_csv(ROOT/'SOURCE_LEVEL_PRIVACY_LABEL_BUDGET_GRID.csv',index=False)
primary_actions=pd.DataFrame(PRIMARY_ACTIONS)
primary_actions.to_csv(ROOT/'PRIMARY_QUERY_LEVEL_MATCHED_BUDGET.csv.gz',index=False,compression='gzip')
pd.DataFrame(SITE_SHIFT).to_csv(ROOT/'UNLABELED_SOURCE_SHIFT.csv',index=False)
assert SCORES_DF.groupby(['site','seed','epsilon','nlocal','budget']).dense_calls.nunique().max()==1
assert not SCORES_DF.duplicated(['site','seed','epsilon','nlocal','budget','method']).any()
assert len(SCORES_DF)==len(TARGET_SITES)*len(CONFIG['seeds'])*len(CONFIG['epsilons'])*len(CONFIG['local_labels'])*len(CONFIG['budgets'])*len(ALL_SCORES)
print('All matched action budgets verified. Site-level grid rows:',len(SCORES_DF),
      'primary query-method decisions:',len(primary_actions))



# ============= INFERENCE =============

def exact_signflip(d):
    d=np.asarray(d,dtype=float);n=len(d)
    if not 3<=n<=16:raise RuntimeError('Exact-test site sample outside supported range')
    observed=abs(float(np.mean(d)))
    if observed<=1e-14:return 1.
    signs=np.asarray(list(product([-1.,1.],repeat=n)),dtype=float)
    vals=np.abs(np.mean(signs*d[None,:],axis=1))
    return float(np.mean(vals>=observed-1e-12))

def bootstrap_sites_ci(d,seed=9931):
    rng=np.random.default_rng(seed)
    d=np.asarray(d,dtype=float)
    ind=rng.integers(0,len(d),size=(CONFIG['bootstrap_sites'],len(d)))
    sims=np.mean(d[ind],axis=1)
    return [float(x) for x in np.quantile(sims,[.025,.975])]

def primary_test(cand,control,metric,nlocal,kind):
    t=SCORES_DF[(SCORES_DF.epsilon==CONFIG['primary_epsilon']) &
         (SCORES_DF.budget==CONFIG['primary_budget']) &
         (SCORES_DF.nlocal==nlocal) & SCORES_DF.method.isin([cand,control])]
    t=t.groupby(['site','method'],as_index=False)[metric].mean()
    pv=t.pivot(index='site',columns='method',values=metric)
    if len(pv)!=len(TARGET_SITES) or pv.isna().any().any():raise RuntimeError('Incomplete site-level primary test')
    d=(pv[control]-pv[cand]) if metric=='gain_mse' else (pv[cand]-pv[control])
    return {'comparison':kind,'candidate':cand,'control':control,
            'metric':metric,'local_labels':nlocal,'epsilon':CONFIG['primary_epsilon'],
            'dense_budget':CONFIG['primary_budget'],
            'effect_positive_favors_private':float(d.mean()),
            'source_families':len(d),'source_wins':int((d>1e-12).sum()),
            'p_exact_two_sided':exact_signflip(d.values),
            'source_bootstrap_95CI':bootstrap_sites_ci(d.values),
            'unit_of_inference':'publisher source family; seed mean first'}

TESTS=[
 primary_test('dp_private_peer','local_bin_no_peers','gain_mse',1,'low_label_calibration_vs_no_peer'),
 primary_test('dp_private_peer','dp_shuffled_peer','gain_mse',1,'low_label_calibration_vs_shuffled_DP'),
 primary_test('anchored_dp_private','bm25_margin','nDCG10',5,'incremental_policy_vs_BM25_margin'),
 primary_test('anchored_dp_private','local_ridge_or_public_fallback','nDCG10',5,'incremental_policy_vs_local_ridge'),
]
order=np.argsort([x['p_exact_two_sided'] for x in TESTS])
maxadj=0
for rank,i in enumerate(order):
    q=min(1.,(len(TESTS)-rank)*TESTS[i]['p_exact_two_sided'])
    maxadj=max(maxadj,q)
    TESTS[i]['holm_adjusted_p']=float(maxadj)
    TESTS[i]['positive_and_significant']=bool(TESTS[i]['effect_positive_favors_private']>0 and maxadj<.05)
primary_df=pd.DataFrame(TESTS)
primary_df.to_csv(ROOT/'FROZEN_FOUR_COMPARISONS.csv',index=False)

# Source-level descriptive privacy frontier, with seeds averaged within site first.
SWEEP=(SCORES_DF.groupby(['epsilon','nlocal','budget','method','site'],as_index=False)
       .agg(nDCG10=('nDCG10','mean'),gain_mse=('gain_mse','mean'),oracle_regret=('oracle_regret','mean'))
       .groupby(['epsilon','nlocal','budget','method'],as_index=False)
       .agg(equal_source_nDCG10=('nDCG10','mean'),equal_source_gain_MSE=('gain_mse','mean'),
            equal_source_oracle_regret=('oracle_regret','mean'),source_families=('nDCG10','size')))
SWEEP.to_csv(ROOT/'PRIVACY_UTILITY_COLDSTART_SWEEP.csv',index=False)

# Descriptive source-shift groups; threshold is public-source heldout feature divergence, not tuned on target labels.
source_shift=pd.DataFrame(SITE_SHIFT).groupby('site',as_index=False).js_shift_unlabeled.mean()
threshold=float(np.median(source_shift.js_shift_unlabeled))
source_shift['shift_group']=np.where(source_shift.js_shift_unlabeled>threshold,'higher_shift','lower_shift')
source_shift.to_csv(ROOT/'SOURCE_SHIFT_DESCRIPTIVE_COHORTS.csv',index=False)

# Primary claim passes only if privacy both calibration contrasts and routing both strong controls pass,
# and a nonzero peer alpha was development-selected. No post-hoc subgroup can overturn this verdict.
confirmed_cal=all(x['positive_and_significant'] for x in TESTS[:2])
confirmed_routing=FROZEN_ALPHA>0 and all(x['positive_and_significant'] for x in TESTS[2:])
verdict={
 'confirmation_status':'exploratory follow-up on previously examined MedQuAD sources',
 'no_new_human_validation':True,'source_group_count':len(TARGET_SITES),
 'selected_peer_anchor_alpha':FROZEN_ALPHA,
 'calibration_claim_passed_adjusted_family':bool(confirmed_cal),
 'incremental_retrieval_claim_passed_adjusted_family':bool(confirmed_routing),
 'joint_privacy_utility_coldstart_and_retrieval_claim_passed':bool(confirmed_cal and confirmed_routing),
 'two_endpoint_limit':'Routing superiority requires positive effect versus BOTH BM25 margin and local ridge; no F14 retrospective selection.',
 'privacy_not_global':'Per-release epsilon=4 at primary; full grid conservative composed epsilon='+str(per_source_max_epsilon),
 'human_annotation':'none','constructed_gold':'single associated published answer, not exhaustive clinician judgments',
 'strong_baselines_must_be_reported':True,
 'frozen_holm_primary_tests':TESTS,
}
save_json(ROOT/'SCIENTIFIC_VERDICT_AND_BOUNDARIES.json',verdict)
print(primary_df[['comparison','effect_positive_favors_private','source_wins','p_exact_two_sided','holm_adjusted_p']].to_string(index=False))
print('CALIBRATION confirmed:',confirmed_cal,'RETRIEVAL confirmed:',confirmed_routing,'JOINT:',confirmed_cal and confirmed_routing)



# ============= EXPORT =============

# Automatic report and exploratory plots; never insert fake research numbers.
lines=['# Private peer calibration under cold start and privacy variation','',
       'This is a public-data automated follow-up. No new human assessment or clinical validation.',
       'Its action-gain predictor is a supervised pre-dense extension, NOT an original FedUQ bootstrap-width replication.','',
       '## Frozen development and confirmatory-family summary',
       f'- Selected peer correction alpha: **{FROZEN_ALPHA}** (zero means no incremental federation).',
       f'- Evaluated publisher/source families: **{len(TARGET_SITES)}** (not hospitals).',
       f'- Five split seeds reuse the same public documents and are NOT five independent organizations.',
       f'- Primary privacy release: epsilon = {CONFIG["primary_epsilon"]}. Full epsilon sweep with five seeds has conservative composed epsilon = {per_source_max_epsilon} per donor source.',
       '- Privacy noise is applied to BOTH public-feature-bin membership counts and clipped gain-residual sums.','',
       '| Frozen comparison | Mean benefit | Positive sources | Two-sided exact p | Holm p |',
       '|---|---:|---:|---:|---:|']
for r in TESTS:
    lines.append(f'| {r["comparison"]} | {r["effect_positive_favors_private"]:+.6f} | '
                 f'{r["source_wins"]}/{r["source_families"]} | {r["p_exact_two_sided"]:.5f} | {r["holm_adjusted_p"]:.5f} |')
lines += ['', '## Claim decision',
  f'- Calibration improvement against the two frozen controls: **{confirmed_cal}**.',
  f'- Retrieval improvement against strong local policies: **{confirmed_routing}**.',
  f'- Joint strict claim: **{bool(confirmed_cal and confirmed_routing)}**.',
  '', '## Interpretation and boundaries',
  '- Privacy utility and low-label curves in the accompanying CSVs are descriptive secondary analyses. They cannot turn a failed frozen joint claim into a success.',
  '- DP source messages expose private noisy counts and sums, not original calibration labels; raw public retrieval evidence and per-query research metrics are not DP outputs.',
  '- The use of publicly published FAQ question–answer pairs yields a single constructed relevant document per question. It is not exhaustive, independently judged clinical retrieval.',
  '- A batch selection policy with a 50% dense-action quota does not establish real-world saved latency without an end-to-end deployment.',
  '- The original post-dense uncertainty routing contribution must be evaluated separately. This notebook tests a supervised pre-dense method.',
  '', '## Output navigation',
  '- `FROZEN_FOUR_COMPARISONS.csv`: site-level exact sign flips, effect signs, Holm correction and bootstrap intervals',
  '- `PRIVACY_UTILITY_COLDSTART_SWEEP.csv`: epsilon × local-label × budget curves (secondary)',
  '- `SOURCE_LEVEL_PRIVACY_LABEL_BUDGET_GRID.csv`: all methods with repeated seeds and equal dense-call counts',
  '- `PRIMARY_QUERY_LEVEL_MATCHED_BUDGET.csv.gz`: paired primary test actions and query-level scores',
  '- `DP_NOISY_MESSAGE_LEDGER.csv` and `PRIVACY_ACCOUNTING_AND_SCOPE.json`: scoped record-level DP releases and conservative composition',
  '- `FROZEN_POLICY_CHOICE.json`: pre-test correction weight and public development score',
]
(ROOT/'START_HERE_SCIENTIFIC_VERDICT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

try:
    import matplotlib.pyplot as plt
    for outcome,methods,name in [
      ('equal_source_gain_MSE',['dp_private_peer','local_bin_no_peers','dp_shuffled_peer','nonprivate_peer'], 'MSE_vs_local_labels'),
      ('equal_source_nDCG10',['anchored_dp_private','bm25_margin','local_ridge_or_public_fallback','dp_private_peer'], 'nDCG_vs_local_labels')]:
        ss=SWEEP[(SWEEP.epsilon==CONFIG['primary_epsilon']) & (SWEEP.budget==CONFIG['primary_budget'])]
        fig,ax=plt.subplots(figsize=(8,4.5))
        for m in methods:
            data=ss[ss.method==m].sort_values('nlocal')
            if data[outcome].notna().any():ax.plot(data.nlocal,data[outcome],marker='o',label=m)
        ax.set_xlabel('Number of local labeled calibration queries');ax.set_ylabel(outcome)
        ax.set_title('Automated source-equal cold-start evaluation (exploratory)')
        ax.legend(loc='best',fontsize=7);ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(ROOT/(name+'.png'),dpi=145);plt.close(fig)
    ss=SWEEP[(SWEEP.nlocal==CONFIG['primary_calibration_labels']) & (SWEEP.budget==CONFIG['primary_budget'])]
    fig,ax=plt.subplots(figsize=(8,4.5))
    for m in ['dp_private_peer','local_bin_no_peers','dp_shuffled_peer','nonprivate_peer']:
        tt=ss[ss.method==m].sort_values('epsilon')
        ax.plot(tt.epsilon,tt.equal_source_gain_MSE,marker='o',label=m)
    ax.set_xscale('log');ax.set_xlabel('Per-release epsilon (log scale)');ax.set_ylabel('Calibration MSE')
    ax.set_title('Privacy–utility curve at one local label (descriptive)')
    ax.grid(alpha=.2);ax.legend(fontsize=7);fig.tight_layout()
    fig.savefig(ROOT/'PRIVACY_MSE_FRONTIER.png',dpi=145);plt.close(fig)
except Exception as exc:
    (ROOT/'PLOT_WARNING.txt').write_text(str(exc),encoding='utf-8')

# Recompute SHA-256 over final output files other than self-referential manifest and ZIP.
result_files=sorted(p for p in ROOT.iterdir() if p.is_file() and p.name not in ('SHA256_MANIFEST.csv',))
pd.DataFrame([{'file':p.name,'bytes':p.stat().st_size,'sha256':file_sha256(p)} for p in result_files]).to_csv(
    ROOT/'SHA256_MANIFEST.csv',index=False)
package=ROOT.parent/(CONFIG['output_name']+'.zip')
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for p in sorted(ROOT.iterdir()):
        if p.is_file():z.write(p,arcname=CONFIG['output_name']+'/'+p.name)
with zipfile.ZipFile(package) as z:
    assert z.testzip() is None
print('RESULT ZIP:',package)
print('SCIENTIFIC VERDICT:',bool(confirmed_cal and confirmed_routing),
      '(never inferred from plots or post-hoc subgroups)')

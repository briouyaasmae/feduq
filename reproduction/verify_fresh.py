"""Independent Table 6 verification from newly computed query actions and policy metrics."""
import csv,hashlib,itertools,json,math,sys
from pathlib import Path
from collections import defaultdict

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def avg(v):return math.fsum(v)/len(v)
def exact(d):
    obs=abs(avg(d));return sum(abs(avg([a*b for a,b in zip(d,s)]))>=obs-1e-12 for s in itertools.product([-1,1],repeat=len(d)))/(2**len(d))
def holm(rows,key):
    high=0.
    for i,r in enumerate(sorted(rows,key=lambda x:x['raw_p'])):
        high=max(high,min(1.,(len(rows)-i)*r['raw_p']));r[key]=high

def source_statistics(source):
    comparisons=['local5','bm25_margin','permuted_peer','bm25_ensemble_3','bm25_nqc'];out=[]
    for dataset,n in [('CQADupStack',9),('MedQuAD',8)]:
        rows=[r for r in source if r['dataset']==dataset]
        if len(rows)!=n:raise ValueError(f'{dataset}: expected {n} unique source means; got {len(rows)}')
        if len({r['source'] for r in rows})!=n:raise ValueError('Duplicate source records')
        for b in comparisons:
            d=[float(r['fed_private'])-float(r[b]) for r in rows]
            out.append(dict(dataset=dataset,baseline=b,source_count=n,fed_mean=avg([float(r['fed_private']) for r in rows]),baseline_mean=avg([float(r[b]) for r in rows]),effect=avg(d),raw_p=exact(d)))
        holm([r for r in out if r['dataset']==dataset],'holm_5_per_dataset')
    holm(out,'holm_10_pooled_sensitivity');return out

def verify(run,reference,output):
    import gzip
    run=Path(run);reference=Path(reference);output=Path(output);output.mkdir(exist_ok=True,parents=True)
    if hashlib.sha256(reference.read_bytes()).hexdigest()!='e09e4c25a494e80501519cfb9d273e63399c4132c26febac04b296d5aaf5506d':raise ValueError('Archived reference hash mismatch; do not alter references to force a match')
    expected=read(reference)
    met=read(run/'ALL_SOURCE_SEED_POLICY_METRICS.csv')
    primary=[r for r in met if r['scenario']=='coldstart' and float(r['budget'])==.5 and int(r['receiver_labels'])==5]
    seeds={17,23,41,59,83};by=defaultdict(list);qbudget=defaultdict(set)
    for r in primary:
        if not all(math.isfinite(float(r[k])) for k in ['ndcg10','dense_calls','n_queries']):raise ValueError('Nonfinite metric')
        if int(r['dense_calls'])!=math.floor(.5*int(r['n_queries'])+.5):raise ValueError('Wrong integer dense quota')
        by[(r['dataset'],r['source'],r['policy'])].append(r)
        qbudget[(r['dataset'],r['source'],r['seed'])].add((r['dense_calls'],r['n_queries']))
    if any(len(v)!=1 for v in qbudget.values()):raise ValueError('Quota/query count differs between policies')
    for key,rs in by.items():
        if len(rs)!=5 or {int(r['seed']) for r in rs}!=seeds:raise ValueError(('Missing/repeated split seed',key))
    sites=sorted({(d,s) for d,s,p in by});source=[]
    policies=sorted({p for d,s,p in by})
    for d,s in sites:
        row={'dataset':d,'source':s}
        for policy in policies:row[policy]=avg([float(r['ndcg10']) for r in by[(d,s,policy)]])
        source.append(row)
    stats=source_statistics(source)
    # Query-level recomputation: check identifiers, action counts and observed score means.
    with gzip.open(run/'PUBLIC_BENCHMARK_QUERY_DECISIONS.csv.gz','rt',newline='') as f:query=list(csv.DictReader(f))
    seen=set();acc=defaultdict(lambda:[[],0]);routes=defaultdict(dict)
    for r in query:
        key=(r['dataset'],r['source'],r['seed'],r['policy']);ident=key+(r['qid'],)
        if ident in seen:raise ValueError('Duplicate query/policy key')
        seen.add(ident);a=int(r['action_dense']);y=float(r['observed_ndcg'])
        if a not in [0,1] or not math.isfinite(y) or not (0<=y<=1+1e-12):raise ValueError('Invalid action or nDCG')
        acc[key][0].append(y);acc[key][1]+=a
        routes[(r['dataset'],r['source'],r['seed'],r['qid'])][r['policy']]=r
    primidx={(r['dataset'],r['source'],r['seed'],r['policy']):r for r in primary}
    for key,(values,calls) in acc.items():
        m=primidx[key]
        if len(values)!=int(m['n_queries']) or calls!=int(m['dense_calls']) or abs(avg(values)-float(m['ndcg10']))>1e-12:raise ValueError(('Per-query aggregation mismatch',key))
    # Every saved policy for a question must agree on the potential-outcome gain;
    # actual score differences must equal action differences times that gain.
    for key,policies_for_q in routes.items():
        base=policies_for_q['fed_private'];gain=float(base['gain_true_public_benchmark'])
        for other in policies_for_q.values():
            if abs(float(other['gain_true_public_benchmark'])-gain)>1e-12:raise ValueError('Gain differs across policies')
            delta=float(other['observed_ndcg'])-float(base['observed_ndcg'])
            action_delta=int(other['action_dense'])-int(base['action_dense'])
            if abs(delta-action_delta*gain)>1e-12:raise ValueError('Observed policy differences disagree with counterfactual gain')
    expectedidx={(r['dataset'],r['source']):r for r in expected};diff=[]
    if set(expectedidx)!=set(sites):raise ValueError('Evaluation community list differs from archived reference')
    for r in source:
        ref=expectedidx[(r['dataset'],r['source'])]
        for policy in policies:
            if policy in ref:diff.append({'dataset':r['dataset'],'source':r['source'],'policy':policy,'fresh':r[policy],'archived':float(ref[policy]),'difference':r[policy]-float(ref[policy])})
    maxdiff=max(abs(r['difference']) for r in diff)
    target=next(r for r in stats if r['dataset']=='CQADupStack' and r['baseline']=='bm25_ensemble_3')
    all_p_match=True;refstats=source_statistics(expected)
    for fresh in stats:
        ref=next(r for r in refstats if r['dataset']==fresh['dataset'] and r['baseline']==fresh['baseline'])
        for k in ['raw_p','holm_5_per_dataset','holm_10_pooled_sensitivity']:
            all_p_match &= abs(fresh[k]-ref[k])<1e-12
    aggregate_matches=all(f'{r[k]:.6f}'==f'{next(x for x in refstats if x["dataset"]==r["dataset"] and x["baseline"]==r["baseline"])[k]:.6f}' for r in stats for k in ['fed_mean','baseline_mean'])
    strict=maxdiff<=1e-10 and all_p_match
    verdict='STRICT_MATCH' if strict else 'MATCH_AT_REPORTED_PRECISION' if aggregate_matches and all_p_match else 'MISMATCH_REQUIRES_REVIEW'
    def save(name,rs):
        with (output/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    save('FRESH_SOURCE_MEANS.csv',source);save('FRESH_CONTRASTS_BOTH_HOLM_FAMILIES.csv',stats);save('FRESH_MINUS_ARCHIVED_SOURCE_MEANS.csv',diff)
    report={'status':verdict,'scope':'Fresh neural-retrieval results compared against archived references, with independent query/action and source-level checks','query_policy_rows_checked':len(query),'source_seed_policy_means_checked':len(acc),'all_source_policy_max_abs_difference':maxdiff,'all_ten_p_values_and_both_corrections_match':bool(all_p_match),'all_primary_aggregate_means_match_at_six_decimal_places':bool(aggregate_matches),'CQADupStack_private_ndcg10':target['fed_mean'],'CQADupStack_ensemble_raw_p':target['raw_p'],'CQADupStack_ensemble_holm_within':target['holm_5_per_dataset'],'CQADupStack_ensemble_holm_across':target['holm_10_pooled_sensitivity'],'expected':{'private_ndcg10':.6223835853388454,'ensemble_raw_p':.015625,'ensemble_holm_within':.03125,'ensemble_holm_across':.09375},'does_not_establish':['independent out-of-family validation','full-corpus CQADupStack performance','privacy of actual public-seeded messages','measured latency savings']}
    (output/'TABLE6_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return report
if __name__=='__main__':
    try:verify(*sys.argv[1:])
    except Exception as e:
        if len(sys.argv)>3:
            out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True);(out/'TABLE6_VERIFICATION.json').write_text(json.dumps({'status':'VERIFICATION_FAILED','error':str(e)},indent=2)+'\n')
        raise

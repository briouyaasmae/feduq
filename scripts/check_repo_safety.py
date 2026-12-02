"""Lightweight release checks (stdlib only). This is not a comprehensive security audit."""
from pathlib import Path
import json,re,sys
root=Path(__file__).resolve().parents[1]
notebooks=sorted(root.glob('notebooks/**/*.ipynb'))
assert notebooks,"Expected notebooks"
for p in notebooks:
    nb=json.loads(p.read_text(encoding='utf-8'))
    assert nb.get('nbformat')==4,(p,'not v4')
    for i,c in enumerate(nb.get('cells',[])):
        if c.get('cell_type')=='code':
            assert not c.get('outputs'),(p,i,'embedded outputs')
            source=''.join(c.get('source',[]))
            assert len(source) < 100000,(p,i,'large code cell: check for data embedding')
            assert not re.search(r'(?:EMBEDDED_DATA_B64|NUMERICAL_TRACE_ZIP_BASE64|_PAYLOAD_PARTS)\s*=\s*[\[(]',source), (p,i,'encoded numeric payload declaration')
            assert c.get('execution_count') is None,(p,i,'execution count not cleared')
        assert not c.get('attachments'),(p,i,'embedded markdown attachment')
for p in root.rglob('*'):
    if not p.is_file():continue
    if any(part.startswith('.') and part not in ('.github',) for part in p.relative_to(root).parts):continue
    assert p.suffix not in ('.zip','.tar','.parquet','.safetensors','.npy','.ckpt'),('potential data/model artifact',p)
print('PASS: source-only notebooks, no forbidden data archives; notebooks:',len(notebooks))
assert not any((root/'results'/'physical_tiers_20261023'/n).exists() for n in (
  'LOCKED_TEST_DECISIONS.csv','PER_QUERY_MEASURED_SERVING_LATENCY.csv','QUERY_NDCG10.csv','QUERY_WIDTHS.csv','RERANK_POTENTIAL_OUTCOMES_TIMING.csv','TIMED_RETRIEVAL_STAGES.csv')), 'Restricted physical query-level data included'
print('NOTE: Apache-2.0 applies to original project software; excluded datasets, models and private numerical inputs retain their own terms.')

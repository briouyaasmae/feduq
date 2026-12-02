#!/usr/bin/env python3
"""Run original code cells; change only output path assignments, not study parameters."""
import argparse, ast, hashlib, json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--output-dir');p.add_argument('--check-only',action='store_true',help='Verify local source hashes and print provenance without downloads or model imports');args=p.parse_args()
root=Path(__file__).resolve().parent
provenance=json.loads((root/'table6_provenance.json').read_text())
source=(root/'table6_original_cells.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest()==provenance['code_sha256']
notebook=root.parent/provenance['notebook']
assert hashlib.sha256(notebook.read_bytes()).hexdigest()==provenance['notebook_sha256']
if args.check_only:
    print(json.dumps({'status':'SOURCE_HASHES_PASS','provenance':provenance},indent=2));raise SystemExit(0)
if not args.output_dir:p.error('--output-dir is required unless --check-only is set')
output=Path(args.output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
class OutputPaths(ast.NodeTransformer):
    def visit_Assign(self,node):
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in ('OUT','BASE_OUT'):
                value=str(output if name=='OUT' else output.parent)
                node.value=ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(value)],keywords=[])
        return node
code=ast.fix_missing_locations(OutputPaths().visit(ast.parse(source)))
exec(compile(code,str(root/'table6_original_cells.py'),'exec'),{'__name__':'__main__'})

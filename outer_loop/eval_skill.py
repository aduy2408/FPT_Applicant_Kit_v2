#!/usr/bin/env python3
"""Evaluate a fixed JSONL case set with the kit's official runner semantics."""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import run


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def ordered_results(rows,cases):
    numbers=[row.get('number') for row in rows]
    if len(rows)!=len(cases) or any(type(number) is not int for number in numbers) or sorted(numbers)!=list(range(1,len(cases)+1)):
        raise RuntimeError(f'unmatched evaluator output: expected {len(cases)} unique numbered rows, got {len(rows)}')
    rows.sort(key=lambda row:row['number'])
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--entry',type=Path,required=True); p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--url',required=True)
    p.add_argument('--parallel',type=int,default=16); p.add_argument('--local-python',action='store_true')
    p.add_argument('--expected-model-root',required=True,help='exact model root reported by the serving endpoint')
    a=p.parse_args()
    entry=a.entry.resolve(); cases_path=a.cases.resolve(); output=a.output.resolve()
    if a.parallel<1: p.error('--parallel must be positive')
    if a.local_python: print('WARNING: --local-python executes generated code unprotected on this host.',file=sys.stderr)
    policy=run.read_policy(entry/'harness.json')
    with cases_path.open(encoding='utf8') as f: cases=[json.loads(line) for line in f if line.strip()]
    if not cases: raise ValueError('case file is empty')
    if any(c.get('track') not in ('code','math','agent') or c.get('lang') not in ('en','vi') for c in cases):
        raise ValueError('case file has invalid track or language')
    # The fixed case set itself is the pairing key; duplicate IDs are ambiguous and must not score.
    ids=[str(c['id']) if c.get('id') is not None else f"{c['problem_id']}:{c['lang']}" if c.get('problem_id') is not None else hashlib.sha256(json.dumps(c,sort_keys=True,ensure_ascii=False).encode()).hexdigest() for c in cases]
    if len(set(map(str,ids)))!=len(ids): raise ValueError('case IDs or case contents are duplicated')
    if output.exists(): raise FileExistsError(output)
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(a.url.rstrip('/')+'/v1/models',timeout=10) as response:
            models=json.load(response).get('data',[])
        serving=[m for m in models if m.get('id')=='entry' and m.get('root')==a.expected_model_root]
        if len(serving)!=1: raise RuntimeError('serving identity unavailable or does not match expected model root')
        identity={'id':serving[0]['id'],'root':serving[0]['root'],'verified':True}
    except Exception as exc:
        output.mkdir(parents=True)
        (output/'run.json').write_text(json.dumps({'mode':'skill-eval','status':'gate-failed','gate':'serving-identity','reason':f'{type(exc).__name__}: {exc}','expected_model_root':a.expected_model_root,'case_file_sha256':file_hash(cases_path),'harness_sha256':run.sha(entry/'harness.json'),'model_delta_sha256':run.sha(entry/'model.safetensors') if policy['weights']=='custom' else None},indent=2)+'\n')
        raise
    info={'mode':'skill-eval','case_file':str(cases_path),'case_file_sha256':file_hash(cases_path),
          'cases':len(cases),'case_order_sha256':hashlib.sha256(json.dumps(ids,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
          'harness_sha256':run.sha(entry/'harness.json'),'base':policy['base'],'weights':policy['weights'],
          'model_delta_sha256':run.sha(entry/'model.safetensors') if policy['weights']=='custom' else None,
          'server_url':a.url,'server_identity':identity,
          'parallel':a.parallel,'local_python':a.local_python,'runner':'run.evaluate / bench.summary',
          'command':[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],'python':sys.version,'platform':sys.platform}
    totals=run.evaluate(cases,run.Model(a.url,'entry','loops' in run.BASES[policy['base']]),policy,output,info,a.parallel,a.local_python)
    rows=[]
    with (output/'results.jsonl').open(encoding='utf8') as f:
        rows=[json.loads(line) for line in f if line.strip()]
    rows=ordered_results(rows,cases)
    if any(r.get('status') not in ('pass','wrong','timeout','invalid') for r in rows):
        raise RuntimeError('evaluation contains missing or failed result rows')
    if [r.get('track') for r in rows]!=[c['track'] for c in cases] or [r.get('lang') for r in rows]!=[c['lang'] for c in cases]:
        raise RuntimeError('evaluation result rows do not match input cases')
    if len(rows)!=len(cases): raise RuntimeError('summary omitted cases')
    print(json.dumps(totals,indent=2))
if __name__=='__main__': main()

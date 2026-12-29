#!/usr/bin/env python3
"""Evaluate one generated proxy split through the kit's unchanged runner primitives."""
import argparse, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import run
from proxy_dataset import build, manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--entry',type=Path,default=Path('.')); p.add_argument('--split',choices=['search','validation','test'],required=True)
    p.add_argument('--seed',type=int,default=243); p.add_argument('--output',type=Path,required=True); p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--name',default='entry'); p.add_argument('--parallel',type=int,default=8); p.add_argument('--local-python',action='store_true')
    a=p.parse_args(); entry=(ROOT/a.entry).resolve(); output=(ROOT/a.output).resolve()
    if a.local_python: print('WARNING: --local-python executes generated code unprotected on this host.',file=sys.stderr)
    check=subprocess.run([sys.executable,str(ROOT/'run.py'),'check','--entry',str(entry)],cwd=ROOT,text=True,capture_output=True,timeout=120)
    if check.returncode: raise SystemExit(f'official run.py check failed: {check.stderr or check.stdout}')
    policy=run.read_policy(entry/'harness.json'); cases=build(a.seed,a.split); data=manifest(a.seed,a.split)
    info={'mode':'local-proxy','split':a.split,'seed':a.seed,'dataset_version':data['version'],'dataset_hash':data['case_hash'],'cases':len(cases),
          'harness_sha256':run.sha(entry/'harness.json'),'base':policy['base'],'weights':policy['weights'],'server_identity':'operator-declared; not verifiable through kit API',
          'server_url':a.url,'server_name':a.name,'runner':'run.evaluate; unchanged protocol/grading primitives; synthetic prompts are not official practice cases',
          'command':[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],'python':sys.version,'platform':sys.platform}
    totals=run.evaluate(cases,run.Model(a.url,a.name,'loops' in run.BASES[policy['base']]),policy,output,info,a.parallel,a.local_python)
    (output/'dataset_manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({'split':'local-proxy','cases':len(cases),'hash':data['case_hash'],'score':totals['score'],'output':str(output)},indent=2))
if __name__=='__main__': main()

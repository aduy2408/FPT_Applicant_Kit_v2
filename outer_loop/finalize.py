#!/usr/bin/env python3
"""Select the highest-scoring completed search candidate and evaluate its exact exported harness."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from outer_loop.optimize import digest, now, run_check

def main():
    p=argparse.ArgumentParser(); p.add_argument('experiment',type=Path); p.add_argument('--candidate'); p.add_argument('--seed',type=int,default=243)
    p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--name',default='entry'); p.add_argument('--parallel',type=int,default=16); p.add_argument('--local-python',action='store_true')
    a=p.parse_args(); exp=(ROOT/a.experiment).resolve(); manifest=json.loads((exp/'manifest.json').read_text())
    if manifest['seed']!=a.seed: raise SystemExit('final evaluation must use the campaign seed')
    ranked=[]
    for cid in manifest['candidates']:
        run=exp/'candidates'/cid/'runs'/f'search-{a.seed}'
        if (run/'status.txt').is_file() and (run/'status.txt').read_text().strip()=='complete' and (run/'summary.json').is_file():
            ranked.append((float(json.loads((run/'summary.json').read_text())['score']),cid))
    if a.candidate:
        ranked=[x for x in ranked if x[1]==a.candidate]
    if not ranked: raise SystemExit('no completed candidate available; run baseline and candidate evaluations first')
    score,cid=max(ranked,key=lambda x:x[0]); source=exp/'candidates'/cid; dest=exp/'final'
    dest.mkdir(exist_ok=False); shutil.copyfile(source/'harness.json',dest/'harness.json')
    harness=json.loads((dest/'harness.json').read_text()); check=run_check(dest)
    (dest/'check.stdout.log').write_text(check.stdout); (dest/'check.stderr.log').write_text(check.stderr)
    if check.returncode: raise SystemExit('official run.py check rejected exported harness')
    dump={'candidate':cid,'search_score':score,'harness_sha256':digest(harness),'base':harness['base'],'base_revision':json.loads((source/'lineage.json').read_text()).get('base_revision'),'selected_at':now(),'selection':'highest official weighted practice score among completed candidates; one whole harness, no per-track routing','seed':a.seed}
    (dest/'lineage.json').write_text(json.dumps(dump,indent=2)+'\n')
    (dest/'REPORT.md').write_text(f"# Final harness report\n\nSelected candidate: `{cid}` (search practice score {score}).\n\nBase: `{harness['base']}`. Harness SHA-256 (canonical JSON): `{dump['harness_sha256']}`. Data seed: `{a.seed}`.\n\nThis is the highest observed score among completed candidates, not evidence of generalization. The practice tasks share a small set of public families; the data seed does not change model sampling seeds. Search selection can overfit. No private/test cases or per-track routing were used.\n\nExternal proposer: `{manifest.get('proposer')}`. See experiment manifest and candidate lineage for assistance and provenance.\n",encoding='utf8')
    output=dest/f'runs-final-{a.seed}'
    command=[sys.executable,str(ROOT/'run.py'),'practice','--entry',str(dest),'--seed',str(a.seed),'--output',str(output),'--url',a.url,'--name',a.name,'--parallel',str(a.parallel)]
    if a.local_python: command.append('--local-python')
    started=now()
    result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=3700)
    (dest/'stdout.log').write_text(result.stdout); (dest/'stderr.log').write_text(result.stderr)
    (dest/'invocation.json').write_text(json.dumps({'command':command,'exit_code':result.returncode,'server_identity':'operator-declared; not verifiable through kit API','started_at':started,'finished_at':now(),'python':sys.version},indent=2)+'\n')
    if result.returncode:
        with (dest/'REPORT.md').open('a') as report: report.write(f'\nExact-harness evaluation failed (exit {result.returncode}); see `stderr.log` and preserved runner artifacts.\n')
        raise SystemExit(f'final exact-harness evaluation failed; inspect {dest}')
    final_summary=json.loads((output/'summary.json').read_text())
    with (dest/'REPORT.md').open('a') as report:
        report.write(f"\nExact exported-harness practice score: {final_summary['score']} (same public practice seed {a.seed}).\n")
        report.write(f"Track rates: `{json.dumps(final_summary.get('tracks',{}),sort_keys=True)}`; language rates: `{json.dumps(final_summary.get('languages',{}),sort_keys=True)}`.\n")
        report.write(f"Runner outputs: `{output}`. This is practice-only evidence, not private-set performance.\n")
    print(json.dumps({'candidate':cid,'final_harness':str(dest/'harness.json'),'score':final_summary['score'],'results':str(output)},indent=2))
if __name__=='__main__': main()

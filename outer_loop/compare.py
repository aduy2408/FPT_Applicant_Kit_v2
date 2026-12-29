#!/usr/bin/env python3
"""Compare two completed official-kit results.jsonl files on matched cases."""
import argparse, json
from collections import defaultdict
from pathlib import Path

def load(path):
    rows={}
    for line in Path(path).read_text(encoding='utf8').splitlines():
        row=json.loads(line); key=(row.get('number'),row.get('track'),row.get('lang'),row.get('family'))
        if key in rows: raise ValueError(f'duplicate case key {key} in {path}')
        rows[key]=row
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('baseline',type=Path); p.add_argument('candidate',type=Path); p.add_argument('--output',type=Path)
    a=p.parse_args(); base,cand=load(a.baseline),load(a.candidate); common=base.keys()&cand.keys(); groups=defaultdict(lambda:{'cases':0,'wins':0,'losses':0,'ties':0,'token_delta':0,'seconds_delta':0,'evidence':[]})
    for key in sorted(common):
        b,c=base[key],cand[key]; g=groups[(key[1],key[2])]; g['cases']+=1
        win=int(c.get('passed',0))-int(b.get('passed',0)); g['wins' if win>0 else 'losses' if win<0 else 'ties']+=1
        g['token_delta']+=c.get('tokens',0)-b.get('tokens',0); g['seconds_delta']+=c.get('seconds',0)-b.get('seconds',0)
        if win: g['evidence'].append({'case':key[0],'family':key[3],'baseline_status':b.get('status'),'candidate_status':c.get('status'),'baseline_trace':f'{a.baseline}#{key[0]}','candidate_trace':f'{a.candidate}#{key[0]}'})
    out={'matched_cases':len(common),'baseline_only':len(base.keys()-cand.keys()),'candidate_only':len(cand.keys()-base.keys()),'groups':{f'{t}/{l}':v for (t,l),v in sorted(groups.items())},'interpretation':'Matched practice outcomes are descriptive, not causal; same data seed does not control model sampling trajectories.'}
    text=json.dumps(out,indent=2,ensure_ascii=False)+'\n'
    if a.output: a.output.write_text(text,encoding='utf8')
    else: print(text,end='')
if __name__=='__main__': main()

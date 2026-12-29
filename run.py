"""Practice and official runner. Talks to a vLLM server and never runs applicant code outside the sandbox. Python 3.11+.

  python run.py check                         validate entry/harness.json
  python run.py lock                          write bases.json with the current revision of every model in BASES
  python run.py serve                         start vLLM for the entry (Linux, NVIDIA GPU, vLLM installed)
  python run.py practice --output trial_01    score the public practice cases against the running server
  python run.py export --model DIR            turn a merged fine-tuned model into entry/model.safetensors
"""
import argparse
import hashlib
import http.client
import json
import os
import random
import re
import struct
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sandbox
from bench import (
    CASE_TOKENS,
    EMPTY,
    LAST_CALL,
    LAST_WRITE,
    MAX_TURNS,
    NO_TOOLS,
    PYTHON_HINTS,
    PYTHON_SECONDS,
    TRACKS,
    UNREADABLE,
    grade,
    integer,
    practice,
    program,
    same,
    summary,
    tools,
    use,
)

PARAMETER_LIMIT=5_000_000_000            # strictly fewer parameters than this
CONTEXT=32768
RUN_SECONDS=3600                         # a whole run takes at most an hour on a free DGX Spark
QWEN=['--tool-call-parser','hermes','--reasoning-parser','qwen3']
QWEN35=['--tool-call-parser','qwen3_coder','--reasoning-parser','qwen3','--limit-mm-per-prompt','{"image":0,"video":0}']
# Recommended open-weight models with their serving options. "loops" is the largest loop count of a looped model.
BASES={'nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16':dict(loops=4,options=['--tool-call-parser','qwen3_coder','--reasoning-parser','nemotron_v3',
                '--hf-overrides','{"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "last_loop"}']),
       'Qwen/Qwen3.5-4B':dict(options=QWEN35),'Qwen/Qwen3.5-2B':dict(options=QWEN35),
       'Qwen/Qwen3-1.7B':dict(options=QWEN),
       'openbmb/MiniCPM5-2B':dict(options=['--tool-call-parser','minicpm5','--reasoning-parser','qwen3'])}
FIELDS={'system':str,'python':bool,'think':bool,'loops':int,'temperature':float,'top_p':float,'turn_tokens':int,'reserve':int,'samples':int,'review':str}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def unique(pairs):
    require(len(dict(pairs))==len(pairs),'duplicate JSON key')
    return dict(pairs)

def read_policy(path):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=64000,'bad harness file')
    p=json.loads(path.read_text(encoding='utf8'),object_pairs_hook=unique)
    require(type(p)==dict and set(p)=={'base','weights',*TRACKS},'harness needs exactly: base, weights, code, math, agent')
    require(type(p['base'])==str and p['base'] in BASES,f"{str(p['base'])[:100]} is not installed on the evaluation server. Ask us to add it before you submit, see RULES.md"); require(p['weights'] in ('base','custom'),'weights: base or custom')
    for t in TRACKS:
        q=p[t]
        require(type(q)==dict and set(q)==set(FIELDS),f'{t}: needs exactly the fields {", ".join(FIELDS)}')
        for k,kind in FIELDS.items(): require(type(q[k])==kind or (kind==float and type(q[k])==int),f'{t}.{k}: wrong type')
        require(len(q['system'])<=8000 and len(q['review'])<=2000,f'{t}: text too long')
        require('<|' not in q['system']+q['review'],f'{t}: the marker <| is reserved')
        require(0<=q['temperature']<=2 and 0<q['top_p']<=1,f'{t}: temperature 0-2, top_p above 0 and up to 1')
        require(1<=q['loops']<=BASES[p['base']].get('loops',1),f'{t}.loops: not available for this base')
        require(1<=q['samples']<=(1 if t=='agent' else 16),f'{t}.samples: 1-16, and 1 for agent')  # pyright: ignore[reportOperatorIssue, reportIndexIssue]
        require(q['turn_tokens']>=1 and 0<=q['reserve']<CASE_TOKENS//q['samples'],f'{t}: bad turn_tokens or reserve')  # pyright: ignore[reportOperatorIssue, reportIndexIssue]
    return p

# ---------------------------------------------------------------- weights
def header(path):
    """Tensor names, shapes and types of a safetensors file, without loading it."""
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; require(n<100_000_000,'bad safetensors header'); h=json.loads(f.read(n))
    h.pop('__metadata__',None)
    return {k:(tuple(v['shape']),v['dtype']) for k,v in h.items()}

def count(shapes):
    total=0
    for shape in shapes:
        n=1
        for d in shape: n*=d
        total+=n
    return total

def snapshot(base,lock):
    from huggingface_hub import snapshot_download
    rev=json.loads(Path(lock).read_text())[base]; require(re.fullmatch('[0-9a-f]{40}',rev),'need an immutable commit')
    return Path(snapshot_download(base,revision=rev,token=False,allow_patterns=['*.json','*.safetensors','*.txt','*.jinja']))

def base_tensors(folder):
    t={}
    for f in sorted(folder.glob('*.safetensors')): t.update({k:(f,*v) for k,v in header(f).items()})
    return t

def check_weights(entry,folder):
    """Custom weights hold any subset of the base's tensors, under the base's names and shapes, in FP16, BF16 or the type of the base."""
    base=base_tensors(folder); n=count(v[1] for v in base.values()); require(n<PARAMETER_LIMIT,'base has too many parameters')
    path=entry/'model.safetensors'
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=2.1*PARAMETER_LIMIT,'missing or oversized model.safetensors')
    mine=header(path); require(mine and set(mine)<=set(base),f'unknown tensors: {sorted(set(mine)-set(base))[:3]}')
    for k,(shape,kind) in mine.items(): require(shape==base[k][1] and kind in ('F16','BF16',base[k][2]),f'shape or type of {k}')
    return n,len(mine)

def serving_folder(entry,folder,dest):
    """The base checkpoint with the entry's tensors swapped in. Configuration, tokenizer and chat template always come from the base."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    part=dest.with_suffix('.part'); part.mkdir(parents=True); mine=safe_open(str(entry/'model.safetensors'),framework='pt'); names=set(mine.keys())
    for f in folder.iterdir():
        if f.suffix!='.safetensors': (part/f.name).write_bytes(f.read_bytes()); continue
        with safe_open(str(f),framework='pt') as g:
            save_file({k:(mine.get_tensor(k).to(g.get_tensor(k).dtype) if k in names else g.get_tensor(k)) for k in g.keys()},str(part/f.name),metadata={'format':'pt'})
    part.rename(dest)

def export(model_dir,entry,folder):
    """Save the tensors that differ from the base. model_dir: a merged model saved as safetensors under the base's or Transformers' names."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    base=base_tensors(folder); out={}; strip=lambda k:k.replace('model.language_model.','model.'); alias={strip(k):k for k in base}
    for f in sorted(Path(model_dir).glob('*.safetensors')):
        with safe_open(str(f),framework='pt') as g:
            for k in g.keys():
                name=alias.get(strip(k))
                if name is None: require(k=='lm_head.weight','unknown tensor '+k); continue      # output head tied to the embeddings
                with safe_open(str(base[name][0]),framework='pt') as b: old=b.get_tensor(name)
                new=g.get_tensor(k).to(old.dtype); require(new.shape==old.shape,'shape of '+k); require(bool(torch.isfinite(new).all()),'non-finite values in '+k)
                if not torch.equal(new,old): out[name]=new.contiguous()
    require(out,'nothing differs from the base'); Path(entry).mkdir(exist_ok=True)
    save_file(out,str(Path(entry)/'model.safetensors'),metadata={'format':'pt'}); print(f'{len(out)} changed tensors, {count(v.shape for v in out.values()):,} parameters')

def serve_command(base,folder,port,cache,share,dtype='bfloat16',parallel=32,name='entry'):
    return ['vllm','serve',str(folder),'--served-model-name',name,'--host','127.0.0.1','--port',str(port),'--dtype',dtype,'--max-model-len',str(CONTEXT),
            '--generation-config','vllm','--gpu-memory-utilization',str(share),'--kv-cache-memory-bytes',cache,'--max-num-seqs',str(max(32,parallel)),'--enable-auto-tool-choice',*BASES[base]['options']]

# ---------------------------------------------------------------- one conversation with the model
LOCAL=urllib.request.build_opener(urllib.request.ProxyHandler({}))      # the model server is never behind a proxy
FAILURES=(OSError,ValueError,http.client.HTTPException)

class Refused(ValueError):
    """The server works, but cannot process this one request."""

class Model:
    def __init__(self,url,name='entry',looped=False): self.url,self.name,self.looped,self.broken=url.rstrip('/'),name,looped,''
    def send(self,body,seconds):
        req=urllib.request.Request(self.url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
        with LOCAL.open(req,timeout=seconds) as f: d=json.load(f)
        return d['choices'][0]['message'],d['usage']['completion_tokens'],d['choices'][0]['finish_reason']=='length'
    def reply(self,messages,offered,q,think,budget,seed,deadline):
        """-> (message, generated tokens, cut off at the budget)"""
        body=dict(model=self.name,messages=messages,max_tokens=budget,temperature=q['temperature'],top_p=q['top_p'],seed=seed,chat_template_kwargs=dict(enable_thinking=think))
        if offered: body['tools']=offered
        if self.looped: body['vllm_xargs']=dict(num_loops=q['loops'])
        for pause in (2,10,30,0):
            left=deadline-time.monotonic()
            if left<=0: raise TimeoutError
            if self.broken: raise RuntimeError(self.broken)
            try: return self.send(body,left)
            except urllib.error.HTTPError as e:
                with e: why=f"server error {e.code}: {e.read().decode('utf8','replace')[:300]}"
                if e.code==400 and 'context' in why.lower(): raise OverflowError('context limit')
                if e.code<500: break
            except FAILURES as e:
                if isinstance(e,TimeoutError) or isinstance(getattr(e,'reason',None),TimeoutError): raise TimeoutError
                why=f'no connection to the model server: {e!r}'
            time.sleep(pause*random.uniform(.5,1.5))                 # so that many cases do not all try again at the same moment
        raise Refused(why) if self.alive() else RuntimeError(why)     # a dead server voids the run
    def alive(self):
        """Does the server answer? vLLM answers this address at once, also while many requests wait."""
        try:
            with LOCAL.open(self.url+'/health',timeout=60): return True
        except urllib.error.HTTPError as e:
            with e: return e.code<500                                # another server may not know the address
        except FAILURES: return False
    def works(self):
        """Can the server still write a token?"""
        try: return bool(self.send(dict(model=self.name,messages=[dict(role='user',content='Hi')],max_tokens=1),120))
        except (*FAILURES,LookupError,TypeError): return False

def wash(x):
    """Broken characters (lone surrogates) in a reply cannot be sent back to the server."""
    if type(x)==str: return x.encode('utf8','replace').decode('utf8')
    if type(x)==list: return [wash(v) for v in x]
    return {wash(k):wash(v) for k,v in x.items()} if type(x)==dict else x

class Conversation:
    """One attempt at a case, within its own token budget."""
    def __init__(self,model,c,q,budget,seed,deadline,local,clock):
        self.model,self.c,self.q,self.budget,self.seed,self.deadline,self.local,self.clock=model,c,q,budget,seed,deadline,local,clock; prompt=c['prompt']
        self.offered=[t for t in tools(c) if q['python'] or t['function']['name']!='python']
        if not q['python']:
            for hint in PYTHON_HINTS: prompt=prompt.replace(hint,'')
        self.log=[dict(role='system',content=q['system'])] if q['system'] else []; self.ask(prompt)
        self.used=0; self.trace=[]; self.state={}
    def ask(self,text): self.log.append(dict(role='user',content=text))
    def said(self,text,thought='',**calls): self.log.append(dict(role='assistant',content=text,**(dict(reasoning=thought) if thought else {}),**calls))
    def python(self,code):
        if self.clock[0]>=PYTHON_SECONDS: return f'error: no script time left ({PYTHON_SECONDS} seconds for all scripts of a task)'
        text,seconds=sandbox.run_script(code,self.local); self.clock[0]+=seconds; return text
    def close(self,text=''):
        """Asks for the final reply. Chat templates drop the reasoning before a new user message, so it is repeated as notes."""
        notes='\n'.join(x for x in (*(s['reasoning'] for s in self.trace),text) if x.strip())
        if notes: self.said('Notes so far:\n'+notes[-24000:])
        self.ask((LAST_WRITE if self.c['track']=='agent' else LAST_CALL)[self.c['lang']])
    def forget(self):
        """The context is full: drops the older half of the long tool results."""
        old=[m for m in self.log if m['role']=='tool' and len(m['content'])>300]
        if not old: raise OverflowError('context limit')
        for m in old[:(len(old)+1)//2]: m['content']='[removed: the context is full]'
    def play(self):
        q=self.q; last=False; review=q['review']; agent=self.c['track']=='agent'
        for turn in range(MAX_TURNS):
            left=self.budget-self.used
            if not last and (left<=q['reserve'] or turn==MAX_TURNS-1 and not agent): last=True; self.close()
            room=left if last else min(q['turn_tokens'],left-q['reserve'])
            if room<1: raise OverflowError('token budget used up')
            while True:
                try: m,n,cut=self.model.reply(self.log,self.offered,q,q['think'] and not last,room,self.seed+turn,self.deadline); break
                except OverflowError: self.forget()
            self.used+=n; text,thought=wash(m.get('content') or ''),wash(m.get('reasoning') or m.get('reasoning_content') or ''); calls=[]
            for x in m.get('tool_calls') or []:
                name,raw=x['function']['name'],x['function']['arguments']
                try:
                    args=json.loads(raw)
                    if wash(args)!=args: args=wash(args); raw=json.dumps(args,ensure_ascii=False)
                except (TypeError,ValueError,RecursionError): args,raw=None,'{}'
                calls.append((x['id'],name,raw,args))
            if cut: calls=calls[:-1]                                 # the last call of a cut reply can be incomplete
            step=dict(turn=turn,tokens=n,cut=cut,reasoning=thought,text=text,calls=[(name,raw) for _,name,raw,_ in calls],results=[]); self.trace.append(step)
            if calls:
                self.said(text,thought,tool_calls=[dict(id=i,type='function',function=dict(name=name,arguments=raw)) for i,name,raw,_ in calls])
                for i,name,_,args in calls:
                    if time.monotonic()>self.deadline: raise TimeoutError
                    result=use(self.c,self.state,name,args,self.python if q['python'] else None); step['results'].append(result)
                    self.log.append(dict(role='tool',tool_call_id=i,content=result))
            if cut and not last: last=True; self.close('' if calls else text); continue
            if calls: continue
            if last: return text
            again=EMPTY if not text.strip() else (UNREADABLE if self.offered else NO_TOOLS) if '<tool_call>' in text else None
            if not again and not review: return text
            self.said(text if text.strip() else 'Notes so far:\n'+thought[-24000:],thought)
            if again: self.ask(again[self.c['lang']])
            else: self.ask(review); review=''
        raise OverflowError('turn limit')

def attempt(c,model,q,number,deadline,local):
    """Plays one case, picks an answer and grades it."""
    start=time.monotonic(); n=q['samples']; clock=[0]                 # script time used by all samples together
    talks=[Conversation(model,c,q,CASE_TOKENS//n,1000*number+50*i,deadline,local,clock) for i in range(n)]; status='invalid'; why=''
    solution=lambda text,inputs,seconds: sandbox.run_solution(text,inputs,seconds,local)
    def one(t):
        try: return t.play()
        except (OverflowError,ValueError,TimeoutError) as e: return e
    try:
        if n==1: texts=[one(talks[0])]
        else:
            with ThreadPoolExecutor(n) as pool: texts=list(pool.map(one,talks))
        good=[(t,x) for t,x in zip(talks,texts) if type(x)==str]
        if not good:
            if c['track']!='agent' or isinstance(texts[0],TimeoutError): raise texts[0]
            why=str(texts[0]); good=[(talks[0],'')]                  # the recorded decisions count, even if the closing message is missing
        if n>1: good=[choose(c,good,solution)]
        status='pass' if grade(c,good[0][1],good[0][0].state,solution) else 'wrong'
    except TimeoutError: status='timeout'
    except (ValueError,OverflowError) as e: why=str(e)
    refused=[str(x) for x in texts if isinstance(x,Refused)]
    if refused and status!='pass': status,why='refused',refused[0]   # counts as failed, but the cause may be ours: see settle and RULES.md
    return dict(number=number,track=c['track'],lang=c['lang'],family=c.get('family'),status=status,why=why,passed=int(status=='pass'),tokens=sum(t.used for t in talks),
                turns=sum(len(t.trace) for t in talks),calls=sum(len(s['calls']) for t in talks for s in t.trace),seconds=round(time.monotonic()-start,1)),[t.trace for t in talks]

def choose(c,good,solution):
    """Several samples. Math: the most common integer. Code: the first program that passes the examples in the task."""
    if c['track']=='math':
        votes=[]
        for _,x in good:
            try: votes.append(integer(x))
            except ValueError: votes.append(None)
        best=Counter(v for v in votes if v is not None).most_common(1)
        return next(g for g,v in zip(good,votes) if v==best[0][0]) if best else good[0]
    for g in good:
        try: out=solution(program(g[1]),[a for a,_ in c['shown']],10)
        except ValueError: continue
        if len(out)==len(c['shown']) and all(same(x,y) for x,(_,y) in zip(out,c['shown'])): return g
    return good[0]

def settle(rows,model):
    """No score if our own system failed. After refused or timed-out requests the server has to show that it still works."""
    broken=getattr(model,'broken','')
    if not broken and any(r['status'] in ('refused','timeout') for r in rows) and not getattr(model,'works',lambda:True)(): broken='the model server no longer answers'
    if broken: raise RuntimeError('No score: a technical failure ended this run. '+broken)

def evaluate(cases,model,policy,dest,info,parallel=16,local=False,quiet=False):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False); (dest/'run.json').write_text(json.dumps(info,indent=2)); write=threading.Lock(); start=time.monotonic()
    with (dest/'results.jsonl').open('x',encoding='utf8',errors='replace') as stream:
        def one(item):
            number,c=item
            try: row,trace=attempt(c,model,policy[c['track']],number,start+RUN_SECONDS,local)
            except Exception as e:                                   # our own system failed. The other cases stop at their next request
                model.broken=getattr(model,'broken','') or f'{type(e).__name__}: {e}'
                row,trace=dict(number=number,track=c['track'],lang=c['lang'],family=c.get('family'),status='error',why=f'{type(e).__name__}: {e}',passed=0,tokens=0,turns=0,calls=0,seconds=0),[traceback.format_exc()]
            with write:
                if not quiet: print(f"{row['number']:3} {row['track']:5} {row['lang']} {row['status']:7} {row['tokens']:6} tokens {row['turns']:2} replies {row['calls']:2} tool calls {row['seconds']:6.0f} s  {row['why']}",flush=True)
                stream.write(json.dumps(dict(**row,trace=trace),ensure_ascii=False)+'\n'); stream.flush()
            return row
        with ThreadPoolExecutor(parallel) as pool: rows=list(pool.map(one,enumerate(cases,1)))
    settle(rows,model)
    totals=dict(**summary(rows),minutes=round((time.monotonic()-start)/60,1)); (dest/'summary.json').write_text(json.dumps(totals,indent=2))
    if not quiet: print(json.dumps(totals,indent=2))
    return totals

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action',choices=['check','lock','serve','practice','official','export'])
    p.add_argument('--entry',type=Path,default=Path('entry')); p.add_argument('--lock',default='bases.json'); p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--seed',type=int,default=243,help='practice data seed'); p.add_argument('--seed-file',default='cohort.txt',help='official runs only')
    p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--port',type=int,default=8000); p.add_argument('--parallel',type=int,default=16,help='cases at the same time; official runs use 36'); p.add_argument('--name',default='entry',help='name of the model on the server')
    p.add_argument('--cache',default='8G',help='serve: size of the attention cache'); p.add_argument('--memory-share',type=float,default=.3,help='serve: share of GPU memory that must be free')
    p.add_argument('--dtype',default='bfloat16',choices=['bfloat16','float16'],help='serve: float16 only for older GPUs without bfloat16; official runs use bfloat16')
    p.add_argument('--local-python',action='store_true',help='practice without Docker: the Python tool runs unprotected on this machine'); p.add_argument('--model',type=Path,help='export: merged model folder')
    a=p.parse_args()
    if a.action=='lock':
        from huggingface_hub import model_info
        with open(a.lock,'x') as f: json.dump({b:model_info(b,token=False).sha for b in BASES},f,indent=2)
        return
    policy=read_policy(a.entry/'harness.json'); base=policy['base']
    if a.action=='check':
        require((a.entry/'model.safetensors').exists()==(policy['weights']=='custom'),'"weights" must be "custom" if the entry has a model.safetensors, and "base" if not')
        return print('Harness OK:',base,'with',policy['weights'],'weights')
    if a.action=='export': return export(a.model,a.entry,snapshot(base,a.lock))
    if a.action=='serve':
        folder=snapshot(base,a.lock)
        if policy['weights']=='custom':
            n,changed=check_weights(a.entry,folder); digest=sha(a.entry/'model.safetensors'); dest=Path('serving')/digest[:16]
            if not dest.exists(): serving_folder(a.entry,folder,dest)
            folder=dest; print(f'{n:,} parameters, {changed} tensors from the entry, sha256 {digest}',flush=True)
        os.environ.update(HF_HUB_OFFLINE='1',VLLM_NO_USAGE_STATS='1'); cmd=serve_command(base,folder,a.port,a.cache,a.memory_share,a.dtype,a.parallel,a.name); print(' '.join(cmd),flush=True); os.execvp(cmd[0],cmd)
    if a.action=='official':
        require(not a.local_python,'official runs need the Docker sandbox')
        from private import heldout
        seed=Path(a.seed_file).read_text().strip(); require(len(seed)>=32,'freeze a private cohort seed'); cases=heldout(seed)
    else: cases=practice(a.seed)
    info=dict(mode=a.action,base=base,weights=policy['weights'],harness=sha(a.entry/'harness.json'),parallel=a.parallel,cases=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest())
    if policy['weights']=='custom': info['model']=sha(a.entry/'model.safetensors')
    evaluate(cases,Model(a.url,a.name,'loops' in BASES[base]),policy,a.output,info,a.parallel,a.local_python)

if __name__=='__main__': main()

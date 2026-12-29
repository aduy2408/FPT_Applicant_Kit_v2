"""Checks of the runner, the tools and the grading, without a GPU, a server or Docker. Run: python -m unittest test_public"""
import copy, importlib.util, json, os, tempfile, threading, time, unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import bench, run, sandbox

Q=dict(system='',python=True,think=True,loops=1,temperature=1.0,top_p=.95,turn_tokens=12288,reserve=1024,samples=1,review='')
CASES=bench.practice()
def call(name,args,i=0): return dict(id=f'c{i}',type='function',function=dict(name=name,arguments=json.dumps(args)))

class Fake:
    """Plays a list of replies: (text, tool calls, tokens, cut)"""
    def __init__(self,script): self.script=list(script); self.seen=[]
    def reply(self,messages,offered,q,think,budget,seed,deadline):
        self.seen.append(dict(messages=copy.deepcopy(messages),tools=[t['function']['name'] for t in offered],think=think,budget=budget))
        text,calls,n,cut=self.script.pop(0)
        return dict(content=text,tool_calls=calls,reasoning='thinking'),n,cut
class Perfect:
    """Knows every answer: reads one record, then decides"""
    def __init__(self,cases): self.by={c['prompt']:c for c in cases}
    def reply(self,messages,offered,q,think,budget,seed,deadline):
        c=self.by[messages[0]['content']]
        if c['track']=='math': return dict(content=f'So the answer is\n{c["answer"]}'),50,False
        if c['track']=='code':
            table=json.dumps([[a,y] for a,y in c['tests']+c['shown']])
            return dict(content=f'```python\nimport json\nT=json.loads({table!r})\ndef solve(*a):\n    return next(y for x,y in T if x==list(a))\n```'),50,False
        if len(messages)==1: return dict(content='',tool_calls=[call('read',dict(key=next(iter(c['records']))))]),50,False
        if len(messages)==3: return dict(content='',tool_calls=[call('write',dict(key=k,value=v),i) for i,(k,v) in enumerate(c['goal'].items())]),50,False
        return dict(content='Done.'),50,False
def play(c,script,**q): m=Fake(script); row,trace=run.attempt(c,m,dict(Q,**q),1,time.monotonic()+60,True); return row,m,trace[0]
MATH=next(c for c in CASES if c['track']=='math'); AGENT=next(c for c in CASES if c['track']=='agent'); CODE=next(c for c in CASES if c['track']=='code')

class Grading(unittest.TestCase):
    def test_practice_set(self):
        self.assertEqual(len(CASES),18); self.assertEqual({(c['track'],c['lang']) for c in CASES},{(t,l) for t in bench.TRACKS for l in ('en','vi')})
        self.assertEqual(json.dumps(CASES),json.dumps(bench.practice())); self.assertNotEqual(json.dumps(CASES),json.dumps(bench.practice(7)))
    def test_perfect_model_scores_100(self):
        with tempfile.TemporaryDirectory() as d:
            t=run.evaluate(CASES,Perfect(CASES),{k:Q for k in bench.TRACKS},Path(d)/'out',{},8,True,True); self.assertEqual(t['score'],100); self.assertEqual(t['outcomes'],{'pass':18})
            self.assertEqual(len((Path(d)/'out'/'results.jsonl').read_text().splitlines()),18)
    def test_integer(self):
        for ok in ('12','x\n12','a\n**12**','\\boxed{12}','$12$','+12','12.','$$\\boxed{12}$$','**$12$**.','$$\n\\boxed{12}\n$$','```\n12\n```'): self.assertEqual(bench.integer(ok),12)
        self.assertEqual(bench.integer('-3'),-3)
        for bad in ('','twelve','12 cases','1,200','x = 12','12.5','$$','12 cases\n$$'): self.assertRaises(ValueError,bench.integer,bad)
    def test_same(self):
        self.assertTrue(bench.same([1,'a'],[1,'a'])); self.assertTrue(bench.same(.1+.2,.3)); self.assertFalse(bench.same(True,1)); self.assertFalse(bench.same([1],[1,2])); self.assertFalse(bench.same({'error':'KeyError'},3)); self.assertTrue(bench.same(5.0,5)); self.assertFalse(bench.same(5000001.0,5000000))
    def test_code(self):
        f=lambda body: play(CODE,[(f'Here.\n```python\n{body}\n```',None,10,False)])[0]['status']
        self.assertEqual(f('def solve(*a):\n    return 0'),'wrong'); self.assertEqual(f('def other(): pass'),'wrong'); self.assertEqual(f('def solve(:'),'wrong')
        self.assertEqual(play(CODE,[('no code',None,10,False)])[0]['status'],'invalid')
    def test_code_block(self):
        F,code='```','def solve(n):\n    return n'
        for text in (f'{F}python\n{code}\n{F}',f'{F}text\nab\n{F}\nso\n{F}python\n{code}\n{F}',f'{F}python3\n{code}\n{F}\nIt prints\n{F}\n5\n{F}',f'1. Code\n   {F}Python\n   def solve(n):\n       return n\n   {F}',f'{F}python\r\ndef solve(n):\r\n    return n\r\n{F}',f'Here: {F}py\n{code}\n{F}',f'{F}python\n{code}'):
            self.assertEqual(bench.program(text),code)
        t=time.time(); self.assertRaises(ValueError,bench.program,'```x'+' '*300000); self.assertLess(time.time()-t,1)
class Tools(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('numpy'),'numpy is not installed here')
    def test_solution_runs_like_a_script(self):
        code='from __future__ import annotations\nfrom dataclasses import dataclass\nimport numpy as np\n@dataclass\nclass Node:\n    left: Node\ndef solve(n):\n    Node(None)\n    return [np.int64(n),np.arange(2),n/2]'
        self.assertEqual(sandbox.run_solution(code,[[3]],10,True),[[3,[0,1],1.5]]); self.assertEqual(sandbox.run_solution('import sys\nsys.__stdout__.write("["*200000)\ndef solve(n): return n',[[3]],10,True),[])
    def test_endless_output(self):
        t=time.time(); text,used=sandbox.run_script('while True: print("a"*10**6)',True); self.assertIn('too much output',text); self.assertLess(len(text),3100); self.assertLess(time.time()-t,15)
    def test_python(self):
        self.assertEqual(sandbox.python_tool('print(6*7)',True),'42'); self.assertIn('ZeroDivisionError',sandbox.python_tool('1/0',True)); self.assertIn('no output',sandbox.python_tool('x=1',True))
        self.assertLess(len(sandbox.python_tool('print("a"*9999)',True)),3100); self.assertEqual(sandbox.run_solution('def solve(a):\n    print(a)\n    return a+[1]',[[[2]],[3]],10,True),[[2,1],{'error':'TypeError'}])
    def test_agent_state(self):
        k,v=next(iter(AGENT['goal'].items())); s={}; u=lambda name,args: bench.use(AGENT,s,name,args,None)
        self.assertEqual(json.loads(u('read',dict(key=k))),AGENT['records'][k]); self.assertIn('error',u('read',dict(key='K0'))); self.assertIn('error',u('write',dict(key='K0',value='x'))); self.assertEqual(s,{})
        self.assertEqual(u('write',dict(key=k,value=f' {v} ')),'recorded'); self.assertIn('error',u('write',dict(key=k,value='x'))); self.assertEqual(s,{k:v}); self.assertIn('error',u('write',dict(key=k))); self.assertIn('error',u('erase',{})); self.assertIn('error',u('read',None))
        self.assertIn('error',bench.use(MATH,{},'read',dict(key=k),None))
    def test_agent_needs_every_decision(self):
        w=[call('write',dict(key=k,value=v),i) for i,(k,v) in enumerate(AGENT['goal'].items())]
        self.assertEqual(play(AGENT,[('',w,5,False),('ok',None,5,False)])[0]['status'],'pass'); self.assertEqual(play(AGENT,[('',w[1:],5,False),('ok',None,5,False)])[0]['status'],'wrong')
class Talk(unittest.TestCase):
    def test_tool_loop(self):
        row,m,trace=play(MATH,[('',[call('python',dict(code='print(5)'))],100,False),(f'{MATH["answer"]}',None,20,False)])
        self.assertEqual((row['status'],row['tokens'],row['calls'],row['turns']),('pass',120,1,2)); self.assertEqual(m.seen[0]['tools'],['python']); self.assertEqual(m.seen[1]['messages'][-1]['content'],'5'); self.assertEqual(m.seen[1]['budget'],bench.CASE_TOKENS-100-1024)
        self.assertEqual(play(AGENT,[('no',None,5,False)],python=False)[1].seen[0]['tools'],['read','write'])
    def test_cut_reply_gets_a_last_call(self):
        row,m,_=play(MATH,[('',None,bench.CASE_TOKENS-1024,True),(f'{MATH["answer"]}',None,20,False)])
        self.assertEqual(row['status'],'pass'); self.assertFalse(m.seen[1]['think']); self.assertEqual(m.seen[1]['budget'],1024); self.assertIn('thinking',m.seen[1]['messages'][-2]['content'])
    def test_budget_is_never_exceeded(self):
        row,m,_=play(MATH,[('',[call('python',dict(code='print(1)'))],bench.CASE_TOKENS-984,False),('',None,984,True)]); self.assertEqual(row['status'],'invalid'); self.assertLessEqual(row['tokens'],bench.CASE_TOKENS); self.assertEqual(m.seen[1]['budget'],984)
    def test_review_and_broken_call(self):
        row,m,_=play(MATH,[('1',None,5,False),(f'{MATH["answer"]}',None,5,False)],review='Check again.'); self.assertEqual(row['status'],'pass'); self.assertEqual(m.seen[1]['messages'][-1]['content'],'Check again.')
        row,m,_=play(MATH,[('<tool_call>oops',None,5,False),(f'{MATH["answer"]}',None,5,False)]); self.assertEqual(row['status'],'pass')
    def test_turn_limit(self): self.assertEqual(play(MATH,[('',[call('python',dict(code='print(1)'))],1,False)]*bench.MAX_TURNS)[0]['why'],'turn limit')
    def test_vote(self):
        class Vote(Fake):
            def reply(self,messages,offered,q,think,budget,seed,deadline): i=seed%1000//50; assert budget==bench.CASE_TOKENS//4-1024; return dict(content=['7',str(MATH['answer']),'x',str(MATH['answer'])][i]),9,False
        row,_=run.attempt(MATH,Vote([]),dict(Q,samples=4),1,time.monotonic()+60,True); self.assertEqual((row['status'],row['tokens']),('pass',36))
    def test_cut_tool_call_is_dropped(self):
        w=[call('write',dict(key=k,value=v),i) for i,(k,v) in enumerate(AGENT['goal'].items())]; half=dict(w[-1],function=dict(name='write',arguments=json.dumps(dict(key=list(AGENT['goal'])[-1],value=''))))
        row,m,trace=play(AGENT,[('',w[:-1]+[half],bench.CASE_TOKENS-1024,True),('',w[-1:],100,False),('ok',None,5,False)]); self.assertEqual(row['status'],'pass'); self.assertEqual(len(trace[0]['results']),len(w)-1)
        self.assertEqual(m.seen[1]['messages'][-1]['content'],bench.LAST_WRITE[AGENT['lang']]); self.assertIn('thinking',m.seen[1]['messages'][-2]['content']); self.assertFalse(m.seen[1]['think'])
    def test_recorded_decisions_count_without_a_closing_message(self):
        w=[call('write',dict(key=k,value=v),i) for i,(k,v) in enumerate(AGENT['goal'].items())]; row,_,_=play(AGENT,[('',w,bench.CASE_TOKENS,False)]); self.assertEqual((row['status'],row['why']),('pass','token budget used up'))
        self.assertEqual(play(AGENT,[('',w[1:],bench.CASE_TOKENS,False)])[0]['status'],'wrong')
    def test_reasoning_without_a_reply(self):
        row,m,_=play(MATH,[('',None,500,False),(f'{MATH["answer"]}',None,20,False)]); self.assertEqual(row['status'],'pass'); self.assertEqual(m.seen[1]['messages'][-1]['content'],bench.EMPTY[MATH['lang']]); self.assertIn('thinking',m.seen[1]['messages'][-2]['content']); self.assertTrue(m.seen[1]['think'])
    def test_python_switched_off(self):
        row,m,_=play(MATH,[('<tool_call>',None,5,False),(f'{MATH["answer"]}',None,5,False)],python=False); self.assertEqual(row['status'],'pass'); self.assertNotIn('python',m.seen[0]['messages'][0]['content']); self.assertEqual(m.seen[1]['messages'][-1]['content'],bench.NO_TOOLS[MATH['lang']])
    def test_full_context_drops_old_results(self):
        class Full(Fake):
            def reply(self,messages,*a):
                if sum(len(m['content']) for m in messages)>9000: raise OverflowError('context limit')
                return super().reply(messages,*a)
        m=Full([('',[call('python',dict(code='print("7"*2900)'))],10,False)]*5+[(f'{MATH["answer"]}',None,5,False)]); row,_=run.attempt(MATH,m,Q,1,time.monotonic()+60,True); self.assertEqual(row['status'],'pass'); self.assertIn('context is full',str(m.seen[-1]['messages']))
    def test_script_time_and_deadline(self):
        old=sandbox.run_script; sandbox.run_script=lambda code,local: ('x',200)
        try: row,m,trace=play(MATH,[('',[call('python',dict(code='1'),i) for i in range(4)],10,False),(f'{MATH["answer"]}',None,5,False)]); self.assertEqual([r[:5] for r in trace[0]['results']],['x','x','error','error'])
        finally: sandbox.run_script=old
        self.assertEqual(run.attempt(MATH,Fake([('',[call('python',dict(code='print(1)'))],10,False)]),Q,1,time.monotonic()-1,True)[0]['status'],'timeout')
    def test_broken_characters(self):
        row,m,_=play(MATH,[('',[dict(id='b',type='function',function=dict(name='python',arguments=None))],5,False),('',[dict(id='a',type='function',function=dict(name='python',arguments='{"code": "print(\'\\ud83d\')"}'))],10,False),(f'{MATH["answer"]}',None,5,False)]); self.assertEqual(row['status'],'pass'); json.dumps(m.seen[2]['messages'],ensure_ascii=False).encode('utf8'); self.assertEqual(m.seen[2]['messages'][-1]['content'],'?')
    def test_failure_voids_the_run(self):
        class Down(Fake):
            def reply(self,*a): raise RuntimeError('server gone')
        with tempfile.TemporaryDirectory() as d:
            self.assertRaisesRegex(RuntimeError,'No score.*server gone',run.evaluate,CASES[:3],Down([]),{k:Q for k in bench.TRACKS},Path(d)/'out',{},2,True,True); self.assertFalse((Path(d)/'out'/'summary.json').exists()); self.assertEqual((Path(d)/'out'/'results.jsonl').read_text().count('"error"'),3)
    def test_refused_requests(self):                                     # they cost the case and are listed, but a server that cannot write any more voids the run
        class Odd(Perfect):
            def reply(self,messages,*a):
                if messages[0]['content']==CASES[0]['prompt']: raise run.Refused('server error 500')
                return super().reply(messages,*a)
        with tempfile.TemporaryDirectory() as d:
            m=Odd(CASES); go=lambda name: run.evaluate(CASES[:4],m,{k:Q for k in bench.TRACKS},Path(d)/name,{},2,True,True)
            m.works=lambda:True; self.assertEqual(go('a')['outcomes'],{'refused':1,'pass':3}); m.works=lambda:False; self.assertRaisesRegex(RuntimeError,'No score.*no longer answers',go,'b'); self.assertFalse((Path(d)/'b'/'summary.json').exists())
class Server(unittest.TestCase):
    def test_errors(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self,*a): pass
            def do_GET(self): self.send_response(200 if self.path=='/health' else 404); self.send_header('Content-Length','0'); self.end_headers()
            def do_POST(self):
                b=json.loads(self.rfile.read(int(self.headers['Content-Length']))); text=b['messages'][-1]['content']
                code,out=(404,dict(error='no such model')) if b['model']!='entry' else (400,dict(error="This model's maximum context length is 32768 tokens.")) if text=='long' else (422,dict(error='odd')) if text=='odd' else (200,dict(choices=[dict(message=dict(content='yes'),finish_reason='length')],usage=dict(completion_tokens=3)))
                self.send_response(code); self.end_headers(); self.wfile.write(json.dumps(out).encode())
        s=ThreadingHTTPServer(('127.0.0.1',0),H); threading.Thread(target=s.serve_forever,daemon=True).start(); url=f'http://127.0.0.1:{s.server_port}'; os.environ['http_proxy']='http://127.0.0.1:9'           # a proxy setting must not matter
        ask=lambda text,name='entry': run.Model(url,name).reply([dict(role='user',content=text)],[],Q,True,9,1,time.monotonic()+20)
        try: self.assertEqual(ask('hello'),(dict(content='yes'),3,True)); self.assertRaises(OverflowError,ask,'long'); self.assertRaises(run.Refused,ask,'odd'); self.assertRaisesRegex(run.Refused,'404',ask,'hello','other'); self.assertTrue(run.Model(url).works()); self.assertFalse(run.Model(url,'other').works())
        finally: s.shutdown(); s.server_close(); del os.environ['http_proxy']
        with mock.patch.object(run.time,'sleep'): self.assertRaisesRegex(RuntimeError,'no connection',ask,'hello')                    # the server is gone
class Harness(unittest.TestCase):
    def check(self,edit):
        p=json.loads(Path(__file__).with_name('harness.json').read_text()); edit(p)
        with tempfile.TemporaryDirectory() as d: f=Path(d)/'h.json'; f.write_text(json.dumps(p)); return run.read_policy(f)
    def test_valid(self):
        self.check(lambda p:None); self.check(lambda p:(p.update(base='nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16'),p['math'].update(loops=4,samples=4)))
    def test_invalid(self):
        for edit in (lambda p:p.update(base='other/model'),lambda p:p['math'].update(loops=2),lambda p:p['agent'].update(samples=2),lambda p:p['code'].update(system='a<|b'),lambda p:p['code'].update(system='x'*8001),
                     lambda p:p['code'].pop('review'),lambda p:p.update(extra=1),lambda p:p['math'].update(samples=16,reserve=1024),lambda p:p['math'].update(temperature='1'),lambda p:p['math'].update(top_p=0)): self.assertRaises(ValueError,self.check,edit)

if __name__=='__main__': unittest.main()

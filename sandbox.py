"""The Python tool. Every call runs a complete script in a new Docker container: no network, read-only disk, no state kept.

  python sandbox.py build      build the image once (needs internet)
  python sandbox.py test       check the isolation and the limits
"""
import json, os, signal, subprocess, sys, tempfile, threading, time, uuid

IMAGE='fpt-sandbox:1'
DOCKERFILE='FROM python:3.12-slim\nRUN pip install --no-cache-dir numpy==2.3.5 sympy==1.14.0\n'
SECONDS=20              # per tool call
MEMORY='1g'
OUTPUT=3000             # characters of output returned to the model
MOST=10_000_000         # bytes: a script that prints more is stopped
SLOTS=threading.Semaphore(8)

RUN_SCRIPT="import sys;s=sys.stdin.read();exec(compile(s,'main.py','exec'),{'__name__':'__main__'})"
# Runs a submitted solve() on each input and prints one JSON line per result. Expected outputs never enter the container.
RUN_TESTS="""import sys,json,io,copy,types
job=json.loads(sys.stdin.read()); out=sys.stdout; sys.stdout=io.StringIO(); m=sys.modules['solution']=types.ModuleType('solution')
def plain(v):                                   # numpy and sympy numbers
    if hasattr(v,'tolist'): return v.tolist()
    if v==int(v): return int(v)
    raise TypeError
exec(compile(job['code'],'solution.py','exec'),m.__dict__)
for args in job['inputs']:
    try: r=m.solve(*copy.deepcopy(args)); line=json.dumps(r,default=plain)
    except Exception as e: line=json.dumps({'error':type(e).__name__})
    out.write(line+'\\n'); out.flush()"""

def command(program,seconds,name):
    return ['docker','run','--rm','-i','--name',name,'--log-driver','none','--network','none','--read-only','--tmpfs','/tmp:size=64m','--memory',MEMORY,'--memory-swap',MEMORY,
            '--cpus','1','--pids-limit','64','--cap-drop','ALL','--security-opt','no-new-privileges','--user','65534:65534','-e','HOME=/tmp','-e','OPENBLAS_NUM_THREADS=1','-w','/tmp',
            IMAGE,'timeout','-s','KILL',str(seconds),'python','-I','-c',program]

def once(program,data,seconds,local):
    """One process -> (exit code, stdout, stderr, why we stopped it, seconds used)"""
    name='fpt-'+uuid.uuid4().hex[:12]; stopped=[]; out,err=[],[]; start=time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        p=subprocess.Popen([sys.executable,'-E','-P','-c',program] if local else command(program,seconds,name),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=folder,start_new_session=True)
        def stop(why):
            stopped.append(why)
            if not local:
                try: subprocess.run(['docker','kill',name],capture_output=True,timeout=30)
                except subprocess.TimeoutExpired: pass
            try: os.killpg(p.pid,signal.SIGKILL)
            except (ProcessLookupError,PermissionError): pass
        def feed():
            try: p.stdin.write(data.encode('utf8','replace')); p.stdin.close()
            except OSError: pass                                     # the process ended before it had read everything
        def read(stream,keep):
            size=0
            while chunk:=stream.read1(65536):
                size+=len(chunk)
                if size<=MOST: keep.append(chunk)
                elif not stopped: stop('output')
        threads=[threading.Thread(target=f,args=a,daemon=True) for f,a in ((feed,()),(read,(p.stdout,out)),(read,(p.stderr,err)))]
        for t in threads: t.start()
        try: p.wait(seconds+(0 if local else 30))
        except subprocess.TimeoutExpired: stop('time')
        p.wait()
        for t,f in zip(threads,(p.stdin,p.stdout,p.stderr)):
            t.join(10)
            try: t.is_alive() or f.close()
            except OSError: pass
    return p.returncode,b''.join(out),b''.join(err),stopped[0] if stopped else '',time.monotonic()-start

def execute(program,data,seconds,local=False):
    """-> (stdout, stderr, why it was stopped: '', 'time' or 'output', seconds used). local=True has no isolation: for your own machine only, when Docker is not available."""
    odd=lambda r: not local and (r[0]==125 or r[3]=='time')          # Docker itself failed or did not answer, or the script ended with Docker's error code
    with SLOTS:
        r=once(program,data,seconds,local)
        if odd(r):
            r=once(program,data,seconds,local)
            if odd(r) and once(RUN_SCRIPT,'print(1)',SECONDS,False)[1].strip()!=b'1': raise RuntimeError('sandbox: '+(r[2].decode('utf8','replace')[:300] or 'no answer from Docker'))
    code,out,err,why,used=r
    return out.decode('utf8','replace'),err.decode('utf8','replace'),why or ('time' if code in (137,-9) else ''),used

def clip(text,n=OUTPUT):
    return text if len(text)<=n else text[:n//2]+f'\n... {len(text)-n} characters cut ...\n'+text[-n//2:]

def run_script(code,local=False):
    """-> (what the model sees, seconds used)"""
    out,err,why,used=execute(RUN_SCRIPT,code,SECONDS,local)
    if err: err='\n'.join(err.strip().splitlines()[-6:])
    text='\n'.join(x for x in (out.rstrip(),err) if x)
    if why: text+='\n[stopped: '+(f'over {SECONDS} seconds or over the memory limit]' if why=='time' else 'too much output]')
    return clip(text) or '[no output: use print]',used

def python_tool(code,local=False): return run_script(code,local)[0]

def run_solution(code,inputs,seconds,local=False):
    """Outputs of solve() for each input; shorter than inputs if the time ran out."""
    rows=[]
    for line in execute(RUN_TESTS,json.dumps(dict(code=code,inputs=inputs)),seconds,local)[0].split('\n'):
        try: rows.append(json.loads(line))
        except (ValueError,RecursionError): break
    return rows

def build():
    with tempfile.TemporaryDirectory() as folder:
        open(os.path.join(folder,'Dockerfile'),'w').write(DOCKERFILE); subprocess.run(['docker','build','-t',IMAGE,folder],check=True)

def test():
    say=lambda name,ok: print('OK  ' if ok else 'FAIL',name) or ok
    net="import socket\ntry:\n    socket.create_connection(('1.1.1.1',443),3); print('open')\nexcept OSError as e: print('blocked')"
    disk="try:\n    open('/usr/x','w'); print('open')\nexcept OSError: print('blocked')"
    checks=[say('runs a script',python_tool('print(6*7)')=='42'), say('numpy and sympy',python_tool('import numpy,sympy;print(sympy.factorint(2026))')=='{2: 1, 1013: 1}'),
            say('no network',python_tool(net)=='blocked'), say('read-only disk',python_tool(disk)=='blocked'),
            say('shows errors','ZeroDivisionError' in python_tool('1/0')), say('time limit','[stopped' in python_tool('while True: pass')),
            say('memory limit','[stopped' in python_tool('x=bytearray(3*10**9)') or 'MemoryError' in python_tool('x=bytearray(3*10**9)')),
            say('output limit','too much output' in python_tool("while True: print('x'*10**6)")),
            say("a script cannot pose as a Docker failure",python_tool("import sys; print('a'); sys.exit(125)")=='a'),
            say('solution tests',run_solution('import numpy as np\ndef solve(a,b):\n    print(a)\n    return [np.int64(a//b)]',[[7,2],[1,0]],10)==[[3],{'error':'ZeroDivisionError'}])]
    return all(checks)

if __name__=='__main__':
    if sys.argv[1:]==['build']: build()
    elif sys.argv[1:]==['test']: sys.exit(not test())
    else: print(__doc__)

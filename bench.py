"""Protocol, tools and grading. Python 3.11+ standard library."""
import json, random, re, textwrap
from collections import Counter

TRACKS=('code','math','agent')
WEIGHTS={'code':35,'math':30,'agent':35}
CASE_TOKENS=12288        # generated tokens per case: reasoning, tool calls, samples and answers together
MAX_TURNS=40             # replies per conversation
TEST_SECONDS=10          # all hidden tests of one code case together, on one CPU core
PYTHON_SECONDS=300       # all Python tool calls of one case together

CODE_SPEC={'en':f"""Write a Python 3.12 function solve with exactly this signature. The standard library, numpy and sympy are available. Hidden tests, some of them at the largest sizes stated, call solve and compare every result. All tests together must finish within {TEST_SECONDS} seconds on one CPU core. You can try out your code with the python tool. End your final reply with the complete code in one ```python block.""",
'vi':f"""Hãy viết hàm solve bằng Python 3.12 với đúng khai báo trên. Có thể dùng thư viện chuẩn, numpy và sympy. Các bộ test ẩn, trong đó có những bộ ở kích thước lớn nhất đã nêu, sẽ gọi solve và so sánh từng kết quả. Tất cả các test phải chạy xong trong {TEST_SECONDS} giây trên một nhân CPU. Bạn có thể chạy thử mã bằng công cụ python. Kết thúc câu trả lời cuối cùng bằng toàn bộ mã trong một khối ```python."""}
MATH_SPEC={'en':'The answer is one integer. You can use the python tool. End your final reply with a separate last line that contains only this integer in digits, without units, separators or formatting.',
'vi':'Đáp số là một số nguyên. Bạn có thể dùng công cụ python. Kết thúc câu trả lời cuối cùng bằng một dòng riêng chỉ chứa số nguyên này, viết bằng chữ số, không kèm đơn vị, dấu phân cách hay định dạng.'}
TOOL_SPEC={'en':"""You work with tools. read(key) returns one record, and records name further records by key. write(key, value) records a decision: it takes effect at once, cannot be changed, and works once per key. You can also calculate with the python tool. When every decision is recorded, reply with a short closing message and no tool call. Only the recorded decisions are graded, and all of them must be right.""",
'vi':"""Bạn làm việc bằng công cụ. read(key) trả về một hồ sơ, và hồ sơ có thể nhắc đến mã của các hồ sơ khác. write(key, value) ghi lại một quyết định: quyết định có hiệu lực ngay, không sửa được, và mỗi mã chỉ ghi được một lần. Bạn cũng có thể tính toán bằng công cụ python. Khi đã ghi đủ các quyết định, hãy trả lời bằng một câu kết thúc ngắn và không gọi công cụ nữa. Chỉ các quyết định đã ghi được chấm, và tất cả đều phải đúng."""}
LAST_CALL={'en':'Your token budget is almost used up. Stop here and give your final reply now, in the required format.',
'vi':'Bạn sắp dùng hết số token cho phép. Hãy dừng lại và đưa ra câu trả lời cuối cùng ngay bây giờ, đúng định dạng yêu cầu.'}
LAST_WRITE={'en':'Your token budget is almost used up. Record the decisions that are still missing with write now, then close with a short reply.',
'vi':'Bạn sắp dùng hết số token cho phép. Hãy dùng write ghi lại ngay các quyết định còn thiếu, rồi kết thúc bằng một câu trả lời ngắn.'}
UNREADABLE={'en':'The tool call could not be read. Send it again in the right format.','vi':'Không đọc được lời gọi công cụ. Hãy gửi lại theo đúng định dạng.'}
EMPTY={'en':'Your reply had neither text nor a tool call. Go on with a tool call or give your final reply.','vi':'Câu trả lời của bạn không có nội dung và cũng không gọi công cụ. Hãy tiếp tục bằng một lời gọi công cụ hoặc đưa ra câu trả lời cuối cùng.'}
NO_TOOLS={'en':'There are no tools in this task. Give your final reply.','vi':'Bài này không có công cụ. Hãy đưa ra câu trả lời cuối cùng.'}
PYTHON_HINTS=(' You can try out your code with the python tool.',' Bạn có thể chạy thử mã bằng công cụ python.',' You can use the python tool.',' Bạn có thể dùng công cụ python.',
' You can also calculate with the python tool.',' Bạn cũng có thể tính toán bằng công cụ python.')      # left out if the harness switches the tool off

def tool(name,description,**fields):
    return dict(type='function',function=dict(name=name,description=description,parameters=dict(type='object',
        properties={k:dict(type='string',description=v) for k,v in fields.items()},required=list(fields))))
PYTHON=tool('python','Runs a complete Python 3.12 script in a new process and returns what it prints. Standard library, numpy and sympy. No internet. Nothing is kept between calls. Limits: 20 seconds, 1 GB, 3000 characters of output.',code='The script. Use print to see results.')
READ=tool('read','Returns the record with this key.',key='Record key')
WRITE=tool('write','Records a decision. It cannot be changed afterwards.',key='What the decision is about, as named in the task',value='The decision, in the format the task asks for')

def code(lang,en,vi,signature,fn,tests,shown,**extra):
    """tests and shown: lists of argument lists. fn is the reference solution."""
    text=en if lang=='en' else vi
    examples='\n'.join(f'solve({", ".join(map(repr,a))}) = {fn(*a)!r}' for a in shown)
    return dict(track='code',lang=lang,prompt=f'{text}\n\n{signature}\n\n{examples}\n\n{CODE_SPEC[lang]}',shown=[(a,fn(*a)) for a in shown],tests=[(a,fn(*a)) for a in tests],**extra)

def mathcase(lang,en,vi,answer,**extra):
    return dict(track='math',lang=lang,prompt=(en if lang=='en' else vi)+'\n\n'+MATH_SPEC[lang],answer=answer,**extra)

def episode(lang,en,vi,records,goal,**extra):
    """goal: {decision key: value}"""
    return dict(track='agent',lang=lang,prompt=(en if lang=='en' else vi)+'\n\n'+TOOL_SPEC[lang],records=records,goal=goal,**extra)

def practice(seed=243):
    """18 public cases. Another seed gives new data for the same tasks."""
    from practice_tasks import build
    return build(random.Random(seed))

def tools(c): return [PYTHON]+([READ,WRITE] if c['track']=='agent' else [])

def use(c,state,name,args,python):
    """Result of one tool call, as text for the model."""
    if type(args)!=dict or not all(type(v) in (str,int,float) for v in args.values()): return 'error: bad arguments'
    if name=='python' and python and 'code' in args: return python(str(args['code']))
    if c['track']=='agent' and name=='read' and 'key' in args:
        k=str(args['key']).strip()
        return json.dumps(c['records'][k],ensure_ascii=False) if k in c['records'] else 'error: no record with this key'
    if c['track']=='agent' and name=='write' and set(args)=={'key','value'}:
        k,v=str(args['key']).strip(),str(args['value']).strip()
        if k not in c['goal']: return 'error: this is not a decision key of the task'
        if k in state: return 'error: already recorded, cannot be changed'
        state[k]=v
        return 'recorded'
    return 'error: unknown tool or bad arguments'

def integer(text):
    """The integer on the last line. Bold type, dollar signs and \\boxed around it do no harm, nor do lines that only close a formula or a code block."""
    lines=[x.strip() for x in text.splitlines()]; lines=[x for x in lines if x and not re.fullmatch(r'\$\$|\\\[|\\\]|`{3,}\w*',x)]; s=lines[-1] if lines and len(lines[-1])<200 else ''
    while m:=re.fullmatch(r'(?:\*+|\$\$?|`|\\\(|\\\[|\\boxed\{)\s*(.+?)\s*(?:\*+|\$\$?|`|\\\)|\\\]|\})\.?',s): s=m[1]
    m=re.fullmatch(r'([+-]?[0-9]{1,60})\.?',s)
    if not m: raise ValueError('no integer on the last line')
    return int(m[1])

def program(text):
    """The last code block that defines solve. Blocks count if their label is python or missing."""
    blocks=[]; body=None; label=''
    for line in text.replace('\r\n','\n').split('\n'):
        s=line.strip()
        if body is None:
            m=re.search(r'```+[ \t]*(\w*)(.*)',line)                 # a fence opens a block at the start of a line, or at its end after some text
            if m and '```' not in m[2] and (not m[2].strip() or not line[:m.start()].strip(' \t>-*.0123456789')): label,body=m[1].lower(),[]
        elif s.startswith('```') or s.endswith('```'):
            if not s.startswith('```'): body.append(line[:line.rindex('```')])
            blocks.append((label,'\n'.join(body))); body=None
            if re.match(r'```+[ \t]*(?:python3?|py)$',s): label,body='python',[]          # the closing fence was forgotten
        else: body.append(line)
    if body is not None: blocks.insert(0,(label,'\n'.join(body)))   # never closed: used if no other block fits
    good=[b for l,b in blocks if l in ('','python','python3','py')]
    if not good: raise ValueError('no code block')
    return textwrap.dedent(([b for b in good if re.search(r'^[ \t]*(?:def[ \t]+solve\b|solve[ \t]*=)',b,re.M)] or good)[-1])

def same(x,y):
    if type(y)==int and type(x)==float: return x==y
    if type(y)==float: return type(x) in (int,float) and abs(x-y)<=1e-6*max(1,abs(y))
    if type(y) in (list,tuple): return type(x)==list and len(x)==len(y) and all(map(same,x,y))
    return type(x)==type(y) and x==y

def grade(c,text,state,run_solution):
    if c['track']=='agent': return state==c['goal']
    if c['track']=='math': return integer(text)==c['answer']
    out=run_solution(program(text),[a for a,_ in c['tests']],TEST_SECONDS)
    return len(out)==len(c['tests']) and all(same(x,y) for x,(_,y) in zip(out,c['tests']))

def summary(rows):
    avg=lambda xs: sum(x['passed'] for x in xs)/len(xs) if xs else 0
    rates={t:avg([x for x in rows if x['track']==t]) for t in TRACKS}
    return dict(score=round(sum(WEIGHTS[t]*rates[t] for t in TRACKS),2),tracks={t:round(v,4) for t,v in rates.items()},
                languages={l:round(avg([x for x in rows if x['lang']==l]),4) for l in ('vi','en')},outcomes=dict(Counter(x['status'] for x in rows)),
                mean_tokens=round(sum(x['tokens'] for x in rows)/len(rows)))

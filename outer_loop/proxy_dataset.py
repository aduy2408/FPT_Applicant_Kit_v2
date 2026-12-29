"""Tiny deterministic local-proxy benchmark; original generated tasks, no external data."""
import hashlib, json, random
from bench import code, episode, mathcase

VERSION='proxy-v1'
SPLITS={'search':0,'validation':1,'test':2}
FAMILIES={
 'code':['range_multiples','positive_gap','alternating_checksum'],
 'math':['sum_squares','digit_sum','inclusive_multiples'],
 'agent':['risk_gate','lowest_latency_route','rollback_gate'],
}

def build(seed, split):
    if split not in SPLITS: raise ValueError('split must be search, validation, or test')
    rng=random.Random(f'{VERSION}:{seed}:{split}')
    out=[]
    for track, families in FAMILIES.items():
        family=families[SPLITS[split]]
        for lang in ('en','vi'):
            if track=='code' and family=='range_multiples':
                hi=rng.randint(11,60); d=rng.randint(2,9); fn=lambda n,k:k*(n//k)*(n//k+1)//2
                out.append(code(lang,'Return the sum of all positive multiples of d not greater than n.','Tính tổng các bội số d dương không vượt quá n.',
                  'def solve(n, d):',fn,[[0,d],[hi,d],[hi+3,d+1]],[[hi,d]],family='proxy_code_range_multiples',split=split))
            elif track=='code' and family=='positive_gap':
                values=[rng.randint(1,20) for _ in range(8)]; fn=lambda xs:next(n for n in range(1,len(set(xs))+2) if n not in set(xs))
                out.append(code(lang,'Return the smallest positive integer absent from the list.','Trả về số nguyên dương nhỏ nhất không xuất hiện trong danh sách.',
                  'def solve(values):',fn,[[[]],[values],[[1,2,3,5]]],[[values]],family='proxy_code_positive_gap',split=split))
            elif track=='code':
                values=[rng.randint(-20,20) for _ in range(7)]; fn=lambda xs:sum(v if i%2==0 else -v for i,v in enumerate(xs))
                out.append(code(lang,'Return the alternating sum: add index 0, subtract index 1, and continue.','Tính tổng luân phiên: cộng phần tử chỉ số 0, trừ chỉ số 1, rồi tiếp tục.',
                  'def solve(values):',fn,[[[]],[values],[[4,2,7]]],[[values]],family='proxy_code_alternating_checksum',split=split))
            elif track=='math' and family=='sum_squares':
                n=rng.randint(5,30); out.append(mathcase(lang,f'Compute 1² + 2² + ... + {n}². Give only the integer.',f'Tính 1² + 2² + ... + {n}². Chỉ ghi số nguyên.',n*(n+1)*(2*n+1)//6,family='proxy_math_sum_squares',split=split))
            elif track=='math' and family=='digit_sum':
                n=rng.randint(10000,999999); answer=sum(map(int,str(n)))
                out.append(mathcase(lang,f'Find the sum of the decimal digits of {n}. Give only the integer.',f'Tính tổng các chữ số thập phân của {n}. Chỉ ghi số nguyên.',answer,family='proxy_math_digit_sum',split=split))
            elif track=='math':
                lo=rng.randint(3,20); hi=lo+rng.randint(20,90); d=rng.randint(3,11); first=((lo+d-1)//d)*d; answer=sum(range(first,hi+1,d))
                out.append(mathcase(lang,f'Sum every integer divisible by {d} in the inclusive interval [{lo}, {hi}]. Give only the integer.',f'Tính tổng các số nguyên chia hết cho {d} trong đoạn đóng [{lo}, {hi}]. Chỉ ghi số nguyên.',answer,family='proxy_math_inclusive_multiples',split=split))
            elif track=='agent' and family=='risk_gate':
                risk=rng.randint(1,10); limit=rng.randint(3,8); expected='ALLOW' if risk<=limit else 'BLOCK'
                out.append(episode(lang,f'Read request and policy. Write decision key "release" as ALLOW if risk is at most the policy limit; otherwise write BLOCK.','Đọc yêu cầu và chính sách. Ghi khóa quyết định "release" là ALLOW nếu rủi ro không vượt giới hạn; nếu không, ghi BLOCK.',{'request':{'risk':risk},'policy':{'limit':limit}},{'release':expected},family='proxy_agent_risk_gate',split=split))
            elif track=='agent' and family=='lowest_latency_route':
                routes=[{'name':name,'available':rng.choice([True,True,False]),'latency':rng.randint(10,200)} for name in ('alpha','beta','gamma')]
                available=[r for r in routes if r['available']]; expected=min(available,key=lambda r:(r['latency'],r['name']))['name'] if available else 'NONE'
                out.append(episode(lang,'Read the routes. Write key "route" with the available route of lowest latency; ties use alphabetical name. Write NONE if none are available.','Đọc các tuyến. Ghi khóa "route" bằng tên tuyến khả dụng có độ trễ thấp nhất; nếu hòa, chọn tên theo thứ tự chữ cái. Ghi NONE nếu không có tuyến khả dụng.',{'routes':routes},{'route':expected},family='proxy_agent_lowest_latency',split=split))
            else:
                error=rng.randint(1,20); threshold=rng.randint(5,15); expected='ROLLBACK' if error>threshold else 'MONITOR'
                out.append(episode(lang,'Read the deployment metrics and policy. Write key "action" as ROLLBACK when error_rate exceeds the threshold; otherwise write MONITOR.','Đọc chỉ số triển khai và chính sách. Ghi khóa "action" là ROLLBACK khi error_rate vượt ngưỡng; nếu không, ghi MONITOR.',{'deployment':{'error_rate':error},'policy':{'threshold':threshold}},{'action':expected},family='proxy_agent_rollback_gate',split=split))
    return out

def manifest(seed, split):
    cases=build(seed,split)
    encoded=json.dumps(cases,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return {'version':VERSION,'split':split,'seed':seed,'provenance':'Synthetic prompts and deterministic labels authored in this repository; no external data or teacher model. Local proxy only.','families':[c['family'] for c in cases],'case_hash':hashlib.sha256(encoded).hexdigest(),'cases':len(cases)}

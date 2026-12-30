"""Reproducible original skill-transfer cases for code, math and record-based agents."""
from __future__ import annotations

import itertools
import json
import random
from collections import Counter, defaultdict
from typing import Any, Callable

from bench import code, episode, mathcase, tools, use

CODE_FAMILIES = ('interval_union', 'free_edge_path', 'weighted_intervals', 'signed_subarrays', 'dsu_insertions', 'lex_toposort', 'grid_path', 'substring_occurrences', 'sliding_max', 'lis', 'minimum_spanning_forest', 'subtree_sizes')
MATH_FAMILIES = ('binary_strings', 'bounded_compositions', 'forbidden_permutations', 'subset_cardinality', 'directed_walks', 'lower_surjections', 'digit_residue', 'forced_parentheses', 'restricted_partitions', 'circular_changes', 'forbidden_matchings', 'grid_exact_turns')
AGENT_FAMILIES = ('dispatch', 'invoice', 'warehouse', 'ticket', 'grant', 'delegated_access', 'shipment', 'maintenance', 'custody', 'budget', 'entitlement', 'production')
SPLIT_FAMILIES = {'train': (CODE_FAMILIES[:8], MATH_FAMILIES[:8], AGENT_FAMILIES[:8]), 'dev': (CODE_FAMILIES[8:10], MATH_FAMILIES[8:10], AGENT_FAMILIES[8:10]), 'test': (CODE_FAMILIES[10:], MATH_FAMILIES[10:], AGENT_FAMILIES[10:])}

# Each solver is deliberately plain and deterministic. Inputs are tuples/lists so all
# cases can be serialized directly and their reference output is reproducible.
def _solve(name: str, x: tuple) -> Any:
    if name == 'interval_union':
        spans=sorted((a,b) for a,b in x[0] if a<b); total=0; end=None
        for a,b in spans:
            if end is None or a>end: total+=b-a
            elif b>end: total+=b-end
            end=b if end is None else max(end,b)
        return total
    if name == 'free_edge_path':
        import heapq
        n,edges,s,t=x; graph=[[] for _ in range(n)]
        for a,b,w in edges:
            if w<0: raise ValueError('free-edge weights must be nonnegative')
            graph[a].append((b,w))
        inf=10**30; dist=[[inf]*n for _ in range(2)]; dist[0][s]=0
        heap=[(0,s,0)]
        while heap:
            cost,u,used=heapq.heappop(heap)
            if cost!=dist[used][u]: continue
            for v,w in graph[u]:
                if cost+w<dist[used][v]:
                    dist[used][v]=cost+w;heapq.heappush(heap,(cost+w,v,used))
                if not used and cost<dist[1][v]:
                    dist[1][v]=cost;heapq.heappush(heap,(cost,v,1))
        z=min(dist[0][t],dist[1][t]);return -1 if z>=inf else z
    if name == 'weighted_intervals':
        from bisect import bisect_right
        jobs=sorted(x[0],key=lambda q:q[1]); ends=[q[1] for q in jobs]; dp=[0]
        for i,(a,b,v) in enumerate(jobs):
            j=bisect_right(ends,a,0,i)
            dp.append(max(dp[-1],dp[j]+v))
        return dp[-1]
    if name == 'signed_subarrays':
        a,k=x; seen=Counter({0:1}); s=ans=0
        for v in a: s+=v; ans+=seen[s-k]; seen[s]+=1
        return ans
    if name == 'dsu_insertions':
        n,edges=x;p=list(range(n));sizes=[1]*n;components=n;out=[]
        def root(a):
            while p[a]!=a:p[a]=p[p[a]];a=p[a]
            return a
        for a,b in edges:
            u,v=root(a),root(b)
            if u!=v:p[v]=u;sizes[u]+=sizes[v];components-=1
            out.append(components)
        return out
    if name == 'lex_toposort':
        n,edges=x; g=[[] for _ in range(n)]; ind=[0]*n
        for a,b in edges: g[a].append(b); ind[b]+=1
        q=[i for i,d in enumerate(ind) if not d]; import heapq; heapq.heapify(q); out=[]
        while q:
            u=heapq.heappop(q); out.append(u)
            for v in g[u]:
                ind[v]-=1
                if not ind[v]: heapq.heappush(q,v)
        return out if len(out)==n else []
    if name == 'grid_path':
        grid=x[0]; h=len(grid); w=len(grid[0]); inf=10**30; d=[[inf]*w for _ in range(h)]
        if grid[0][0] is None:return -1
        d[0][0]=grid[0][0]
        for i in range(h):
            for j in range(w):
                if grid[i][j] is None:continue
                if i: d[i][j]=min(d[i][j],d[i-1][j]+grid[i][j])
                if j: d[i][j]=min(d[i][j],d[i][j-1]+grid[i][j])
        return -1 if d[-1][-1]>=inf else d[-1][-1]
    if name == 'substring_occurrences':
        s,p=x
        if not p:return list(range(len(s)+1))
        pi=[0]*len(p);j=0
        for i in range(1,len(p)):
            while j and p[i]!=p[j]:j=pi[j-1]
            if p[i]==p[j]:j+=1;pi[i]=j
        out=[];j=0
        for i,ch in enumerate(s):
            while j and ch!=p[j]:j=pi[j-1]
            if ch==p[j]:j+=1
            if j==len(p):out.append(i-len(p)+1);j=pi[j-1]
        return out
    if name == 'sliding_max':
        a,k=x; return [max(a[i:i+k]) for i in range(len(a)-k+1)]
    if name == 'lis':
        from bisect import bisect_left
        tails=[]
        for v in x[0]:
            i=bisect_left(tails,v)
            if i==len(tails):tails.append(v)
            else:tails[i]=v
        return len(tails)
    if name == 'minimum_spanning_forest':
        n,edges=x; p=list(range(n)); sizes=[1]*n; ans=0
        def root(a):
            while p[a]!=a:p[a]=p[p[a]];a=p[a]
            return a
        for a,b,w in sorted(edges,key=lambda q:(q[2],q[0],q[1])):
            u,v=root(a),root(b)
            if u!=v:
                if sizes[u]<sizes[v]:u,v=v,u
                p[v]=u;sizes[u]+=sizes[v];ans+=w
        return ans
    if name == 'subtree_sizes':
        n,parents,queries=x
        if len(parents)!=n or parents[0]!=-1 or any(parents[v]<0 or parents[v]>=v for v in range(1,n)):
            raise ValueError('parents must be listed before their children, with root 0')
        size=[1]*n
        for v in range(n-1,0,-1):size[parents[v]]+=size[v]
        return [size[v] for v in queries]
    raise ValueError(name)

# Independent finite-domain checks used for every generated instance. The slow
# definitions are intentionally structurally different from the production solver.
def _check_code(name: str, x: tuple, got: Any) -> bool:
    if name=='interval_union':
        points={z for a,b in x[0] for z in range(a,b)}; want=len(points)
    elif name=='free_edge_path':
        n,es,s,t=x; best=10**9
        def walk(v,seen,cost,waived):
            nonlocal best
            if v==t:best=min(best,cost);return
            for a,b,w in es:
                if a==v and b not in seen:
                    walk(b,seen|{b},cost+w,waived)
                    if not waived:walk(b,seen|{b},cost,True)
        walk(s,{s},0,False);want=-1 if best==10**9 else best
    elif name=='weighted_intervals':
        jobs=x[0]; want=max((sum(jobs[i][2] for i in range(len(jobs)) if mask>>i&1) for mask in range(1<<len(jobs)) if all(jobs[i][1]<=jobs[j][0] or jobs[j][1]<=jobs[i][0] for i in range(len(jobs)) for j in range(i+1,len(jobs)) if mask>>i&1 and mask>>j&1)),default=0)
    elif name=='signed_subarrays':
        a,k=x; want=sum(sum(a[i:j])==k for i in range(len(a)) for j in range(i+1,len(a)+1))
    elif name=='dsu_insertions':
        n,es=x; groups=[{i} for i in range(n)]; want=[]
        for a,b in es:
            A=next(g for g in groups if a in g);B=next(g for g in groups if b in g)
            if A is not B:groups.remove(A);groups.remove(B);groups.append(A|B)
            want.append(len(groups))
    elif name=='lex_toposort':
        n,es=x; perms=(p for p in itertools.permutations(range(n)) if all(p.index(a)<p.index(b) for a,b in es)); want=min(perms,default=[])
    elif name=='grid_path':
        g=x[0]
        def rec(i,j):
            if i>=len(g) or j>=len(g[0]) or g[i][j] is None:return None
            if (i,j)==(len(g)-1,len(g[0])-1):return g[i][j]
            z=[v for v in (rec(i+1,j),rec(i,j+1)) if v is not None]
            return g[i][j]+min(z) if z else None
        want=rec(0,0);want=-1 if want is None else want
    elif name=='substring_occurrences':
        s,p=x;want=[i for i in range(len(s)-len(p)+1) if s[i:i+len(p)]==p] if p else list(range(len(s)+1))
    elif name=='sliding_max':
        a,k=x;want=[sorted(a[i:i+k])[-1] for i in range(len(a)-k+1)]
    elif name=='lis':
        a=x[0];want=max((len(s) for r in range(len(a)+1) for ids in itertools.combinations(range(len(a)),r) if all(a[ids[j]]<a[ids[j+1]] for j in range(len(ids)-1)) for s in [ids]),default=0)
    elif name=='minimum_spanning_forest':
        n,es=x
        adj=[set() for _ in range(n)]
        for a,b,_ in es:adj[a].add(b);adj[b].add(a)
        component=[-1]*n;cid=0
        for start in range(n):
            if component[start]>=0:continue
            component[start]=cid;todo=[start]
            while todo:
                u=todo.pop()
                for v in adj[u]:
                    if component[v]<0:component[v]=cid;todo.append(v)
            cid+=1
        want=10**30
        for mask in range(1<<len(es)):
            p=list(range(n));cost=0;ok=True
            def find(v):
                while p[v]!=v:v=p[v]
                return v
            for j,(a,b,w) in enumerate(es):
                if mask>>j&1:
                    u,v=find(a),find(b)
                    if u==v:ok=False;break
                    p[u]=v;cost+=w
            if ok and all(find(a)==find(b) for a in range(n) for b in range(a) if component[a]==component[b]):
                want=min(want,cost)
        if want==10**30:want=0
    elif name=='subtree_sizes':
        n,par,qs=x; want=[]
        for q in qs:
            z=0
            for v in range(n):
                u=v
                while u>=0 and u!=q:u=par[u]
                z+=u==q
            want.append(z)
    else: raise ValueError(name)
    return got==want

CODE_TEXT={
'interval_union':('Return the total covered length of the listed half-open intervals; touching intervals do not add overlap.','Trả về tổng độ dài được phủ bởi các khoảng nửa kín đã cho; các khoảng chạm nhau không tạo phần giao.','def solve(intervals):'),
'free_edge_path':('Edges are directed triples (u,v,w) on vertices 0..n-1 with nonnegative integer weights. Find the minimum path cost from s to t when at most one edge may be free; return -1 if unreachable.','Cạnh là bộ có hướng (u,v,w) trên các đỉnh 0..n-1 với trọng số nguyên không âm. Tìm chi phí đường đi nhỏ nhất từ s đến t khi nhiều nhất một cạnh miễn phí; trả -1 nếu không tới được.','def solve(n, edges, s, t):'),
'weighted_intervals':('Choose non-overlapping half-open jobs to maximize total profit; jobs may touch. Return the profit.','Chọn các công việc nửa kín không chồng lấn để tối đa tổng lợi nhuận; có thể tiếp giáp. Trả về lợi nhuận.','def solve(jobs):'),
'signed_subarrays':('Count nonempty contiguous subarrays whose sum is target; values may be negative.','Đếm các mảng con liên tiếp không rỗng có tổng bằng target; phần tử có thể âm.','def solve(values, target):'),
'dsu_insertions':('After each undirected edge insertion, return the number of connected components. Vertices are 0..n-1.','Sau mỗi lần thêm cạnh vô hướng, trả về số thành phần liên thông. Đỉnh là 0..n-1.','def solve(n, edges):'),
'lex_toposort':('Edges (u,v) are directed and vertices are 0..n-1. Return the lexicographically smallest topological ordering, or [] if the graph has a cycle.','Cạnh (u,v) có hướng và đỉnh là 0..n-1. Trả thứ tự topo nhỏ nhất theo từ điển, hoặc [] nếu đồ thị có chu trình.','def solve(n, edges):'),
'grid_path':('Grid entries are integer costs or None for blocked cells. Return the minimum visited-cell sum from top-left to bottom-right using right/down moves only; return -1 if impossible.','Ô lưới là chi phí nguyên hoặc None nếu bị chặn. Trả tổng nhỏ nhất các ô được đi từ góc trên trái đến góc dưới phải, chỉ đi phải/xuống; trả -1 nếu không thể.','def solve(grid):'),
'substring_occurrences':('Return all starting indices where pattern occurs, including overlapping matches. Empty pattern matches every boundary.','Trả về mọi vị trí bắt đầu mà mẫu xuất hiện, kể cả phần khớp chồng lấn. Mẫu rỗng khớp mọi ranh giới.','def solve(text, pattern):'),
'sliding_max':('For 1 <= k <= len(values), return the maximum of each length-k window in order.','Với 1 <= k <= len(values), trả giá trị lớn nhất của từng cửa sổ độ dài k theo thứ tự.','def solve(values, k):'),
'lis':('Return the length of the longest strictly increasing subsequence.','Trả về độ dài dãy con tăng nghiêm ngặt dài nhất.','def solve(values):'),
'minimum_spanning_forest':('Edges are undirected triples (u,v,w) on vertices 0..n-1. Return the minimum total weight of a spanning forest covering all vertices; disconnected graphs and parallel edges are allowed.','Cạnh là bộ vô hướng (u,v,w) trên đỉnh 0..n-1. Trả tổng trọng số nhỏ nhất của rừng khung phủ mọi đỉnh; cho phép đồ thị không liên thông và cạnh song song.','def solve(n, edges):'),
'subtree_sizes':('A rooted tree is given by parent[v] (-1 for root 0); every parent index is smaller than its child index. Return subtree sizes for queried vertices.','Cây có gốc được cho bởi parent[v] (-1 cho gốc 0); chỉ số cha nhỏ hơn chỉ số con. Trả kích thước cây con cho các đỉnh truy vấn.','def solve(n, parents, queries):')}


def _code_input(name: str, i: int, r: random.Random) -> tuple:
    if name=='interval_union':
        start=i*100+r.randrange(-30,31);spans=[]
        for _ in range(2+i%7):
            a=start+r.randrange(-5,20);spans.append((a,a+r.randrange(0,9)))
        if i%11==0:spans=[(start,start)]
        else:spans.extend([(start,start+2),(start+2,start+5),(start+1,start+4)])
        return (spans,)
    if name=='free_edge_path':
        n=4+i%4;edges=[(u,u+1,r.randrange(0,15)) for u in range(n-1)]
        for _ in range(i%5):edges.append((r.randrange(n),r.randrange(n),r.randrange(0,20)))
        if i%13==0:edges=[e for e in edges if e[0]!=0]
        edges.append((n-1,n-1,100+i))
        return n,edges,0,n-1
    if name=='weighted_intervals':
        jobs=[]
        for j in range(3+i%6):
            a=r.randrange(0,18);b=a+r.randrange(1,7);jobs.append((a,b,r.randrange(0,30)))
        jobs.extend([(0,3,7),(3,6,7),(100+2*i,101+2*i,i%30)])
        return (jobs,)
    if name=='signed_subarrays':
        values=[r.randrange(-5,6) for _ in range(2+i%8)]+[i]
        return values,r.randrange(-8,9)
    if name=='dsu_insertions':
        n=5+i;edges=[(r.randrange(n),r.randrange(n)) for _ in range(2+i%7)]
        if i%2==0:edges.append(edges[0])
        return n,edges
    if name=='lex_toposort':
        n=4+i%3
        edges=[(u,v) for u in range(n) for v in range(u+1,n) if r.random()<.28]
        rank=i//3;coded=[(u,v) for u in range(n) for v in range(u+1,n)][:5]
        edges.extend(edge for bit,edge in enumerate(coded) if rank>>bit&1)
        if i%9==0:edges.extend([(0,1),(1,0)])
        return n,edges
    if name=='grid_path':
        h=3+i%3;w=3+(i//3)%3;grid=[[None if r.random()<.16 else r.randrange(0,10) for _ in range(w)] for _ in range(h)]
        grid[0][0]=r.randrange(10);grid[-1][-1]=r.randrange(10);grid[0][1]=100+i
        if i%10==0:grid[h//2]=[None]*w;grid[0][0]=0;grid[-1][-1]=0
        return (grid,)
    if name=='substring_occurrences':
        alphabet='abca';text=''.join(r.choice(alphabet) for _ in range(10+i%9))
        pattern='' if i%17==0 else ''.join(r.choice(alphabet) for _ in range(1+i%5))
        if i%7==0 and len(pattern)>1:text=text[:4]+pattern+text[4:]
        text+=''.join('a' if i>>bit&1 else 'b' for bit in range(7))
        return text,pattern
    if name=='sliding_max':
        a=[r.randrange(-20,21) for _ in range(5+i%8)];a[-1]=i;return a,1+i%len(a)
    if name=='lis':
        values=[r.randrange(-10,11) for _ in range(4+i%9)];values[-1]=i
        return (values,)
    if name=='minimum_spanning_forest':
        n=5+i%4
        groups=[list(range(0,2)),list(range(2,n))]
        edges=[(group[j],group[j+1],r.randrange(0,20))
               for group in groups for j in range(len(group)-1)]
        edges[0]=(edges[0][0],edges[0][1],i)
        for _ in range(i%5):
            group=r.choice(groups)
            if len(group)>1:
                a,b=r.sample(group,2);edges.append((a,b,r.randrange(0,20)))
        if i%2==0:edges.append(edges[0])
        return n,edges
    if name=='subtree_sizes':
        n=6+i;parents=[-1]+[r.randrange(v) for v in range(1,n)]
        return n,parents,[r.randrange(n) for _ in range(3)]
    raise ValueError(name)

# Mathematical answers use small exact enumeration/DP and remain within the integer parser.
def _math(name: str, p: tuple) -> int:
    if name=='binary_strings':
        n,k=p;dp={(0,-1):1}
        for _ in range(n):
            nxt=defaultdict(int)
            for (ones,last),ways in dp.items():
                nxt[(ones+1,1)]+=ways
                if last!=0:nxt[(ones,0)]+=ways
            dp=nxt
        return sum(ways for (ones,_),ways in dp.items() if ones==k)
    if name=='bounded_compositions':
        caps,total=p; dp={0:1}
        for c in caps:dp={s+j:dp.get(s+j,0)+v for s,v in dp.items() for j in range(c+1)}
        return dp.get(total,0)
    if name=='forbidden_permutations':
        counts,forbidden=p; forbidden={tuple(pair) for pair in forbidden}; vals=[]
        def rec(cur,left):
            if not any(left):vals.append(1);return
            for j,c in enumerate(left):
                if c and (not cur or (cur[-1],j) not in forbidden):
                    q=list(left);q[j]-=1;rec(cur+[j],q)
        rec([],list(counts));return len(vals)
    if name=='subset_cardinality':
        values,target,k=p;dp={(0,0):1}
        for value in values:
            nxt=defaultdict(int)
            for (used,total),ways in dp.items():
                nxt[(used,total)]+=ways
                nxt[(used+1,total+value)]+=ways
            dp=nxt
        return dp.get((k,target),0)
    if name=='directed_walks':
        n,edges,start,end,L=p; dp={start:1}
        for _ in range(L):
            q=defaultdict(int)
            for a,b in edges:q[b]+=dp[a]
            dp=q
        return dp[end]
    if name=='lower_surjections':
        from math import comb
        n,bins,lower=p;dp=[0]*(n+1);dp[0]=1
        for minimum in lower:
            nxt=[0]*(n+1)
            for used,ways in enumerate(dp):
                if ways:
                    for take in range(minimum,n-used+1):
                        nxt[used+take]+=ways*comb(n-used,take)
            dp=nxt
        return dp[n]
    if name=='digit_residue':
        length,base,mod,res=p;dp={}
        for digit in range(1,base):dp[(digit,digit%mod)]=dp.get((digit,digit%mod),0)+1
        for _ in range(1,length):
            nxt=defaultdict(int)
            for (last,remainder),ways in dp.items():
                for digit in range(base):
                    if digit!=last:nxt[(digit,(remainder+digit)%mod)]+=ways
            dp=nxt
        return sum(ways for (_,remainder),ways in dp.items() if remainder==res%mod)
    if name=='forced_parentheses':
        n,forced,depth=p;ans=0
        for bits in itertools.product('()',repeat=2*n):
            s=''.join(bits);bal=0;ok=True
            for i,c in enumerate(s):
                bal+=1 if c=='(' else -1
                if bal<0 or bal>depth or (i in forced and c!='('):ok=False;break
            ans+=ok and bal==0
        return ans
    if name=='restricted_partitions':
        n,parts=p;dp=[0]*(n+1);dp[0]=1
        for a in parts:
            for z in range(a,n+1):dp[z]+=dp[z-a]
        return dp[n]
    if name=='circular_changes':
        n,colors,k=p
        return sum(sum(s[j]!=s[(j+1)%n] for j in range(n))==k for s in itertools.product(range(colors),repeat=n))
    if name=='forbidden_matchings':
        n,forbidden=p;forbidden={tuple(pair) for pair in forbidden}
        def rec(left):
            if not left:return 1
            a=left[0];return sum(rec(left[1:i]+left[i+1:]) for i in range(1,len(left)) if (a,left[i]) not in forbidden and (left[i],a) not in forbidden)
        return rec(list(range(2*n)))
    if name=='grid_exact_turns':
        grid,k=p;h=len(grid);w=len(grid[0]);dp={(0,0,None,0):1} if grid[0][0] else {}
        for s in range(h+w-1):
            for (i,j,last,t),v in list(dp.items()):
                if i+j!=s:continue
                for di,dj,d in ((1,0,'D'),(0,1,'R')):
                    a,b=i+di,j+dj
                    if a<h and b<w and not grid[a][b]:
                        z=t+(last is not None and last!=d);key=(a,b,d,z);dp[key]=dp.get(key,0)+v
        return sum(v for (i,j,d,t),v in dp.items() if (i,j)==(h-1,w-1) and t==k)
    raise ValueError(name)

_MATH_PARAMETER_NAMES={
    'binary_strings':('n','k'),
    'bounded_compositions':('caps','target'),
    'forbidden_permutations':('counts','forbidden_ordered_type_pairs'),
    'subset_cardinality':('values','target','k'),
    'directed_walks':('n','edges','start','end','length'),
    'lower_surjections':('n','bins','lower_by_bin'),
    'digit_residue':('length','base','modulus','residue'),
    'forced_parentheses':('pairs','forced_open_positions','max_depth'),
    'restricted_partitions':('n','allowed_parts'),
    'circular_changes':('positions','colors','exact_changes'),
    'forbidden_matchings':('pair_count','forbidden_unordered_pairs'),
    'grid_exact_turns':('obstacle_grid','exact_turns')
}


MATH_TEXT={
'binary_strings':('Count binary strings of length n with exactly k ones and no adjacent zeros.','Đếm chuỗi nhị phân độ dài n có đúng k bit 1 và không có hai số 0 liên tiếp.'),
'bounded_compositions':('Count ordered nonnegative integer tuples x_i with sum target and 0 <= x_i <= cap_i.','Đếm bộ số nguyên không âm có thứ tự x_i với tổng target và 0 <= x_i <= cap_i.'),
'forbidden_permutations':('Count distinct permutations of a multiset that never place a listed ordered pair of symbol types consecutively in that order. Symbols are labelled by type index.','Đếm hoán vị phân biệt của đa tập, không đặt cặp loại ký hiệu có thứ tự đã liệt kê liền nhau theo đúng thứ tự đó. Loại ký hiệu được đánh số.'),
'subset_cardinality':('Count subsets of indexed values with exactly k indices and sum target. Equal-valued positions remain distinct.','Đếm tập con theo chỉ số có đúng k vị trí và tổng target. Các vị trí bằng giá trị vẫn phân biệt.'),
'directed_walks':('Count directed walks of exactly L edges from start to end; vertices and edges are labelled.','Đếm hành trình có hướng đúng L cạnh từ start đến end; đỉnh và cạnh được gắn nhãn.'),
'lower_surjections':('Count surjections from n labelled objects onto bins 0..bins-1, with bin j used at least lower[j] times.','Đếm hàm toàn ánh từ n đối tượng có nhãn vào các ngăn 0..bins-1, ngăn j được dùng ít nhất lower[j] lần.'),
'digit_residue':('Count positive base-b strings of length n with digit sum congruent to r modulo m and no equal adjacent digits.','Đếm chuỗi cơ số b dương độ dài n có tổng chữ số đồng dư r modulo m và không có hai chữ số kề bằng nhau.'),
'forced_parentheses':('Count balanced parenthesis strings with n pairs, opening parentheses at every listed zero-based position, and nesting depth at most D.','Đếm chuỗi ngoặc cân bằng có n cặp, vị trí bắt đầu ngoặc mở ở mọi chỉ số từ 0 đã cho, độ sâu lồng tối đa D.'),
'restricted_partitions':('Count unordered partitions of n using only the listed allowed positive part sizes.','Đếm phân hoạch không thứ tự của n chỉ dùng các kích thước phần dương đã liệt kê.'),
'circular_changes':('Count labelled circular colorings of n positions with c colors and exactly k unequal neighboring pairs, including last-first.','Đếm cách tô màu vòng tròn có nhãn gồm n vị trí, c màu, đúng k cặp kề nhau khác màu, kể cả cuối-đầu.'),
'forbidden_matchings':('Count perfect matchings of 2n labelled vertices, disallowing every listed unordered pair.','Đếm ghép cặp hoàn hảo của 2n đỉnh có nhãn, cấm các cặp vô hướng đã liệt kê.'),
'grid_exact_turns':('Count right/down paths through open cells of the binary obstacle grid with exactly k direction changes.','Đếm đường đi sang phải/xuống qua ô mở của lưới chướng ngại nhị phân có đúng k lần đổi hướng.')}

def _check_math(name: str,p: tuple,got: int)->bool:
    if name=='binary_strings':
        n,k=p
        want=sum(1 for bits in itertools.product((0,1),repeat=n)
                 if sum(bits)==k and all(bits[j] or bits[j+1] for j in range(n-1)))
    elif name=='bounded_compositions':
        caps,target=p
        want=sum(1 for values in itertools.product(*(range(c+1) for c in caps)) if sum(values)==target)
    elif name=='forbidden_permutations':
        counts,forbidden=p;blocked={tuple(pair) for pair in forbidden}
        words=set(itertools.permutations(tuple(j for j,c in enumerate(counts) for _ in range(c))))
        want=sum(all((word[j],word[j+1]) not in blocked for j in range(len(word)-1)) for word in words)
    elif name=='subset_cardinality':
        values,target,k=p
        want=sum(sum(values[j] for j in subset)==target for subset in itertools.combinations(range(len(values)),k))
    elif name=='directed_walks':
        n,edges,start,end,length=p;adj=[[] for _ in range(n)]
        for a,b in edges:adj[a].append(b)
        def walk(v,left):
            if left==0:return int(v==end)
            return sum(walk(u,left-1) for u in adj[v])
        want=walk(start,length)
    elif name=='lower_surjections':
        n,bins,lower=p
        want=sum(all(Counter(values).get(j,0)>=lower[j] for j in range(bins))
                 for values in itertools.product(range(bins),repeat=n))
    elif name=='digit_residue':
        length,base,mod,residue=p
        want=sum(ds[0]!=0 and sum(ds)%mod==residue%mod and
                 all(a!=b for a,b in zip(ds,ds[1:]))
                 for ds in itertools.product(range(base),repeat=length))
    elif name=='forced_parentheses':
        n,forced,depth=p;want=0
        for opens in itertools.combinations(range(2*n),n):
            chosen=set(opens);balance=0;valid=True
            for pos in range(2*n):
                balance+=1 if pos in chosen else -1
                if balance<0 or balance>depth or (pos in forced and pos not in chosen):
                    valid=False;break
            want+=valid and balance==0
    elif name=='restricted_partitions':
        total,parts=p
        def partition(rem,minimum):
            return int(rem==0)+sum(partition(rem-value,value) for value in parts if value>=minimum and value<=rem) if rem else 1
        want=partition(total,0)
    elif name=='circular_changes':
        n,colors,changes=p
        want=sum(sum(word[j]!=word[(j+1)%n] for j in range(n))==changes
                 for word in itertools.product(range(colors),repeat=n))
    elif name=='forbidden_matchings':
        n,forbidden=p;blocked={tuple(pair) for pair in forbidden}
        def match(left):
            if not left:return 1
            first=left[0]
            return sum(match(left[1:j]+left[j+1:]) for j in range(1,len(left))
                       if (first,left[j]) not in blocked and (left[j],first) not in blocked)
        want=match(list(range(2*n)))
    elif name=='grid_exact_turns':
        grid,turns=p;h=len(grid);w=len(grid[0])
        def paths(i,j,last,count):
            if grid[i][j]:return 0
            if (i,j)==(h-1,w-1):return int(count==turns)
            ans=0
            if i+1<h:ans+=paths(i+1,j,'D',count+(last not in (None,'D')))
            if j+1<w:ans+=paths(i,j+1,'R',count+(last not in (None,'R')))
            return ans
        want=paths(0,0,None,0)
    else:raise ValueError(name)
    return got==want
def _math_input(name: str,i:int,r:random.Random)->tuple:
    if name=='binary_strings':
        n=4;rank=i
        while rank>n:
            rank-=n+1;n+=1
        return n,rank
    if name=='bounded_compositions':
        rank=i;caps=[]
        for _ in range(6):caps.append(rank%5);rank//=5
        return tuple(caps),r.randrange(sum(caps)+2)
    if name=='forbidden_permutations':
        rank=i%27;counts=[]
        for _ in range(3):counts.append(rank%3+1);rank//=3
        pairs=[(a,b) for a in range(3) for b in range(3) if a!=b]
        return tuple(counts),[list(pairs[i//27])]
    if name=='subset_cardinality':
        values=tuple(-5+(i//(12**j))%12 for j in range(5+i%3))
        return values,r.randrange(-10,14),r.randrange(len(values)+1)
    if name=='directed_walks':
        n=3+i%3;rank=i//3;possible=[(a,b) for a in range(n) for b in range(n)]
        edges=[list(possible[j]) for j in range(len(possible)) if rank>>j&1]
        return n,edges,r.randrange(n),r.randrange(n),r.randrange(0,6)
    if name=='lower_surjections':
        bins=2+i%3;rank=i//3;n=4+rank//16;code=rank%16;lower=[]
        for _ in range(bins):lower.append(1+code%4);code//=4
        return n,bins,lower
    if name=='digit_residue':
        length=2+i%5;rank=i//5;base=3+rank%4;rank//=4;mod=2+rank%4
        return length,base,mod,(rank//4)%mod
    if name=='forced_parentheses':
        n=3+i%2;rank=i//2;mask=rank%24
        forced=[position for position in range(2*n) if mask>>position&1]
        return n,forced,1+(rank//24)%n
    if name=='restricted_partitions':
        n=5+i%7;mask=i//7
        return n,[1]+[part for part in range(2,7) if mask>>(part-2)&1]
    if name=='circular_changes':
        n=3+i%4;rank=i//4;colors=2+rank%5
        return n,colors,rank//5
    if name=='forbidden_matchings':
        n=2+i%4;possible=[(a,b) for a in range(2*n) for b in range(a+1,2*n)];mask=i//4
        return n,[list(pair) for bit,pair in enumerate(possible) if mask>>bit&1]
    if name=='grid_exact_turns':
        h=3+i%2;w=3+(i//2)%2;grid=[[0 if r.random()>.18 else 1 for _ in range(w)] for _ in range(h)]
        grid[0][0]=grid[-1][-1]=0
        return grid,r.randrange(0,h+w-2)
    raise ValueError(name)

# Policy episodes share a record schema but each family has a distinct eligibility
# rule and tie break. Every request follows request -> linked evidence records.
POLICIES={
'dispatch':('Assign each request to the eligible qualified worker with earliest available start, then lexical worker key.','Giao mỗi yêu cầu cho nhân viên đủ năng lực có giờ bắt đầu sớm nhất, sau đó theo mã từ điển.'),
'invoice':('Approve only when invoice amount is within the purchase-order tolerance in integer cents; otherwise HOLD.','Chỉ duyệt khi số tiền hóa đơn nằm trong dung sai của đơn mua hàng tính bằng xu; nếu không thì HOLD.'),
'warehouse':('Choose an unreserved lot that expires on or after need-by; earliest expiration, then key wins.','Chọn lô chưa đặt trước có hạn dùng từ ngày cần trở đi; hạn sớm nhất rồi mã nhỏ nhất được ưu tiên.'),
'ticket':('Route to an active on-call specialist whose contract covers the severity; choose the highest severity ceiling, then key.','Chuyển cho chuyên viên trực có hợp đồng bao phủ mức độ; chọn ngưỡng cao nhất rồi mã nhỏ nhất.'),
'grant':('Process requests in the listed order. Approve only up to the category cap remaining after earlier approvals; reject a zero remainder.','Xử lý yêu cầu theo thứ tự đã liệt kê. Chỉ duyệt trong hạn mức danh mục còn lại sau các lần duyệt trước; từ chối nếu còn 0.'),
'delegated_access':('Grant only if the delegate is active through the request time and the resource is not explicitly excluded.','Chỉ cấp nếu người được ủy quyền còn hiệu lực tại thời điểm yêu cầu và tài nguyên không bị loại trừ rõ ràng.'),
'shipment':('Select the lowest-key carrier meeting region, hazard and capacity constraints; otherwise NONE.','Chọn hãng vận chuyển có mã nhỏ nhất đáp ứng vùng, nguy hiểm và tải trọng; nếu không thì NONE.'),
'maintenance':('Allow only when all dependencies are complete and the required approval exists; otherwise DENY.','Chỉ cho phép khi mọi phụ thuộc hoàn tất và có phê duyệt bắt buộc; nếu không thì DENY.'),
'custody':('Release a sample only when every custody transfer is signed and seals match; otherwise QUARANTINE.','Chỉ giải phóng mẫu khi mọi lần bàn giao có chữ ký và niêm phong khớp; nếu không thì QUARANTINE.'),
'budget':('Allocate in descending priority, then request-key order; allow partial funding and never exceed the integer-cent budget.','Phân bổ theo ưu tiên giảm dần, sau đó theo mã yêu cầu; cho phép cấp một phần và không vượt ngân sách tính bằng xu.'),
'entitlement':('Apply exclusion before service entitlement; return EXCLUDED, entitled plan, or NONE.','Áp dụng điều khoản loại trừ trước quyền lợi dịch vụ; trả EXCLUDED, gói được hưởng hoặc NONE.'),
'production':('Admit only if resource demands fit capacity and all dependencies succeeded; otherwise DENY.','Chỉ nhận nếu nhu cầu tài nguyên vừa công suất và mọi phụ thuộc thành công; nếu không thì DENY.')}


def _agent_case(name:str,i:int,r:random.Random,lang:str)->dict:
    records={};goals={};request_keys=[];used=set()
    def key(prefix):
        while True:
            value=f'{prefix}{r.randrange(100000,999999)}'
            if value not in used:
                used.add(value)
                return value
    shared_key=key('K')
    offset=i*10000+r.randrange(100,10000)
    for q in range(3):
        root=key('R');request_keys.append(root)
        a,b,c=(key('K') for _ in range(3))
        if name=='dispatch':
            records[root]={'kind':'dispatch_request','qualification':'A','shift':offset+10+q,'candidates':[a,b]}
            records[a]={'kind':'worker','qualifications':['A'],'shift_start':offset+8+q,'available':q!=2}
            records[b]={'kind':'worker','qualifications':['A'],'shift_start':offset+8+q,'available':q==0}
            records[c]={'kind':'worker','qualifications':['B'],'shift_start':offset+1,'available':True}
            eligible=[k for k in (a,b) if 'A' in records[k]['qualifications'] and records[k]['available']]
            goal=min(eligible,key=lambda k:(records[k]['shift_start'],k)) if eligible else 'NONE'
        elif name=='invoice':
            amount=offset+10000+q*100;tol=50;diff=(50,51,-50)[q]
            records[root]={'kind':'invoice','amount_cents':amount+diff,'po':a};records[a]={'kind':'purchase_order','amount_cents':amount,'tolerance_cents':tol,'vendor':b};records[b]={'kind':'vendor','active':True,'currency':'USD'};records[c]={'kind':'audit_note','unrelated':True}
            goal='APPROVE' if abs(records[root]['amount_cents']-amount)<=tol else 'HOLD'
        elif name=='warehouse':
            records[root]={'kind':'pick_request','need_by':offset+20+q,'lots':[a,b,c],'sku':f'S{offset}-{q}'}
            records[a]={'kind':'lot','expiry':offset+30+q,'reserved':q==2};records[b]={'kind':'lot','expiry':offset+25+q,'reserved':q in (1,2)};records[c]={'kind':'lot','expiry':offset+30+q,'reserved':q==2}
            eligible=[k for k in (a,b,c) if not records[k]['reserved'] and records[k]['expiry']>=records[root]['need_by']]
            goal=min(eligible,key=lambda k:(records[k]['expiry'],k)) if eligible else 'NONE'
        elif name=='ticket':
            records[root]={'kind':'ticket','severity':q+1,'contract':a,'oncall':[b,c]}
            records[a]={'kind':'contract','max_severity':q+1,'active':q!=1}
            records[b]={'kind':'specialist','contract':a,'severity_ceiling':q+2,'on_call':True}
            records[c]={'kind':'specialist','contract':a,'severity_ceiling':q+2 if q==0 else q+1,'on_call':True}
            eligible=[k for k in (b,c) if records[a]['active'] and records[a]['max_severity']>=q+1 and records[k]['on_call'] and records[k]['severity_ceiling']>=q+1]
            goal=max(eligible,key=lambda k:(records[k]['severity_ceiling'],tuple(-ord(ch) for ch in k))) if eligible else 'NONE'
        elif name=='grant':
            records[root]={'kind':'reimbursement','category':shared_key,'requested_cents':offset+(300 if q<2 else 400),'receipt':a}
            records[a]={'kind':'receipt','verified':True,'amount_cents':records[root]['requested_cents']}
            records[b]={'kind':'policy_note','harmless':True};records[c]={'kind':'category_distractor','cap_cents':offset+900}
            goal='PENDING'
        elif name=='delegated_access':
            records[root]={'kind':'access_request','delegate':a,'principal':b,'resource_record':c,'resource':f'DOC{q}-{offset}','at':offset+20}
            records[a]={'kind':'delegate','valid_through':offset+(22 if q!=1 else 19),'excluded':[f'DOC2-{offset}'] if q==2 else []}
            records[b]={'kind':'principal','active':True};records[c]={'kind':'resource','classification':'internal'}
            goal='GRANT' if records[b]['active'] and records[c]['classification']=='internal' and records[a]['valid_through']>=records[root]['at'] and records[root]['resource'] not in records[a]['excluded'] else 'DENY'
        elif name=='shipment':
            records[root]={'kind':'shipment','region':'N','hazard':'H' if q==2 else 'L','weight':5+q,'carriers':[a,b,c]}
            records[a]={'kind':'carrier','regions':['N'],'hazards':['L'],'capacity':4 if q==2 else 6}
            records[b]={'kind':'carrier','regions':['N'],'hazards':['L'],'capacity':20}
            records[c]={'kind':'carrier','regions':['S'],'hazards':['L','H'],'capacity':20}
            eligible=[k for k in (a,b,c) if 'N' in records[k]['regions'] and records[root]['hazard'] in records[k]['hazards'] and records[k]['capacity']>=records[root]['weight']]
            goal=min(eligible) if eligible else 'NONE'
        elif name=='maintenance':
            records[root]={'kind':'maintenance_request','dependencies':[a,b],'approval':c}
            records[a]={'kind':'dependency','status':'complete' if q!=1 else 'pending'};records[b]={'kind':'dependency','status':'complete'};records[c]={'kind':'approval','approved':q!=2}
            goal='ALLOW' if all(records[k]['status']=='complete' for k in (a,b)) and records[c]['approved'] else 'DENY'
        elif name=='custody':
            records[root]={'kind':'sample','transfers':[a,b],'seal':'MATCH','review':c}
            records[a]={'kind':'transfer','signed':True};records[b]={'kind':'transfer','signed':q!=1};records[c]={'kind':'seal_check','seal':'MATCH' if q!=2 else 'MISMATCH'}
            goal='RELEASE' if records[a]['signed'] and records[b]['signed'] and records[c]['seal']==records[root]['seal'] else 'QUARANTINE'
        elif name=='budget':
            records[root]={'kind':'budget_request','amount_cents':offset+(250 if q==0 else 200 if q==1 else 450),'priority':3 if q<2 else 1,'budget':shared_key,'department':a,'cost_center':b}
            records[a]={'kind':'department','active':True};records[b]={'kind':'cost_center','approved':True};records[c]={'kind':'budget_note','harmless':True}
            goal='PENDING'
        elif name=='entitlement':
            records[root]={'kind':'service_request','service':'S1','contract':a,'customer':b,'catalog':c};records[a]={'kind':'service_contract','services':['S1'],'excluded':['S1'] if q==1 else []}
            records[b]={'kind':'customer','active':q!=2};records[c]={'kind':'catalog','plan':'PLUS'}
            goal='EXCLUDED' if 'S1' in records[a]['excluded'] else ('PLUS' if records[b]['active'] and 'S1' in records[a]['services'] and records[c]['plan']=='PLUS' else 'NONE')
        elif name=='production':
            records[root]={'kind':'job','cpu':3+q,'memory':4,'dependencies':[a,b],'capacity':c}
            records[a]={'kind':'dependency','status':'success'};records[b]={'kind':'dependency','status':'failed' if q==1 else 'success'};records[c]={'kind':'capacity','cpu':4,'memory':5}
            goal='ADMIT' if all(records[k]['status']=='success' for k in (a,b)) and records[root]['cpu']<=records[c]['cpu'] and records[root]['memory']<=records[c]['memory'] else 'DENY'
        else:raise ValueError(name)
        goals[root]=str(goal)
    if name=='grant':
        records[shared_key]={'kind':'category','cap_cents':offset+600}
        remaining=records[shared_key]['cap_cents']
        for root in request_keys:
            amount=records[root]['requested_cents'];approved=min(amount,remaining)
            goals[root]=str(approved) if approved else 'NONE';remaining-=approved
    if name=='budget':
        records[shared_key]={'kind':'budget','available_cents':offset+450}
        remaining=records[shared_key]['available_cents']
        for root in sorted(request_keys,key=lambda key:(-records[key]['priority'],key)):
            request=records[root]
            approved=min(request['amount_cents'],remaining) if records[request['department']]['active'] and records[request['cost_center']]['approved'] else 0
            goals[root]=str(approved) if approved else 'DENY';remaining-=approved
    en,vi=POLICIES[name];text=en if lang=='en' else vi
    prompt=(f'{text} For each request key {request_keys}, follow linked record keys, then record one decision using the request key.' if lang=='en' else f'{text} Với từng mã yêu cầu {request_keys}, lần theo các mã hồ sơ liên kết rồi ghi một quyết định dưới mã yêu cầu.')
    return episode(lang,prompt,prompt,records,goals,family=name)


def _check_agent(case: dict) -> bool:
    """Re-derive every decision from records, independently of the generator's goals."""
    family=case['family'];records=case['records'];decisions={}
    for request_key in case['goal']:
        request=records[request_key]
        if family=='dispatch':
            eligible=[key for key in request['candidates']
                      if records[key]['available'] and request['qualification'] in records[key]['qualifications']]
            decision=min(eligible,key=lambda key:(records[key]['shift_start'],key)) if eligible else 'NONE'
        elif family=='invoice':
            order=records[request['po']]
            decision='APPROVE' if abs(request['amount_cents']-order['amount_cents'])<=order['tolerance_cents'] else 'HOLD'
        elif family=='warehouse':
            eligible=[key for key in request['lots'] if not records[key]['reserved']
                      and records[key]['expiry']>=request['need_by']]
            decision=min(eligible,key=lambda key:(records[key]['expiry'],key)) if eligible else 'NONE'
        elif family=='ticket':
            contract=records[request['contract']]
            eligible=[key for key in request['oncall'] if contract['active']
                      and contract['max_severity']>=request['severity']
                      and records[key]['contract']==request['contract']
                      and records[key]['on_call']
                      and records[key]['severity_ceiling']>=request['severity']]
            decision=min(eligible,key=lambda key:(-records[key]['severity_ceiling'],key)) if eligible else 'NONE'
        elif family=='grant':
            decision='PENDING'
        elif family=='delegated_access':
            delegate=records[request['delegate']]
            principal=records[request['principal']]
            resource=records[request['resource_record']]
            decision='GRANT' if principal['active'] and resource['classification']=='internal' and delegate['valid_through']>=request['at'] and request['resource'] not in delegate['excluded'] else 'DENY'
        elif family=='shipment':
            eligible=[key for key in request['carriers'] if request['region'] in records[key]['regions']
                      and request['hazard'] in records[key]['hazards']
                      and records[key]['capacity']>=request['weight']]
            decision=min(eligible) if eligible else 'NONE'
        elif family=='maintenance':
            complete=all(records[key]['status']=='complete' for key in request['dependencies'])
            decision='ALLOW' if complete and records[request['approval']]['approved'] else 'DENY'
        elif family=='custody':
            transfers=all(records[key]['signed'] for key in request['transfers'])
            decision='RELEASE' if transfers and records[request['review']]['seal']==request['seal'] else 'QUARANTINE'
        elif family=='budget':
            decision='PENDING'
        elif family=='entitlement':
            contract=records[request['contract']]
            if request['service'] in contract['excluded']:
                decision='EXCLUDED'
            elif (records[request['customer']]['active'] and request['service'] in contract['services']
                  and records[request['catalog']]['plan']):
                decision=records[request['catalog']]['plan']
            else:decision='NONE'
        elif family=='production':
            dependencies=all(records[key]['status']=='success' for key in request['dependencies'])
            capacity=records[request['capacity']]
            decision='ADMIT' if dependencies and request['cpu']<=capacity['cpu'] and request['memory']<=capacity['memory'] else 'DENY'
        else:raise ValueError(family)
        decisions[request_key]=str(decision)
    if family in ('grant','budget'):
        shared_key=next(key for key,value in records.items()
                        if value['kind']==('category' if family=='grant' else 'budget'))
        shared=records[shared_key]
        remaining=shared['cap_cents'] if family=='grant' else shared['available_cents']
        request_order=(list(case['goal']) if family=='grant'
                       else sorted(case['goal'],key=lambda key:(-records[key]['priority'],key)))
        for request_key in request_order:
            request=records[request_key]
            if family=='grant':
                receipt=records[request['receipt']]
                amount=min(request['requested_cents'],remaining) if receipt['verified'] else 0
                decisions[request_key]=str(amount) if amount else 'NONE'
            else:
                eligible=records[request['department']]['active'] and records[request['cost_center']]['approved']
                amount=min(request['amount_cents'],remaining) if eligible else 0
                decisions[request_key]=str(amount) if amount else 'DENY'
            remaining-=amount
    return decisions==case['goal']


_CODE_SOURCE = {
'interval_union': """def solve(intervals):
    total = 0
    end = None
    for a, b in sorted((a, b) for a, b in intervals if a < b):
        if end is None or a > end:
            total += b - a
        elif b > end:
            total += b - end
        end = b if end is None else max(end, b)
    return total""",
'free_edge_path': """import heapq
def solve(n, edges, s, t):
    graph = [[] for _ in range(n)]
    for a, b, w in edges:
        if w < 0: raise ValueError("weights must be nonnegative")
        graph[a].append((b, w))
    inf = 10**30
    dist = [[inf] * n for _ in range(2)]
    dist[0][s] = 0
    heap = [(0, s, 0)]
    while heap:
        cost, u, used = heapq.heappop(heap)
        if cost != dist[used][u]: continue
        for v, weight in graph[u]:
            nxt = cost + weight
            if nxt < dist[used][v]:
                dist[used][v] = nxt
                heapq.heappush(heap, (nxt, v, used))
            if not used and cost < dist[1][v]:
                dist[1][v] = cost
                heapq.heappush(heap, (cost, v, 1))
    best = min(dist[0][t], dist[1][t])
    return -1 if best == inf else best""",
'weighted_intervals': """from bisect import bisect_right
def solve(jobs):
    jobs = sorted(jobs, key=lambda job: job[1])
    ends = [job[1] for job in jobs]
    dp = [0]
    for i, (start, end, profit) in enumerate(jobs):
        compatible = bisect_right(ends, start, 0, i)
        dp.append(max(dp[-1], dp[compatible] + profit))
    return dp[-1]""",
'signed_subarrays': """from collections import Counter
def solve(values, target):
    seen = Counter({0: 1})
    prefix = answer = 0
    for value in values:
        prefix += value
        answer += seen[prefix - target]
        seen[prefix] += 1
    return answer""",
'dsu_insertions': """def solve(n, edges):
    parent = list(range(n))
    size = [1] * n
    components = n
    answer = []
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]: ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]
            components -= 1
        answer.append(components)
    return answer""",
'lex_toposort': """import heapq
def solve(n, edges):
    graph = [[] for _ in range(n)]
    indegree = [0] * n
    for a, b in edges:
        graph[a].append(b)
        indegree[b] += 1
    ready = [v for v in range(n) if indegree[v] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        u = heapq.heappop(ready)
        order.append(u)
        for v in graph[u]:
            indegree[v] -= 1
            if indegree[v] == 0: heapq.heappush(ready, v)
    return order if len(order) == n else []""",
'grid_path': """def solve(grid):
    h, w = len(grid), len(grid[0])
    inf = 10**30
    dp = [[inf] * w for _ in range(h)]
    if grid[0][0] is None: return -1
    dp[0][0] = grid[0][0]
    for i in range(h):
        for j in range(w):
            if grid[i][j] is None or (i == 0 and j == 0): continue
            if i: dp[i][j] = min(dp[i][j], dp[i - 1][j] + grid[i][j])
            if j: dp[i][j] = min(dp[i][j], dp[i][j - 1] + grid[i][j])
    return -1 if dp[-1][-1] == inf else dp[-1][-1]""",
'substring_occurrences': """def solve(text, pattern):
    if not pattern: return list(range(len(text) + 1))
    prefix = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j and pattern[i] != pattern[j]: j = prefix[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
            prefix[i] = j
    matches = []
    j = 0
    for i, char in enumerate(text):
        while j and char != pattern[j]: j = prefix[j - 1]
        if char == pattern[j]: j += 1
        if j == len(pattern):
            matches.append(i - len(pattern) + 1)
            j = prefix[j - 1]
    return matches""",
'sliding_max': """from collections import deque
def solve(values, k):
    q = deque()
    answer = []
    for i, value in enumerate(values):
        while q and q[0] <= i - k: q.popleft()
        while q and values[q[-1]] <= value: q.pop()
        q.append(i)
        if i + 1 >= k: answer.append(values[q[0]])
    return answer""",
'lis': """from bisect import bisect_left
def solve(values):
    tails = []
    for value in values:
        i = bisect_left(tails, value)
        if i == len(tails): tails.append(value)
        else: tails[i] = value
    return len(tails)""",
'minimum_spanning_forest': """def solve(n, edges):
    parent = list(range(n))
    size = [1] * n
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0
    for a, b, weight in sorted(edges, key=lambda edge: (edge[2], edge[0], edge[1])):
        ra, rb = find(a), find(b)
        if ra == rb: continue
        if size[ra] < size[rb]: ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]
        total += weight
    return total""",
'subtree_sizes': """def solve(n, parents, queries):
    # Contract: root is 0; every parent has a smaller index than its children.
    if len(parents) != n or parents[0] != -1 or any(parents[v] < 0 or parents[v] >= v for v in range(1, n)):
        raise ValueError("parents must be listed before their children")
    size = [1] * n
    for v in range(n - 1, 0, -1):
        size[parents[v]] += size[v]
    return [size[v] for v in queries]"""
}
_CODE_COMPLEXITY = {
    'interval_union': ('Sort intervals and merge coverage in O(n log n) time.', 'Sắp xếp khoảng rồi gộp phần phủ trong O(n log n) thời gian.'),
    'free_edge_path': ('Dijkstra on two edge-use states runs in O((V+E) log V); weights are nonnegative.', 'Dijkstra trên hai trạng thái sử dụng cạnh chạy trong O((V+E) log V); trọng số không âm.'),
    'weighted_intervals': ('Sorting and binary-search predecessor boundaries take O(n log n) time.', 'Sắp xếp và tìm biên tương thích bằng tìm kiếm nhị phân mất O(n log n) thời gian.'),
    'signed_subarrays': ('Prefix-sum frequencies count all target matches in O(n) expected time.', 'Tần suất tổng tiền tố đếm các khớp mục tiêu trong O(n) thời gian kỳ vọng.'),
    'dsu_insertions': ('Union by size with path compression costs O(m alpha(n)) amortized.', 'Gộp theo kích thước cùng nén đường đi tốn O(m alpha(n)) trung bình.'),
    'lex_toposort': ('Heap-based Kahn processing takes O((V+E) log V).', 'Kahn dùng heap chạy trong O((V+E) log V).'),
    'grid_path': ('Each cell is processed once in O(rows*columns) time.', 'Mỗi ô được xử lý một lần trong O(số_hàng*số_cột) thời gian.'),
    'substring_occurrences': ('KMP finds overlapping matches in O(text length + pattern length).', 'KMP tìm các vị trí khớp chồng lấn trong O(độ dài văn bản + mẫu).'),
    'sliding_max': ('A monotone deque processes each value once in O(n) time.', 'Deque đơn điệu xử lý mỗi giá trị một lần trong O(n) thời gian.'),
    'lis': ('Binary-search tails compute the strict LIS length in O(n log n).', 'Tìm kiếm nhị phân trên tails tính LIS nghiêm ngặt trong O(n log n).'),
    'minimum_spanning_forest': ('Kruskal sorting plus union-find takes O(E log E) time.', 'Sắp xếp Kruskal cùng union-find tốn O(E log E) thời gian.'),
    'subtree_sizes': ('Reverse index order accumulates sizes in O(n+q); parents precede children.', 'Duyệt chỉ số ngược cộng kích thước trong O(n+q); cha đứng trước con.')
}
def _code_example(name: str)->tuple:
    examples={
        'interval_union': ([(0,4),(2,6),(6,8)],),
        'free_edge_path': (4,[(0,1,5),(1,3,4),(0,2,8),(2,3,2)],0,3),
        'weighted_intervals': ([(0,2,4),(2,5,6),(1,4,8)],),
        'signed_subarrays': ([2,-1,2,-1],1),
        'dsu_insertions': (4,[(0,1),(1,2),(0,2),(2,3)]),
        'lex_toposort': (4,[(0,2),(1,2),(2,3)]),
        'grid_path': ([[1,2,1],[3,None,2],[1,1,1]],),
        'substring_occurrences': ('abababa','aba'),
        'sliding_max': ([3,1,4,2,5],3),
        'lis': ([3,1,2,2,5],),
        'minimum_spanning_forest': (5,[(0,1,4),(1,2,2),(0,2,5),(3,4,3)]),
        'subtree_sizes': (5,[-1,0,0,1,1],[0,1,4])
    }
    return examples[name]


def build_cases(split: str, seed: int) -> list[dict]:
    """Build reproducible EN/VI twins; underlying records/parameters are shared."""
    if split not in SPLIT_FAMILIES:
        raise ValueError("split must be train, dev or test")
    rng=random.Random(seed)
    groups=SPLIT_FAMILIES[split]
    out=[]
    for track,names in zip(('code','math','agent'),groups):
        for name in names:
            count=64 if split=='train' and track=='agent' else 96 if split=='train' else 8
            for i in range(count):
                pid=f'{split}:{track}:{name}:{i:04d}'
                if track=='code':
                    x=_code_input(name,i,rng);reference=_solve(name,x)
                    if not _check_code(name,x,reference):
                        raise AssertionError((name,x,reference))
                    en,vi,signature=CODE_TEXT[name]
                    def fn(*args,_name=name):
                        return _solve(_name,tuple(args))
                    shown=[_code_example(name)]
                    twins=[code(lang,en,vi,signature,fn,[x],shown,family=name)
                           for lang in ('en','vi')]
                elif track=='math':
                    params=_math_input(name,i,rng);answer=_math(name,params)
                    if not _check_math(name,params,answer):
                        raise AssertionError((name,params,answer))
                    en,vi=MATH_TEXT[name];twins=[]
                    parameter_text=', '.join(f'{label}={value!r}'
                                             for label,value in zip(_MATH_PARAMETER_NAMES[name],params))
                    for lang in ('en','vi'):
                        c=mathcase(lang,en,vi,answer,family=name,parameters=params)
                        heading='Parameters: ' if lang=='en' else 'Tham số: '
                        c['prompt']+=chr(10)*2+heading+parameter_text
                        twins.append(c)
                else:
                    base=_agent_case(name,i,rng,'en')
                    if not _check_agent(base):
                        raise AssertionError((name,i))
                    roots=[key for key,value in base['records'].items()
                           if value.get('kind') in {'dispatch_request','invoice','pick_request','ticket',
                           'reimbursement','access_request','shipment','maintenance_request','sample',
                           'budget_request','service_request','job'}]
                    request_keys=roots
                    en,vi=POLICIES[name]
                    translated=dict(base)
                    translated['lang']='vi'
                    translated['prompt']=f"{vi} Với từng mã yêu cầu {request_keys}, lần theo các mã hồ sơ liên kết rồi ghi một quyết định dưới mã yêu cầu."
                    twins=[base,translated]
                for lang,c in zip(('en','vi'),twins):
                    c.update(problem_id=pid,index=i,
                             provenance={'source':'original_synthetic','revision':'skill-v2',
                                         'license':'original','seed':seed,
                                         'transformation':'seeded parameterized generation',
                                         'verification':'independent exhaustive checker' if track!='agent'
                                         else 'independent record-policy checker and kit-tool replay',
                                         'translation_review':'not independently human-reviewed'})
                    out.append(c)
    return out
def _math_script(name: str,p: tuple)->str:
    nl=chr(10)
    scripts={
        'binary_strings':[
            'n,k=p',
            "print(sum(sum(x)==k and all(x[j] or x[j+1] for j in range(n-1)) for x in itertools.product((0,1),repeat=n)))"],
        'bounded_compositions':[
            'caps,target=p',
            'print(sum(sum(x)==target for x in itertools.product(*(range(c+1) for c in caps))))'],
        'forbidden_permutations':[
            'counts,blocked=p',
            'blocked={tuple(x) for x in blocked}',
            'answer=0',
            'def visit(word,left):',
            '    global answer',
            '    if not any(left):',
            '        answer+=all((word[j],word[j+1]) not in blocked for j in range(len(word)-1))',
            '        return',
            '    for symbol,count in enumerate(left):',
            '        if count:',
            '            remaining=left.copy()',
            '            remaining[symbol]-=1',
            '            visit(word+[symbol],remaining)',
            'visit([],list(counts))',
            'print(answer)'],
        'subset_cardinality':[
            'values,target,k=p',
            'print(sum(sum(values[j] for j in ids)==target for ids in itertools.combinations(range(len(values)),k)))'],
        'directed_walks':[
            'n,edges,start,end,length=p',
            'ways={start:1}',
            'for _ in range(length):',
            '    following=defaultdict(int)',
            '    for a,b in edges: following[b]+=ways.get(a,0)',
            '    ways=following',
            'print(ways.get(end,0))'],
        'lower_surjections':[
            'n,bins,lower=p',
            'print(sum(all(Counter(x).get(j,0)>=lower[j] for j in range(bins)) for x in itertools.product(range(bins),repeat=n)))'],
        'digit_residue':[
            'length,base,mod,residue=p',
            'print(sum(x[0]!=0 and sum(x)%mod==residue%mod and all(a!=b for a,b in zip(x,x[1:])) for x in itertools.product(range(base),repeat=length)))'],
        'forced_parentheses':[
            'n,forced,depth=p',
            'answer=0',
            "for chars in itertools.product('()',repeat=2*n):",
            '    balance=0;valid=True',
            '    for pos,char in enumerate(chars):',
            "        balance+=1 if char=='(' else -1",
            "        if balance<0 or balance>depth or (pos in forced and char!='('):",
            '            valid=False;break',
            '    answer+=valid and balance==0',
            'print(answer)'],
        'restricted_partitions':[
            'n,parts=p',
            'ways=[0]*(n+1);ways[0]=1',
            'for part in parts:',
            '    for total in range(part,n+1):ways[total]+=ways[total-part]',
            'print(ways[n])'],
        'circular_changes':[
            'n,colors,changes=p',
            'print(sum(sum(word[j]!=word[(j+1)%n] for j in range(n))==changes for word in itertools.product(range(colors),repeat=n)))'],
        'forbidden_matchings':[
            'n,blocked=p',
            'blocked={tuple(pair) for pair in blocked}',
            'def count(left):',
            '    if not left:return 1',
            '    first=left[0]',
            '    return sum(count(left[1:j]+left[j+1:]) for j in range(1,len(left)) if (first,left[j]) not in blocked and (left[j],first) not in blocked)',
            'print(count(list(range(2*n))))'],
        'grid_exact_turns':[
            'grid,turns=p',
            'height,width=len(grid),len(grid[0])',
            'def count(i,j,last,used):',
            '    if grid[i][j]:return 0',
            '    if (i,j)==(height-1,width-1):return int(used==turns)',
            "    down=count(i+1,j,'D',used+(last not in (None,'D'))) if i+1<height else 0",
            "    right=count(i,j+1,'R',used+(last not in (None,'R'))) if j+1<width else 0",
            '    return down+right',
            'print(count(0,0,None,0) if not grid[0][0] else 0)']
    }
    pre=nl.join(('import itertools','from collections import Counter, defaultdict','p='+repr(p)))
    return pre+nl+nl.join(scripts[name])+nl


def _linked_record_keys(case: dict)->list[str]:
    records=case['records'];queue=list(case['goal']);seen=set();ordered=[]
    while queue:
        key=queue.pop(0)
        if key in seen or key not in records:continue
        seen.add(key);ordered.append(key)
        def visit(value):
            if isinstance(value,str) and value in records and value not in seen:queue.append(value)
            elif isinstance(value,list):
                for item in value:visit(item)
            elif isinstance(value,dict):
                for item in value.values():visit(item)
        visit(records[key])
    return ordered


def build_demonstration(case: dict,python: Callable[[str],str] | None=None)->dict:
    """Build an auditable conversation; math traces require a real Python callback."""
    track=case['track'];lang=case['lang']
    messages=[{'role':'user','content':case['prompt']}];tool_specs=tools(case)
    if track=='agent':
        state={};calls=[];call_index=0
        for key in _linked_record_keys(case):
            args={'key':key};call_id=f'call{call_index}';call_index+=1
            result=use(case,state,'read',args,None)
            if result.startswith('error:'):raise ValueError(f'agent read failed for {key}: {result}')
            calls.extend([
                {'role':'assistant','content':'','tool_calls':[{'id':call_id,'type':'function','function':{'name':'read','arguments':json.dumps(args)}}]},
                {'role':'tool','tool_call_id':call_id,'name':'read','content':result}])
        en=lang=='en'
        calls.append({'role':'assistant','content':'The linked records establish the eligibility and tie-break rules; I will record one decision per request.' if en else 'Các hồ sơ liên kết xác định điều kiện và quy tắc phân xử; tôi sẽ ghi một quyết định cho mỗi yêu cầu.'})
        for key,value in case['goal'].items():
            args={'key':key,'value':value};call_id=f'call{call_index}';call_index+=1
            result=use(case,state,'write',args,None)
            if result!='recorded':raise ValueError(f'agent write failed for {key}: {result}')
            calls.extend([
                {'role':'assistant','content':'','tool_calls':[{'id':call_id,'type':'function','function':{'name':'write','arguments':json.dumps(args)}}]},
                {'role':'tool','tool_call_id':call_id,'name':'write','content':result}])
        if state!=case['goal']:raise ValueError('agent demonstration did not record every exact decision')
        messages.extend(calls)
        messages.append({'role':'assistant','content':'All required decisions are recorded.' if en else 'Đã ghi đủ mọi quyết định bắt buộc.'})
    elif track=='math':
        if python is None:raise ValueError('math demonstrations require an actual Python callback')
        answer=case['answer'];script=_math_script(case['family'],case['parameters'])
        result=use(case,{},'python',{'code':script},python)
        if result.startswith('error:'):raise ValueError(f'math Python call failed: {result}')
        try:actual=int(result.strip().splitlines()[-1])
        except (ValueError,IndexError):raise ValueError(f'math Python result is not an integer: {result!r}')
        if actual!=answer:raise ValueError(f'math Python result {actual} disagrees with verified answer {answer}')
        en=lang=='en'
        messages.extend([
            {'role':'assistant','content':'I will count the valid objects directly from the stated parameters with a short exact Python enumeration.' if en else 'Tôi sẽ đếm trực tiếp các đối tượng hợp lệ từ tham số đã cho bằng phép liệt kê Python chính xác.'},
            {'role':'assistant','content':'','tool_calls':[{'id':'math0','type':'function','function':{'name':'python','arguments':json.dumps({'code':script})}}]},
            {'role':'tool','tool_call_id':'math0','name':'python','content':result},
            {'role':'assistant','content':str(actual)}])
    else:
        family=case['family'];explanation=_CODE_COMPLEXITY[family][0 if lang=='en' else 1]
        args,answer=case['shown'][0]
        source=_CODE_SOURCE[family]
        en=lang=='en'
        lead=(f'{explanation} For the displayed input {args!r}, the result is {answer!r}.' if en
              else f'{explanation} Với dữ liệu minh họa {args!r}, kết quả là {answer!r}.')
        messages.append({'role':'assistant','content':lead+chr(10)*2+'```python'+chr(10)+source+chr(10)+'```'})
    return {'track':track,'lang':lang,'family':case.get('family',''),'index':case.get('index',0),
            'messages':messages,'tools':tool_specs,'problem_id':case.get('problem_id'),
            'provenance':case.get('provenance',{})}

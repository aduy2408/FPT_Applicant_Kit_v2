"""The 9 public practice tasks, each in English and Vietnamese with different data: 18 cases. The private test uses other tasks of the same kinds."""
import itertools, math, random, re
from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction
from bench import code, episode, mathcase

# ================================================================== code
def pins(r):
    a,b=r.choice([(1,3),(2,3),(1,4),(2,4)])
    def table(n):
        g=[0]*(n+1)
        for m in range(1,n+1):
            s={g[i]^g[m-t-i] for t in (a,b) if t<=m for i in range((m-t)//2+1)}
            if m>=2: s.add(g[m-1])                                    # one pin from an end
            v=0
            while v in s: v+=1
            g[m]=v
        return g
    def fn(rows):
        g=table(max(rows)); x=0; t=0
        for m in rows: x^=g[m]
        for m in rows:
            y=x^g[m]; seen=set()
            for k in (a,b):
                for i in range(m-k+1): t+=g[i]^g[m-k-i]==y; seen.add((k,i))
            if m>=2: t+=sum(g[m-1]==y for i in (0,m-1) if (1,i) not in seen)
        return t
    def gen(r,size): return [[r.randint(1,{'tiny':7,'mid':60,'max':1200}[size]) for _ in range({'tiny':r.randint(1,2),'mid':r.randint(3,12),'max':40}[size])]]
    return dict(sig='def solve(rows: list[int]) -> int',fn=fn,gen=gen,
      en=f'''Two players play with rows of pins that stand side by side. rows[i] is the number of pins in row i (1 to 40 rows, each with 1 to 1200 pins). On a turn, a player removes either {a} or {b} neighbouring standing pins of one row, or exactly one pin that stands at an end of a row with at least 2 pins. Removed pins leave a gap, so a row can fall apart into two separate rows, and pins on both sides of a gap are not neighbours. A player who cannot move loses. Two moves are different if they remove different pins. Return the number of different first moves after which the first player wins with best play (0 if there is none).''',
      vi=f'''Hai người chơi với các hàng ky đứng cạnh nhau. rows[i] là số ky trong hàng i (từ 1 đến 40 hàng, mỗi hàng có từ 1 đến 1200 ky). Mỗi lượt, người chơi lấy đi {a} hoặc {b} ky còn đứng kề nhau của cùng một hàng, hoặc đúng một ky đứng ở đầu mút của một hàng có ít nhất 2 ky. Ky bị lấy đi để lại khoảng trống, nên một hàng có thể tách thành hai hàng riêng, và các ky ở hai bên khoảng trống không kề nhau. Ai không còn nước đi thì thua. Hai nước đi khác nhau nếu chúng lấy đi những ky khác nhau. Trả về số nước đi đầu tiên khác nhau mà sau đó người đi trước thắng nếu cả hai chơi tối ưu (0 nếu không có).''')

def strip(r):
    P=1_000_000_007; ring=r.random()<.5
    def fn(w,n,k):
        import numpy as np
        M=1<<w; inside=[sum((m>>i&1)==(m>>((i+1)%w)&1) for i in range(w if ring and w>2 else w-1)) for m in range(M)]
        st=np.zeros((M,k+1),dtype=np.int64)
        for m in range(M):
            if inside[m]<=k: st[m,inside[m]]=1
        for _ in range(n-1):
            nx=np.zeros_like(st)
            for m in range(M):
                for p in range(M):
                    e=inside[m]+w-bin(m^p).count('1')
                    if e<=k: nx[m,e:]+=st[p,:k+1-e]
                nx[m]%=P
            st=nx
        return int(st[:,k].sum()%P)
    def gen(r,size):
        w,n={'tiny':(r.randint(1,3),r.randint(1,4)),'mid':(r.randint(2,4),r.randint(5,20)),'max':(5,60)}[size]; E=w*(n-1)+n*(w if ring and w>2 else w-1)
        return [w,n,r.randint(E//4,max(E//4,3*E//4))]
    en=' In addition, the first and the last cell of every column are neighbours if w is at least 3.' if ring else ''; vi=' Ngoài ra, ô đầu và ô cuối của mỗi cột cũng kề nhau nếu w ít nhất bằng 3.' if ring else ''
    return dict(sig='def solve(w: int, n: int, k: int) -> int',fn=fn,gen=gen,
      en=f'''A magnetic film is a grid with w cells in each column and n columns (1 <= w <= 5, 1 <= n <= 60). Every cell is magnetised up or down. Two cells are neighbours if they share an edge.{en} Return the number of states of the film in which exactly k pairs of neighbouring cells have the same direction, modulo 1000000007. k is never negative and at most the number of neighbouring pairs.''',
      vi=f'''Một màng từ là lưới có w ô trong mỗi cột và n cột (1 <= w <= 5, 1 <= n <= 60). Mỗi ô có chiều từ hóa hướng lên hoặc hướng xuống. Hai ô kề nhau nếu chúng có chung cạnh.{vi} Trả về số trạng thái của màng trong đó có đúng k cặp ô kề nhau cùng chiều, lấy theo modulo 1000000007. k không âm và không vượt quá số cặp ô kề nhau.''')

def limiter(r):
    CAP,GAIN,STEP,LOCK,FAILS,WIN=r.randint(8,15),r.randint(1,3),r.randint(4,9),r.randint(20,60),r.randint(2,3),r.randint(10,40)
    def fn(requests):
        U={}; out=[]
        for t,u,c in requests:
            s=U.setdefault(u,dict(level=CAP,time=t,lock=-1,bad=[]))
            if t<s['lock']: out.append('locked'); continue
            if s['lock']>=0: s['level']=CAP//2; s['time']=s['lock']; s['lock']=-1; s['bad']=[]
            k=(t-s['time'])//STEP; s['time']+=k*STEP; s['level']=min(CAP,s['level']+k*GAIN)
            if s['level']==CAP: s['time']=t
            if c<=s['level']: s['level']-=c; out.append('ok'); continue
            s['bad']=[x for x in s['bad'] if x>t-WIN]+[t]
            if len(s['bad'])>=FAILS: s['lock']=t+LOCK; out.append('lock')
            else: out.append('refused')
        return out
    def gen(r,size):
        n,T,U={'tiny':(r.randint(1,8),60,2),'mid':(200,1500,5),'max':(5000,200000,40)}[size]; ts=sorted(r.randint(0,T) for _ in range(n))
        return [[[t,r.randrange(U),r.randint(1,CAP+1)] for t in ts]]
    return dict(sig='def solve(requests: list[list[int]]) -> list[str]',fn=fn,gen=gen,
      en=f'''A server limits its users. requests holds up to 5000 entries [time, user, cost], ordered by time (times are integers from 0 to 200000, and several requests can have the same time; they are handled in list order). Every user has an own account with a level. Rules:
1. At a user's first request, the level is {CAP}, which is also the maximum, and the refill clock starts at that time.
2. Refill: for every full {STEP} time units that have passed on the refill clock, the level rises by {GAIN}, but never above {CAP}. The clock moves forward only by the full steps that were counted, so left-over time is kept. Exception: whenever the level is at the maximum after the refill of a request has been worked out, the clock is set to the time of that request.
3. After the refill, a request is accepted if its cost is not more than the level. The cost is then taken off the level, and the result is "ok".
4. Otherwise the request fails and the level stays as it is. If this user now has {FAILS} failed requests with times later than (current time - {WIN}), including this one, the user is locked and the result is "lock". Otherwise the result is "refused".
5. A lock that starts at time t lasts until time t + {LOCK}. Requests before that time get the result "locked" and change nothing. From time t + {LOCK} on, the user is unlocked: the level is {CAP//2}, the refill clock starts at t + {LOCK}, and earlier failures are forgotten.
Return the list of results, one per request.''',
      vi=f'''Một máy chủ giới hạn người dùng của mình. requests chứa tối đa 5000 mục [time, user, cost], xếp theo thời gian (thời gian là số nguyên từ 0 đến 200000, nhiều yêu cầu có thể cùng thời điểm và được xử lý theo thứ tự trong danh sách). Mỗi người dùng có một tài khoản riêng với một mức (level). Quy tắc:
1. Ở yêu cầu đầu tiên của người dùng, mức bằng {CAP}, cũng là mức tối đa, và đồng hồ nạp bắt đầu chạy từ thời điểm đó.
2. Nạp: cứ mỗi {STEP} đơn vị thời gian trọn vẹn đã trôi qua trên đồng hồ nạp, mức tăng thêm {GAIN}, nhưng không vượt quá {CAP}. Đồng hồ chỉ tiến lên theo số bước trọn vẹn đã tính, nên phần thời gian lẻ được giữ lại. Ngoại lệ: mỗi khi mức đạt tối đa sau khi tính xong phần nạp của một yêu cầu, đồng hồ được đặt về thời điểm của yêu cầu đó.
3. Sau khi nạp, yêu cầu được chấp nhận nếu cost không lớn hơn mức. Khi đó mức bị trừ đi cost và kết quả là "ok".
4. Nếu không, yêu cầu thất bại và mức giữ nguyên. Nếu lúc này người dùng có {FAILS} yêu cầu thất bại với thời điểm muộn hơn (thời điểm hiện tại - {WIN}), tính cả yêu cầu này, thì người dùng bị khóa và kết quả là "lock". Nếu chưa đủ thì kết quả là "refused".
5. Lần khóa bắt đầu tại thời điểm t kéo dài đến thời điểm t + {LOCK}. Các yêu cầu trước thời điểm đó nhận kết quả "locked" và không làm thay đổi gì. Từ thời điểm t + {LOCK} trở đi, người dùng được mở khóa: mức bằng {CAP//2}, đồng hồ nạp bắt đầu tại t + {LOCK}, và các lần thất bại trước đó được xóa bỏ.
Trả về danh sách kết quả, mỗi yêu cầu một kết quả.''')

def code_case(make,lang,r):
    f=make(r); tiny=sorted((f['gen'](r,'tiny') for _ in range(40)),key=lambda a:len(repr(a))); shown=[]; seen=set()
    for a in tiny[12:]:                                                   # three small examples with different results
        y=repr(f['fn'](*a))
        if y not in seen and len(shown)<3: seen.add(y); shown.append(a)
    tests=[a for a in tiny if a not in shown][::3]+[f['gen'](r,'mid') for _ in range(8)]+[f['gen'](r,'max') for _ in range(3)]
    return code(lang,f['en'],f['vi'],f['sig'],f['fn'],tests,shown,family=make.__name__)

# ================================================================== math
def grundy(S,N):
    g=[]
    for n in range(N+1):
        s={g[n-x] for x in S if x<=n}; v=0
        while v in s: v+=1
        g.append(v)
    return g
def piles_answer(S,N):
    L=2000; g=grundy(S,L); q=next(q for q in range(1,200) if all(g[i]==g[i+q] for i in range(300,L-q))); n=defaultdict(int)
    for i in range(1,min(N,300+q)+1): n[g[i]]+=1
    for i in range(300+q+1,min(N,300+2*q)+1): n[g[i]]+=(N-i)//q+1
    return sum(n[a]*n[b]*n[a^b] for a in list(n) for b in list(n) if a^b in n)
def piles(r):
    S=tuple(sorted(r.sample(range(2,12),r.choice([3,4])))); N=r.randint(10**7,10**9); s=', '.join(map(str,S[:-1])); a=piles_answer(S,N)
    return a,f'Two players play with three piles of stones. In turn, a player chooses one pile and removes exactly {s} or {S[-1]} stones from it. A player who has no legal move loses. The piles have a, b and c stones, where a, b and c are integers from 1 to {N}. For how many ordered triples (a, b, c) does the player who moves second win with best play?',\
      f'Hai người chơi với ba đống sỏi. Đến lượt mình, người chơi chọn một đống và lấy đi đúng {s} hoặc {S[-1]} viên từ đống đó. Ai không còn nước đi hợp lệ thì thua. Ba đống có a, b và c viên, trong đó a, b, c là các số nguyên từ 1 đến {N}. Có bao nhiêu bộ ba có thứ tự (a, b, c) mà người đi sau thắng nếu cả hai đều chơi tối ưu?'
def cables_answer(n,d,k):
    """labelled trees: codes of length n-2 where exactly n-k labels appear, each at most d-1 times"""
    st={(0,0):1}
    for _ in range(n):
        nx=defaultdict(int)
        for (used,length),c in st.items():
            nx[(used,length)]+=c
            for j in range(1,d):
                if length+j<=n-2: nx[(used+1,length+j)]+=c*math.comb(length+j,j)
        st=nx
    return st.get((n-k,n-2),0)
def cables(r):
    while True:
        n,d=r.randint(14,24),r.choice([3,4,5]); k=r.randint(4,n//2+2); a=cables_answer(n,d,k)
        if a: break
    return a,f'{n} computers numbered 1 to {n} are joined by cables into one network. Each cable joins two computers, and between any two computers there is exactly one path of cables. No computer has more than {d} cables, and exactly {k} computers have only one cable. How many different networks are possible? Two networks are different if some pair of computers is joined directly in one but not in the other.',\
      f'{n} máy tính đánh số từ 1 đến {n} được nối bằng cáp thành một mạng. Mỗi dây cáp nối hai máy tính, và giữa hai máy bất kỳ có đúng một đường đi qua các dây cáp. Không máy nào có quá {d} dây cáp, và đúng {k} máy chỉ có một dây cáp. Có thể có bao nhiêu mạng khác nhau? Hai mạng khác nhau nếu có một cặp máy được nối trực tiếp trong mạng này nhưng không được nối trực tiếp trong mạng kia.'
def tiles_answer(R,C,k):
    """L-shaped triples and exactly k single squares, cell by cell. State: filled cells of the next C+1 cells, singles used"""
    st={(0,0):1}
    for i in range(R):
        for j in range(C):
            nx=defaultdict(int)
            for (m,s),c in st.items():                                    # bit t of m: cell (i*C+j+t) already filled
                if m&1: nx[(m>>1,s)]+=c; continue
                if s<k: nx[(m>>1,s+1)]+=c
                right=j+1<C and not m>>1&1; down=i+1<R; dn=not m>>C&1; dr=not m>>(C+1)&1; dl=j>0 and not m>>(C-1)&1
                if right and down and dn: nx[((m|2|1<<C)>>1,s)]+=c
                if right and down and dr: nx[((m|2|1<<(C+1))>>1,s)]+=c
                if down and j+1<C and dn and dr: nx[((m|1<<C|1<<(C+1))>>1,s)]+=c
                if down and dl and dn: nx[((m|1<<(C-1)|1<<C)>>1,s)]+=c
            st=nx
    return st.get((0,k),0)
def tiles(r):
    R,C=r.choice([(7,8),(8,8),(7,10),(9,8),(6,11)]); k=r.choice([x for x in range(4,13) if (R*C-x)%3==0]); a=tiles_answer(R,C,k)
    return a,f'A floor has {R} rows and {C} columns of unit squares. It is covered exactly with two kinds of tiles: single squares, and L-shaped tiles that cover three of the four squares of a 2 by 2 block (in any of the four orientations). Tiles do not overlap. In how many ways can the floor be covered with exactly {k} single squares? Coverings that are rotations or reflections of each other are different.',\
      f'Một nền nhà gồm {R} hàng và {C} cột ô vuông đơn vị. Nền được lát kín bằng hai loại gạch: gạch đơn phủ một ô, và gạch hình chữ L phủ ba trong bốn ô của một khối 2 nhân 2 (theo bất kỳ hướng nào trong bốn hướng). Các viên gạch không chồng lên nhau. Có bao nhiêu cách lát nền dùng đúng {k} viên gạch đơn? Hai cách lát là ảnh quay hoặc ảnh đối xứng của nhau vẫn được tính là khác nhau.'

# ================================================================== agent: a list of requests under one policy
def keys(r,n,p='K'): return [f'{p}{j}' for j in r.sample(range(100,999),n)]
def codes(r,n): return [f'A{j}' for j in r.sample(range(10,99),n)]
def iso(d): return d.isoformat()
def workdays_after(d,n,hol):
    while n:
        d+=timedelta(1)
        n-=d.weekday()<5 and d not in hol
    return d
def claim(r):
    c,b,t,z1,z2,z3=keys(r,6); fare=r.randrange(400,3000,10); hrs=r.choice([1,2,3,4,5,6,7,8,9,10,11,14]); cause=r.choices(['technical','weather','strike'],[.5,.3,.2])[0]
    basic=r.random()<.5; red=r.choice([15,20,30]); cap=r.randrange(500,1800,50); meal=r.randrange(40,120,5); paid=r.choice([0,0,r.randrange(50,400,10),r.randrange(400,900,10)])
    p=sorted(r.sample([20,25,30,40,50,60,75],2))+[100]; hh=[2,5,9]
    Z={k:dict(type=r.choice(['meal','meal','hotel','taxi']),amount=r.randrange(25,420)) for k in (z1,z2,z3)}
    pc=0
    for h_,q in zip(hh,p):
        if hrs>=h_: pc=q
    base=Fraction(fare*pc,100)
    if cause=='weather': base/=2
    if cause=='strike': base=Fraction(0)
    if basic: base-=base*red/100
    ref=sum(min(z['amount'],meal) if z['type']=='meal' else z['amount'] if z['type']=='hotel' and hrs>=8 else 0 for z in Z.values())
    tot=min(base+ref,cap)-paid; v=tot.numerator//tot.denominator if isinstance(tot,Fraction) else tot
    goal=str(v) if v>0 else None
    rec={c:dict(booking=b,delay_hours=hrs,cause=cause,receipts=[z1,z2,z3]),b:dict(fare=fare,ticket='basic' if basic else 'flex',tariff=t,already_paid=paid),
         t:dict(bands=[dict(from_hours=h_,percent=q) for h_,q in zip(hh,p)],basic_reduction_percent=red,meal_limit=meal,cap=cap),**Z}
    en=f'''You calculate the compensation for claim {c} and write the amount. Start with record {c}. Policy:
1. The base is a percentage of the fare. Use the band with the highest from_hours that the delay reaches (a delay equal to from_hours counts). Below the first band the base is 0.
2. If the cause is weather, halve the base. If the cause is a strike, the base is 0.
3. For a basic ticket, reduce the base that results from rules 1 and 2 by basic_reduction_percent.
4. Receipts: each meal is refunded up to the meal limit. A hotel is refunded in full, but only if the delay is 8 hours or more. Taxis are never refunded.
5. Add the base and the refunded receipts. If this sum is above the cap, use the cap.
6. Subtract what was already paid. Round down to a whole number only now.
Write the amount as digits, for example {{"write":"310"}}. If the amount is 0 or less, skip.'''
    vi=f'''Bạn tính tiền bồi thường cho yêu cầu {c} và ghi số tiền. Bắt đầu từ hồ sơ {c}. Quy định:
1. Mức cơ bản là một tỉ lệ phần trăm của giá vé (fare). Dùng bậc (bands) có from_hours cao nhất mà thời gian trễ đạt tới (trễ đúng bằng from_hours cũng được tính). Nếu chưa đạt bậc đầu tiên thì mức cơ bản bằng 0.
2. Nếu nguyên nhân là thời tiết (weather), mức cơ bản giảm một nửa. Nếu nguyên nhân là đình công (strike), mức cơ bản bằng 0.
3. Với vé basic, giảm mức cơ bản có được sau quy định 1 và 2 theo tỉ lệ basic_reduction_percent.
4. Hóa đơn (receipts): mỗi hóa đơn ăn uống (meal) được hoàn tối đa bằng meal_limit. Hóa đơn khách sạn (hotel) được hoàn toàn bộ, nhưng chỉ khi trễ từ 8 giờ trở lên. Taxi không bao giờ được hoàn.
5. Cộng mức cơ bản với số tiền hóa đơn được hoàn. Nếu tổng này vượt mức trần (cap) thì lấy bằng mức trần.
6. Trừ số tiền đã trả trước (already_paid). Chỉ đến bước này mới làm tròn xuống số nguyên.
Ghi số tiền bằng chữ số, ví dụ {{"write":"310"}}. Nếu số tiền bằng 0 hoặc âm thì bỏ qua (SKIP).'''
    return dict(en=en,vi=vi,records=rec,required=list(rec),goal=goal)

def appeal(r):
    f,j,c,e=keys(r,4); cs=codes(r,4)
    served=date(2026,8,3)+timedelta(r.randint(0,50)); kind=r.choice(['civil','civil','labour']); post=r.random()<.5
    start=served+timedelta(3 if post else 0); lim=15 if kind=='civil' else 10
    hol=sorted({served+timedelta(r.randint(4,24)) for _ in range(3)}|{date(2026,9,2)})
    last=workdays_after(start,lim,set(hol))
    filed=last+timedelta(r.choice([-2,-1,0,0,1,1,2,3,5])); late=filed>last
    ext=dict(granted=r.random()<.8,signed_by_judge=r.random()<.75,until=iso(filed+timedelta(r.choice([-1,0,2,4])))) if r.random()<.7 else None
    b1=r.randrange(100,300,50); b2=b1+r.randrange(150,400,50); val=r.choice([b1,b1+1,b2,b2+1,r.randint(20,b1),r.randint(b1+1,b2),b2+90])
    okext=bool(ext and ext['granted'] and ext['signed_by_judge'] and filed<=date.fromisoformat(ext['until']))
    acc=(not late) or okext
    goal=None if not acc else cs[3] if kind=='labour' else cs[0] if val<=b1 else cs[1] if val<=b2 else cs[2]
    rec={f:dict(judgment=j,filed_on=iso(filed),value_million=val,extension=e if ext else None),
         j:dict(type=kind,served_on=iso(served),served_by='post' if post else 'hand',court=c),
         c:dict(holidays=[iso(x) for x in hol],chambers=[dict(up_to=b1,code=cs[0]),dict(up_to=b2,code=cs[1]),dict(up_to=None,code=cs[2])],labour_chamber=cs[3])}
    if ext: rec[e]=ext
    en=f'''You register appeal {f} with the right court chamber. Start with record {f}. Policy:
1. The time limit for an appeal is 15 working days in civil cases and 10 working days in labour cases.
2. Working days are Monday to Friday except the holidays listed in the court's record. 1 September 2026 is a Tuesday.
3. The judgment counts as received on the day it was served by hand. If it was served by post, it counts as received 3 calendar days after the served_on date.
4. Day 1 of the time limit is the first working day after the day of receipt. The appeal is in time if it was filed on or before the last day of the limit.
5. A late appeal is still accepted if an extension was granted and signed by a judge, and the appeal was filed on or before the extension's "until" date.
6. Accepted labour cases go to the labour chamber. Accepted civil cases go to the first chamber in the court's list whose up_to value is not below the value of the case. An up_to of null means no upper limit.
Write the code of the chamber. If the appeal is not accepted, skip. Read the extension record only if you need it.'''
    vi=f'''Bạn đăng ký đơn kháng cáo {f} vào đúng tòa chuyên trách. Bắt đầu từ hồ sơ {f}. Quy định:
1. Thời hạn kháng cáo là 15 ngày làm việc đối với vụ án dân sự (civil) và 10 ngày làm việc đối với vụ án lao động (labour).
2. Ngày làm việc là từ thứ Hai đến thứ Sáu, trừ các ngày nghỉ (holidays) ghi trong hồ sơ của tòa án. Ngày 1/9/2026 là thứ Ba.
3. Bản án giao trực tiếp (hand) được coi là nhận vào chính ngày giao. Nếu gửi qua bưu điện (post), bản án được coi là nhận sau ngày served_on 3 ngày theo lịch.
4. Ngày thứ 1 của thời hạn là ngày làm việc đầu tiên sau ngày nhận. Đơn đúng hạn nếu được nộp vào hoặc trước ngày cuối cùng của thời hạn.
5. Đơn nộp trễ vẫn được chấp nhận nếu việc gia hạn đã được chấp thuận (granted), có chữ ký thẩm phán (signed_by_judge), và đơn được nộp vào hoặc trước ngày "until" của gia hạn.
6. Vụ lao động được chấp nhận thì chuyển đến labour_chamber. Vụ dân sự được chấp nhận thì chuyển đến tòa đầu tiên trong danh sách chambers có giá trị up_to không thấp hơn giá trị vụ án. up_to là null nghĩa là không có giới hạn trên.
Ghi mã (code) của tòa chuyên trách. Nếu đơn không được chấp nhận thì bỏ qua (SKIP). Chỉ đọc hồ sơ gia hạn khi cần.'''
    return dict(en=en,vi=vi,records=rec,required=[f,j,c]+([e] if late and ext else []),goal=goal)

def release(r):
    q,p,f,x=keys(r,4); full,summ=codes(r,2); D=date(2026,10,5)+timedelta(r.randint(0,40)); h=r.sample(['H1','H2','H3'],2)
    role=r.choices(['clinician','insurer','lawyer'],[.5,.25,.25])[0]
    lic=D+timedelta(r.choice([-1,0,20,200,200,200])); purpose='treatment' if role=='clinician' and r.random()<.8 else 'claim' if role=='insurer' else 'court case' if role=='lawyer' else 'research'
    same=r.random()<.7; sens=r.random()<.5; hold=r.random()<.3
    cons=[]
    for _ in range(r.randint(1,3)):
        a=D-timedelta(r.randint(3,60)); b=r.choice([D-timedelta(1),D,D+timedelta(15),D+timedelta(40)])
        cons.append(dict(role=r.choices([role,'insurer','lawyer','clinician'],[.7,.1,.1,.1])[0],start=iso(min(a,b)),end=iso(b),level=r.choice(['full','summary'])))
    seen=set(); cons=[c for c in cons if not (c['start'] in seen or seen.add(c['start']))]
    order=dict(certified=r.random()<.8,issued=iso(D-timedelta(r.choice([2,12,30,30,31,45]))),level=r.choice(['full','summary'])) if r.random()<.5 else None
    good=bool(order and order['certified'] and 0<=(D-date.fromisoformat(order['issued'])).days<=30)
    def level():
        if lic<D: return None
        if good: lv=order['level']
        elif hold: return None
        else:
            act=[c for c in cons if c['role']==role and c['start']<=iso(D)<=c['end']]
            cv=max(act,key=lambda c:c['start'])['level'] if act else None
            lv=(cv or 'summary') if sens else 'full'
            if not (role=='clinician' and same and purpose=='treatment'): lv=cv
        return 'summary' if role=='insurer' and lv else lv
    lv=level(); goal={'full':full,'summary':summ,None:None}[lv]
    rec={q:dict(requester=p,file=f,purpose=purpose,date=iso(D),court_order=x if order else None),
         p:dict(role=role,hospital=h[0] if role=='clinician' else None,licence_until=iso(lic)),
         f:dict(hospital=h[0] if same else h[1],sensitive=sens,legal_hold=hold,consents=cons,codes=dict(full=full,summary=summ))}
    if order: rec[x]=order
    if role!='clinician': rec[p].pop('hospital')
    en=f'''You decide which version of a file may be released for request {q}. Start with record {q}. Policy, where "the date" is the date of the request:
1. The requester's licence must still be valid on the date (licence_until is the last valid day). Otherwise nothing is released.
2. A court order is valid if it is certified and was issued no more than 30 days before the date. A valid court order allows exactly the level it names. Rules 3 to 5 then do not apply.
3. A file under legal hold is not released without a valid court order.
4. A clinician who works at the hospital that holds the file, and asks for the purpose of treatment, gets the full version without consent. If the file is sensitive, this clinician gets the level of the consent that applies under rule 5, or the summary if no consent applies.
5. Anyone else gets the level named in a consent given for their role that covers the date (start and end included). If several such consents cover the date, the one that started last applies. Without one, nothing is released.
6. Insurers never get more than the summary, even with a court order.
Write the file's code for the allowed level. If nothing may be released, skip.'''
    vi=f'''Bạn quyết định phiên bản hồ sơ nào được cung cấp cho yêu cầu {q}. Bắt đầu từ hồ sơ {q}. Quy định, trong đó "ngày yêu cầu" là trường date của yêu cầu:
1. Giấy phép hành nghề của người yêu cầu phải còn hiệu lực vào ngày yêu cầu (licence_until là ngày cuối cùng còn hiệu lực). Nếu không, không cung cấp gì.
2. Lệnh của tòa án (court_order) hợp lệ nếu đã được chứng thực (certified) và ban hành không quá 30 ngày trước ngày yêu cầu. Lệnh hợp lệ cho phép đúng mức (level) ghi trong lệnh. Khi đó không áp dụng các quy định 3 đến 5.
3. Hồ sơ đang bị phong tỏa pháp lý (legal_hold) không được cung cấp nếu không có lệnh hợp lệ của tòa án.
4. Bác sĩ (clinician) làm việc tại chính bệnh viện đang giữ hồ sơ và yêu cầu với mục đích điều trị (treatment) được nhận bản đầy đủ (full) mà không cần sự đồng ý. Nếu hồ sơ thuộc loại nhạy cảm (sensitive), bác sĩ này được nhận theo mức của văn bản đồng ý áp dụng theo quy định 5, hoặc bản tóm tắt (summary) nếu không có văn bản nào áp dụng.
5. Những người khác được nhận theo mức ghi trong văn bản đồng ý (consents) dành cho vai trò (role) của họ và có hiệu lực vào ngày yêu cầu (tính cả ngày start và end). Nếu có nhiều văn bản như vậy, áp dụng văn bản bắt đầu muộn nhất. Nếu không có, không cung cấp gì.
6. Bên bảo hiểm (insurer) không bao giờ được nhận nhiều hơn bản tóm tắt, kể cả khi có lệnh của tòa án.
Ghi mã (codes) của hồ sơ ứng với mức được phép. Nếu không được cung cấp gì thì bỏ qua (SKIP).'''
    need=[q,p]+([] if lic<D else [f]+([x] if order else []))
    return dict(en=en,vi=vi,records=rec,required=need,goal=goal)

LIST=dict(claim=dict(en=('You calculate the compensation for {k} claims: {q}. Each claim has a record with that key. Treat every claim separately. Policy:','For each claim, record the amount as digits under the claim\'s key. If the amount is 0 or less, record NONE.'),
            vi=('Bạn tính tiền bồi thường cho {k} yêu cầu: {q}. Mỗi yêu cầu có một hồ sơ mang mã đó. Xử lý từng yêu cầu riêng biệt. Quy định:','Với mỗi yêu cầu, ghi số tiền bằng chữ số dưới mã của yêu cầu đó. Nếu số tiền bằng 0 hoặc âm thì ghi NONE.')),
 appeal=dict(en=('You register {k} appeals with the right court chambers: {q}. Each appeal has a record with that key. Treat every appeal separately. Policy:','For each appeal, record the code of the chamber under the appeal\'s key. If the appeal is not accepted, record NONE.'),
            vi=('Bạn đăng ký {k} đơn kháng cáo vào đúng tòa chuyên trách: {q}. Mỗi đơn có một hồ sơ mang mã đó. Xử lý từng đơn riêng biệt. Quy định:','Với mỗi đơn, ghi mã (code) của tòa chuyên trách dưới mã của đơn đó. Nếu đơn không được chấp nhận thì ghi NONE.')),
 release=dict(en=('You decide which version of a file may be released for {k} requests: {q}. Each request has a record with that key. Treat every request separately. Policy, where "the date" is the date of the request:','For each request, record the file\'s code for the allowed level under the request\'s key. If nothing may be released, record NONE.'),
            vi=('Bạn quyết định phiên bản hồ sơ nào được cung cấp cho {k} yêu cầu: {q}. Mỗi yêu cầu có một hồ sơ mang mã đó. Xử lý từng yêu cầu riêng biệt. Quy định, trong đó "ngày yêu cầu" là trường date của yêu cầu:','Với mỗi yêu cầu, ghi mã (codes) của hồ sơ ứng với mức được phép dưới mã của yêu cầu đó. Nếu không được cung cấp gì thì ghi NONE.')))

def queue(make,lang,r,k=3):
    """k separate requests with distinct record keys"""
    while True:
        E=[make(r) for _ in range(k)]; names=[x for e in E for x in e['records']]
        if len(set(names))==len(names) and len({e['goal'] for e in E})>1: break
    starts=[next(iter(e['records'])) for e in E]; items=[x for e in E for x in e['records'].items()]; r.shuffle(items); text={}
    for l in ('en','vi'):
        first,last=LIST[make.__name__][l]; text[l]='\n'.join([first.format(k=k,q=', '.join(starts)),*[x for x in E[0][l].split('\n') if re.match(r'\d+\. ',x)],last])
    return episode(lang,text['en'],text['vi'],dict(items),{s:e['goal'] or 'NONE' for s,e in zip(starts,E)},family=make.__name__)

def build(r):
    out=[]
    for lang in ('en','vi'):
        out+=[code_case(f,lang,r) for f in (pins,strip,limiter)]
        for f in (piles,cables,tiles): a,en,vi=f(r); out.append(mathcase(lang,en,vi,a,family=f.__name__))
        out+=[queue(f,lang,r) for f in (claim,appeal,release)]
    return sorted(out,key=lambda c:('code','math','agent').index(c['track']))

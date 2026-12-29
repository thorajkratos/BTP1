"""Reproducible synthetic verification, Python 3.10+.
Run: python3 validate_group_layered_buff.py
Requires layered_buff_lru.py in the same directory. No external libraries.
Independent calendar replay; brute-force group subsets; exhaustive small
nonpreemptive global-base-first scheduling (fixed EDF base and all base orders).
"""
import json
from fractions import Fraction as F
from math import log, isclose
from random import Random
from itertools import permutations, combinations, groupby
from statistics import mean
from layered_buff_lru import Batch, schedule, base_schedule, validate, make_example, group_candidate, moore_hodgson

def replay(data,b,p):
    """Independent rational-time clock & accounting check from raw inputs."""
    groups=data["groups"]; users=data["users"]
    gamma=F(str(data["gamma"])); t=F(0); h=F(0)
    cache={(g,k) for g,row in groups.items() for k in row.get("cached",[])}
    ready={key:F(0) for key in cache}; fetched=set()
    for g,k,start,end in p["bh"]:
        start,end=F(start,b.scale),F(end,b.scale)
        key=(g,k); size=F(str(groups[g]["sizes"][k]))
        assert key not in ready and start>=h and end-start==size/gamma
        ready[key]=end; fetched.add(key); h=end
    levels=[-1]*len(users); need=set(); stalls=F(0)
    for pos,(i,k,start,end) in enumerate(p["dl"]):
        start,end=F(start,b.scale),F(end,b.scale)
        g,c,d=users[i]; size=F(str(groups[g]["sizes"][k])); key=(g,k)
        assert start>=t and end-start==size/F(str(c))
        assert key in ready and ready[key]<=start
        assert k==levels[i]+1
        assert (pos<len(users)) == (k==0)
        if key not in cache: need.add(key)
        if k: assert end<=F(str(d))
        else: stalls+=max(F(0),end-F(str(d)))
        levels[i]=k; t=end
    assert min(levels)>=0 and levels==p["levels"] and need==fetched
    traffic=sum(F(str(groups[g]["sizes"][k])) for g,k in need)
    utility=sum(log(sum(F(str(x)) for x in groups[g]["sizes"][:levels[i]+1])/F(str(groups[g]["sizes"][0]))) for i,(g,_,_) in enumerate(users))
    score=utility-data.get("alpha",2.66)*float(stalls)-data.get("lambda_b",0.05)*float(traffic)
    assert isclose(score,p["score"],abs_tol=1e-9)
    assert isclose(float(traffic),p["traffic"],abs_tol=1e-9)
    assert isclose(float(stalls),p["stall"],abs_tol=1e-9)
    return score

def oracle(data,b,*,shortest_first=False,base_plan=None):
    """Exhaustive DFS in exact rational time, no greedy pruning."""
    bh,dl,H,T=base_plan if base_plan is not None else base_schedule(b,shortest_first=shortest_first)
    # All base downloads complete by T; exact fixed base cost.
    base_traffic=sum(F(str(data["groups"][g]["sizes"][k])) for g,k,_,_ in bh)
    stall=sum(max(F(0),F(end,b.scale)-F(str(data["users"][i][2]))) for i,_,_,end in dl)
    base=-data.get("alpha",2.66)*float(stall)-data.get("lambda_b",0.05)*float(base_traffic)
    gamma=F(str(data["gamma"])); price=data.get("lambda_b",0.05)
    s={g:[F(str(x)) for x in row["sizes"]] for g,row in data["groups"].items()}
    cache={(g,k) for g,row in data["groups"].items() for k in row.get("cached",[])}
    known=cache|{(g,k) for g,k,_,_ in bh}
    best=base; nodes=0
    def visit(levels,ready,h,t,score):
        nonlocal best,nodes
        nodes+=1
        best=max(best,score)
        for i,(g,c,d) in enumerate(data["users"]):
            k=levels[i]+1
            if k>=len(s[g]): continue
            key=(g,k); missing=key not in ready
            new_h=h+(s[g][k]/gamma if missing else 0)
            end=max(t,new_h)+s[g][k]/F(str(c))
            if end>F(str(d)): continue
            gain=log(sum(s[g][:k+1])/sum(s[g][:k]))-(price*float(s[g][k]) if missing else 0)
            nxt=list(levels); nxt[i]=k
            visit(nxt,ready|{key},new_h,end,score+gain)
    visit([0]*b.n,known,F(H,b.scale),F(T,b.scale),base)
    return base,best,nodes

def full_oracle(data,b):
    # Within the global base-first, non-preemptive policy, any fixed pair
    # of base orders is dominated by earliest starts on each link.
    # The enhancement DFS covers all later Wi-Fi orders, and backhaul
    # first-use order is sufficient for any fixed such order.
    best=float("-inf"); nodes=0; plans=0
    missing=[g for g in b.members if (g,0) in b.h]
    for origin_order in permutations(missing):
        H=0; bh=[]; release={g:0 for g in b.members}
        for g in origin_order:
            end=H+b.h[g,0]
            bh.append((g,0,H,end)); H=end; release[g]=end
        for wifi_order in permutations(b.users):
            T=0; dl=[]
            for i in wifi_order:
                start=max(T,release[b.group[i]])
                T=start+b.p[i][0]; dl.append((i,0,start,T))
            _,value,count=oracle(data,b,base_plan=(bh,dl,H,T))
            best=max(best,value); nodes+=count; plans+=1
    return best,nodes,plans

def case(s,cached,users,gamma=10,price=.05):
    return dict(groups={"A":{"sizes":s,"cached":cached}},users=[["A",c,d] for c,d in users],gamma=gamma,lambda_b=price)


def brute_subset(b,eligible,k,start):
    """Independent brute-force enumeration of subsets; EDD tests feasibility."""
    best=0
    for r in range(1,len(eligible)+1):
        for subset in combinations(eligible,r):
            t=start
            for i in sorted(subset,key=lambda i:(b.B[i],i)):
                t+=b.p[i][k]
                if t>b.B[i]:
                    break
            else:
                best=max(best,r)
    return best

def audit_greedy(b,plan):
    """Verify each committed group is locally maximal and globally best of
    the currently remaining bundles, using brute-force user subsets.
    Also verify no profitable feasible group remains at each layer's end.
    """
    bh,dl,H,T=base_schedule(b)
    levels=[0]*b.n
    chosen=list(plan["dl"][b.n:])
    for k in range(1,max(map(len,b.sizes.values()))):
        pending={g:[i for i in ii if levels[i]==k-1] for g,ii in b.members.items()
                 if k<len(b.sizes[g])}
        pending={g:ii for g,ii in pending.items() if ii}
        def gains():
            result={}
            for g,ii in pending.items():
                start=max(T,H+b.h.get((g,k),0))
                n=brute_subset(b,ii,k,start)
                delta=float(b.sizes[g][k]) if (g,k) in b.h else 0.0
                value=n*(b.utility[g][k]-b.utility[g][k-1])-b.price*delta if n else 0.0
                result[g]=(n,value)
            return result
        entries=[x for x in chosen if x[1]==k]
        for g,bundle_iter in groupby(entries,key=lambda x:b.group[x[0]]):
            bundle=list(bundle_iter)
            expected=gains()
            n,value=expected[g]
            assert n==len(bundle) and value>0
            assert isclose(value,max(v for _,v in expected.values()),abs_tol=1e-10)
            H+=b.h.get((g,k),0)
            T=max(T,H)
            for i,_,start,end in bundle:
                assert i in pending[g] and start==T
                T=end; levels[i]=k
            del pending[g]
        assert all(value<=1e-10 for _,value in gains().values())
    assert levels==plan["levels"]

def local_tests():
    rng=Random(2271)
    checked=0
    for _ in range(1000):
        n=rng.randint(1,9)
        x=case([1,1],[0,1],[(rng.randint(1,20),rng.randint(0,50)/10) for j in range(n)])
        b=Batch(x)
        start=rng.randrange(0,3*b.scale+1)
        elig=list(b.users)
        actual=moore_hodgson(b,elig,1,start)
        expected=brute_subset(b,elig,1,start)
        assert len(actual)==expected
        t=start
        for i in actual:
            t+=b.p[i][1]
            assert t<=b.B[i]
        checked+=1
    return checked

def targeted():
    examples={
      "all_cached":case([1,1,1],[0,1,2],[(10,3),(10,3)]),
      "all_uncached":case([1,1,1],[],[(10,3),(5,3)]),
      "tight_deadline":case([1,1],[0,1],[(10,.1)]),
      "unavoidable_stall":case([2,1],[],[(2,0),(2,.1)],1),
      "exact_deadline":case([1,1],[0,1],[(10,.2)]),
      "shared_bundle":case([1,1],[0],[(10,4),(10,4),(10,4)],price=.9),
      "unprofitable_bundle":case([1,1],[0],[(10,4)],price=1),
      "dependency":case([2,3,1],[0,2],[(2,1)]),
      "no_enhancement":case([2],[],[(8,2)]),
      "cross_group_contention":{"gamma":10,"lambda_b":.05,"groups":{"A":{"sizes":[1,2],"cached":[0]},"B":{"sizes":[1,2],"cached":[0]}},"users":[["A",5,1],["B",5,1]]},
      "global_counterexample":{"gamma":10,"lambda_b":0,"groups":{"A":{"sizes":[1,2],"cached":[0,1]},"B":{"sizes":[1,1],"cached":[0,1]},"C":{"sizes":[1,1],"cached":[0,1]}},"users":[["A",1,5],["B",1,5],["C",1,5]]},
      "mixed_layer_counts":{"gamma":7.5,"groups":{"A":{"sizes":[1.2,2.3,1],"cached":[2]},"B":{"sizes":[1],"cached":[0]}},"users":[["A",4.3,5],["B",6.2,3],["A",11.2,6]]}
    }
    result={}
    for name,x in examples.items():
        b=Batch(x); p=schedule(b); validate(b,p); replay(x,b,p); audit_greedy(b,p)
        base,best,nodes=oracle(x,b)
        assert base<=p["score"]+1e-8<=best+2e-8
        result[name]=dict(levels=p["levels"],traffic=p["traffic"],stall=p["stall"],score=p["score"],exact=best)
    assert result["all_cached"]["traffic"]==0
    assert result["all_uncached"]["traffic"]==3 and result["all_uncached"]["levels"]==[2,2]
    assert result["exact_deadline"]["levels"]==[1]
    assert result["tight_deadline"]["levels"]==[0]
    assert result["unavoidable_stall"]["stall"]>0
    assert result["shared_bundle"]["levels"]==[1,1,1] and result["shared_bundle"]["traffic"]==1
    assert result["unprofitable_bundle"]["levels"]==[0] and result["unprofitable_bundle"]["traffic"]==0
    assert result["dependency"]["levels"]==[0]
    assert result["cross_group_contention"]["levels"].count(1)==1
    assert result["global_counterexample"]["score"]<result["global_counterexample"]["exact"]-1e-8
    return result

def generate(rng,nmax,gmax,lmax):
    n=rng.randint(1,nmax); g=rng.randint(1,min(gmax,n))
    groups={str(k):dict(sizes=[rng.randint(1,6) for _ in range(rng.randint(1,lmax+1))]) for k in range(g)}
    for row in groups.values(): row["cached"]=[k for k in range(len(row["sizes"])) if rng.random()<.5]
    return dict(groups=groups,users=[[str(rng.randrange(g)),rng.randint(2,30),rng.randint(0,100)/10] for _ in range(n)],gamma=rng.randint(1,25),lambda_b=rng.choice([0,.05,.2,.5,1]))

def feasibility_tests():
    rng=Random(8891)
    for _ in range(1000):
        x=generate(rng,40,12,5)
        b=Batch(x); p=schedule(b)
        validate(b,p); replay(x,b,p)
    return 1000

def exact_tests():
    rng=Random(291226); rec=[]
    for _ in range(300):
        x=generate(rng,4,3,2)
        b=Batch(x); p=schedule(b)
        validate(b,p); replay(x,b,p); audit_greedy(b,p)
        base,best,nodes=oracle(x,b)
        assert base<=p["score"]+1e-8 and p["score"]<=best+1e-8
        rec.append((base,best,p["score"],nodes))
    active=[r for r in rec if r[1]-r[0]>1e-8]
    return dict(cases=len(rec),exact_matches=sum(isclose(r[1],r[2],abs_tol=1e-8) for r in rec),
      oracle_nodes=sum(r[3] for r in rec),positive_opportunity_cases=len(active),
      mean_gain_fraction=mean((r[2]-r[0])/(r[1]-r[0]) for r in active),
      max_gap=max(r[1]-r[2] for r in rec),mean_gap=mean(r[1]-r[2] for r in rec),
      greedy_rule_audit_passed=len(rec))

def full_tests():
    rng=Random(77109); rows=[]
    for _ in range(80):
        x=generate(rng,3,3,2)
        b=Batch(x); p=schedule(b)
        validate(b,p); replay(x,b,p)
        best,nodes,plans=full_oracle(x,b)
        assert p["score"]<=best+1e-8
        rows.append((best,p["score"],nodes,plans))
    return dict(cases=len(rows),exact_matches=sum(isclose(r[0],r[1],abs_tol=1e-8) for r in rows),
       oracle_nodes=sum(r[2] for r in rows),base_order_pairs=sum(r[3] for r in rows),
       mean_gap=mean(r[0]-r[1] for r in rows),max_gap=max(r[0]-r[1] for r in rows))

if __name__=="__main__":
    result=dict(local_mh_cases=local_tests(),targeted=targeted(),random_feasibility_cases=feasibility_tests(),
                fixed_edf_exact=exact_tests(),all_base_orders_exact=full_tests())
    print(json.dumps(result,indent=2))

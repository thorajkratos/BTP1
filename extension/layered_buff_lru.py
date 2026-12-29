"""Group-Based Layered BUFF with a persistent, byte-budgeted layer LRU cache.
Python 3.10+, standard library only.
Within each batch: fixed cache snapshot, two independent serial links, constant goodputs.
Across batches: capacity-limited LRU; temporary serving queue separate.
EDF base order (all base downloads first, all base deliveries first).
Enhancements are planned layer by layer, with one contiguous bundle per group.
A candidate bundle maximizes its immediate group gain, not global gain.
Run: python3 layered_buff_lru.py --capacity 5 --batches 3
     python3 layered_buff_lru.py --self-test
Scheduler time: O((N + L G N) log(N+1)) arithmetic operations, expected hash lookup,
where G counts active groups. Scheduler space O(N(L+1)) including calendars.
Cache management adds O(1) expected time per touch, insertion, or eviction,
plus per-batch catalogue and cache-state preparation.
Exact rational-time integer ticks have additional bit costs.
References: EdgeDASH Algorithm 2; Moore (1968); Cheriyan et al. (2021)
Sec. 2, Theorem 2; Michel et al. (2009), Eq. 1.
"""
import argparse
import json
from collections import defaultdict, OrderedDict
from fractions import Fraction
from heapq import heappop, heappush
from itertools import accumulate
from math import isclose, isfinite, lcm, log
from random import Random


def number(x):
    return Fraction(str(x))


class Batch:
    """Scale rational service times to integer ticks for exact deadline checks."""
    def __init__(self, data):
        self.rolling = bool(data.get("rolling", False))
        self.gamma = number(data["gamma"])
        self.alpha = float(data.get("alpha", 2.66))
        self.price = float(data.get("lambda_b", 0.05))
        if self.gamma <= 0 or any(x < 0 or not isfinite(x)
                                  for x in (self.alpha, self.price)):
            raise ValueError("Invalid capacity or penalty")
        if not data["users"]:
            raise ValueError("Need at least one viewer")
        self.group, c, buffers = zip(*data["users"])
        self.n = len(c)
        self.users = range(self.n)
        c = tuple(map(number, c))
        buffers = tuple(map(number, buffers))
        if min(c) <= 0 or min(buffers) < 0:
            raise ValueError("Invalid goodput or buffer")
        self.members = defaultdict(list)
        for i, g in enumerate(self.group):
            self.members[g].append(i)
        self.sizes, self.hits, self.utility = {}, {}, {}
        for g in self.members:
            row = data["groups"][g]
            s = self.sizes[g] = tuple(map(number, row["sizes"]))
            hits = self.hits[g] = set(row.get("cached", []))
            if not s or min(s) <= 0 or not hits <= set(range(len(s))):
                raise ValueError("Invalid object sizes or cache indices")
            quality = tuple(map(number,row.get("bitrates",tuple(accumulate(s)))))
            if len(quality)!=len(s) or min(quality)<=0:
                raise ValueError("Invalid quality metadata")
            self.utility[g] = tuple(log(x/quality[0]) for x in quality)
        fetch = {(g,k): s/self.gamma for g, ss in self.sizes.items()
                 for k,s in enumerate(ss) if k not in self.hits[g]}
        wifi = [tuple(s/c[i] for s in self.sizes[g]) for i,g in enumerate(self.group)]
        h0, t0 = map(number, data.get("offsets", (0,0)))
        releases = {obj: number(t) for obj,t in data.get("releases", {}).items()}
        times = list(buffers) + list(fetch.values()) + [x for row in wifi for x in row] + [h0,t0] + list(releases.values())
        self.scale = lcm(*(x.denominator for x in times))
        self.H0, self.T0 = int(h0*self.scale),int(t0*self.scale)
        self.releases = {obj:int(t*self.scale) for obj,t in releases.items()}
        self.B = tuple(int(x*self.scale) for x in buffers)
        self.h = {obj: int(x*self.scale) for obj,x in fetch.items()}
        self.p = [tuple(int(x*self.scale) for x in row) for row in wifi]


def base_schedule(b, *, shortest_first=False):
    """Fetch missing bases by group EDF; send ready bases by EDF or shortest service."""
    bh, dl, releases, ready = [], [], [], []
    H, T = b.H0, b.T0
    groups = sorted(b.members, key=lambda g: min(b.B[i] for i in b.members[g]))
    for g in groups:
        release = b.releases.get((g,0),0)
        if (g,0) in b.h:
            release = H + b.h[g,0]
            bh.append((g,0,H,release))
            H = release
        for i in b.members[g]:
            releases.append((release,i))
    releases.sort()
    j = 0
    while j < b.n or ready:
        if not ready:
            T = max(T, releases[j][0])
        while j < b.n and releases[j][0] <= T:
            i = releases[j][1]
            key = (b.p[i][0], b.B[i], i) if shortest_first else (b.B[i], i, i)
            heappush(ready,key)
            j += 1
        _, _, i = heappop(ready)
        dl.append((i,0,T,T+b.p[i][0]))
        T += b.p[i][0]
    return bh, dl, H, T


def moore_hodgson(b, eligible, k, start):
    """Maximum-cardinality on-time subset for a common start time.
    Return the selected users in earliest-deadline order.
    """
    order = sorted(eligible, key=lambda i: (b.B[i], i))
    heap = []
    total = 0
    for i in order:
        duration = b.p[i][k]
        total += duration
        heappush(heap, (-duration, i))
        if start + total > b.B[i]:
            neg, _ = heappop(heap)
            total += neg
    chosen = {i for _, i in heap}
    return [i for i in order if i in chosen]


def group_candidate(b, g, k, eligible, H, T):
    """Evaluate one group at current shared calendar ends; no commitments."""
    new_h = H + b.h.get((g,k),0)
    start = max(T, new_h if (g,k) in b.h or not b.rolling else b.releases.get((g,k),0))
    users = moore_hodgson(b, eligible, k, start)
    if not users:
        return None
    traffic = float(b.sizes[g][k]) if (g,k) in b.h else 0.0
    gain = len(users)*(b.utility[g][k]-b.utility[g][k-1])-b.price*traffic
    end = start + sum(b.p[i][k] for i in users)
    return dict(group=g, users=users, H=new_h, start=start, T=end, gain=gain)


def schedule(b):
    """Global greedy across group bundles, recomputing after every selection."""
    bh, dl, H, T = base_schedule(b)
    base = [end for _,_,_,end in sorted(dl)]
    # The sorted base entries have one entry per viewer, in viewer-ID order.
    levels = [0]*b.n
    for k in range(1,max(map(len,b.sizes.values()))):
        pending = {g:[i for i in members if levels[i]==k-1]
                   for g,members in b.members.items() if k<len(b.sizes[g])}
        pending = {g:ii for g,ii in pending.items() if ii}
        while pending:
            best = None
            discard = []
            for g, eligible in pending.items():
                c = group_candidate(b,g,k,eligible,H,T)
                # Future starts can only be later. A group not profitable now
                # cannot become profitable during this layer pass.
                if c is None or c["gain"] <= 0:
                    discard.append(g)
                elif best is None or c["gain"] > best["gain"]:
                    best = c
            for g in discard:
                del pending[g]
            if best is None:
                break
            g = best["group"]
            if (g,k) in b.h:
                bh.append((g,k,H,best["H"]))
            H = best["H"]
            T = best["start"]
            for i in best["users"]:
                end = T+b.p[i][k]
                dl.append((i,k,T,end))
                T=end
                levels[i]=k
            assert T==best["T"]
            # This is a maximum-cardinality subset; any extra recipient
            # appended later would contradict that maximality.
            del pending[g]
    stall = sum(max(0,base[i]-b.B[i]) for i in b.users)/b.scale
    traffic = float(sum(b.sizes[g][k] for g,k,_,_ in bh))
    value = sum(b.utility[g][levels[i]] for i,g in enumerate(b.group))
    return dict(bh=bh,dl=dl,levels=levels,stall=stall,traffic=traffic,
                score=value-b.alpha*stall-b.price*traffic)


def validate(b, plan):
    """Check both calendars independently. The checks do not optimize the plan."""
    def check(condition, message):
        if not condition:
            raise ValueError(message)

    ready = {}
    last = b.H0
    for g,k,start,end in plan["bh"]:
        obj = g,k
        check(obj in b.h and obj not in ready, "Redundant fetch")
        check(start >= last and end-start == b.h[obj], "Backhaul overlap or duration")
        ready[obj] = end
        last = end
    level = [-1]*b.n
    need = set()
    last, stall = b.T0, 0
    for pos,(i,k,start,end) in enumerate(plan["dl"]):
        g = b.group[i]
        check(start >= last and end-start == b.p[i][k], "Wi-Fi overlap or duration")
        check(k == level[i]+1, "Invalid dependency")
        check((pos < b.n) == (k == 0), "Base priority")
        if k in b.hits[g]:
            check(b.releases.get((g,k),0) <= start, "In-flight layer not ready")
        else:
            need.add((g,k))
            check((g,k) in ready and ready[g,k] <= start, "Layer not ready")
        if k:
            check(end <= b.B[i], "Late upgrade")
        else:
            stall += max(0,end-b.B[i])
        last, level[i] = end,k
    check(level == plan["levels"] and min(level) >= 0, "Missing base or level mismatch")
    check(need == set(ready), "Unneeded traffic")
    traffic = float(sum(b.sizes[g][k] for g,k in need))
    check(isclose(traffic,plan["traffic"]), "Traffic mismatch")
    check(isclose(stall/b.scale,plan["stall"]), "Stall mismatch")
    q = sum(b.utility[g][level[i]]
            for i,g in enumerate(b.group))
    check(isclose(q-b.alpha*stall/b.scale-b.price*traffic,plan["score"],
                  abs_tol=1e-9), "Score mismatch")


def make_example(groups, users_per_group=2):
    """Repeat five profiles if needed, assigning a unique key to each segment."""
    if groups < 1 or users_per_group < 1:
        raise ValueError("Use positive group and user counts")
    # sizes, cached indices, (C1,B1), (C2,B2)
    profiles = [
        ([2,1,2], [1],   (12,1.7), (10,3.0)),
        ([3,1,3], [0],   (8,2.8),  (16,3.5)),
        ([2,2,3], [],    (10,2.5), (12,2.3)),
        ([1,2,2], [0,2], (12,2.0), (10,2.1)),
        ([2,2,4], [0,1], (16,2.4), (20,3.4)),
    ]
    names = [chr(65+j) if j < 26 else f"G{j+1}" for j in range(groups)]
    objects = {}
    users = []
    for j, name in enumerate(names):
        sizes, cached, _, _ = profiles[j % len(profiles)]
        objects[name] = dict(sizes=list(sizes), cached=list(cached))
    for viewer in range(users_per_group):
        for j, name in enumerate(names):
            c, buffer = profiles[j % len(profiles)][2 + viewer%2]
            users.append([name, c, buffer])
    return dict(groups=objects, users=users, gamma=20, alpha=2.66, lambda_b=0.05)


# Cache policy: EdgeDASH, Section IV, p. 1735; Section VIII-A, p. 1741.
# Admit all cacheable downloaded objects; LRU eviction.
# Adaptation: an object is one (video segment ID, layer index).
# A separate temporary serving queue holds data needed by the active batch;
# its bytes are not charged to persistent cache capacity.

class LayerLRU:
    """Variable-size LRU, capacity and sizes in Mbit (exact fractions)."""
    def __init__(self, capacity):
        self.capacity = number(capacity)
        if self.capacity < 0:
            raise ValueError("Cache capacity cannot be negative")
        self.items = OrderedDict()  # oldest to newest
        self.used = Fraction(0)

    def touch(self, key):
        if key not in self.items:
            return False
        self.items.move_to_end(key)
        return True

    def admit(self, key, size):
        size = number(size)
        if size <= 0:
            raise ValueError("Object size must be positive")
        if key in self.items:
            if self.items[key] != size:
                raise ValueError("Object identity reused with a different size")
            self.touch(key)
            return []
        if size > self.capacity:
            return []  # too large to cache; still served from temporary queue
        evicted = []
        while self.used + size > self.capacity:
            old, old_size = self.items.popitem(last=False)
            self.used -= old_size
            evicted.append(old)
        self.items[key] = size
        self.used += size
        return evicted

    def verify(self):
        assert self.used == sum(self.items.values())
        assert 0 <= self.used <= self.capacity


class CachedScheduler:
    """Persistent LRU across completed, nonoverlapping request batches."""
    def __init__(self, capacity):
        self.cache = LayerLRU(capacity)
        self.catalog = {}

    def run_batch(self, data):
        groups = {}
        for g, row in data["groups"].items():
            sizes = tuple(number(x) for x in row["sizes"])
            if g in self.catalog and self.catalog[g] != sizes:
                raise ValueError("Use a new segment ID when content sizes change")
            self.catalog[g] = sizes
            groups[g] = dict(sizes=sizes, cached=[
                k for k in range(len(sizes)) if (g,k) in self.cache.items])
        # Ignore manually specified cache flags: the persistent cache is authoritative.
        b = Batch({**data, "groups": groups})
        plan = schedule(b)
        validate(b, plan)
        # Freeze the cache snapshot for this batch. All selected cached objects
        # are read into the temporary serving queue at batch start, in first-use
        # order. Repeated recipients share that staged object.
        hit_objects = set()
        hit_deliveries = 0
        for i,k,_,_ in plan["dl"]:
            g = b.group[i]
            key = (g,k)
            if k in b.hits[g]:
                hit_deliveries += 1
                if key not in hit_objects:
                    assert self.cache.touch(key)
                    hit_objects.add(key)
        # Every completed origin download is staged for all selected recipients
        # and admitted to the persistent cache in fetch completion order.
        evicted = []
        for g,k,_,_ in plan["bh"]:
            evicted.extend(self.cache.admit((g,k), b.sizes[g][k]))
            self.cache.verify()
        self.cache.verify()
        return {**plan, "cached_deliveries": hit_deliveries,
                "distinct_cache_hits": len(hit_objects),
                "distinct_origin_fetches": len(plan["bh"]),
                "evicted": evicted, "cache_used": float(self.cache.used),
                "cache_capacity": float(self.cache.capacity),
                "cache_order": list(self.cache.items)}


def run_self_tests():
    cache = LayerLRU(5)
    cache.admit(("A",0),2)
    cache.admit(("B",0),2)
    cache.touch(("A",0))
    assert cache.admit(("C",0),3) == [("B",0)]
    assert list(cache.items) == [("A",0),("C",0)]
    assert cache.admit(("D",0),6) == []
    assert list(cache.items) == [("A",0),("C",0)]
    assert cache.admit(("E",0),5) == [("A",0),("C",0)]
    cache.verify()
    def batch(g, sizes=(2,1), n=2):
        return {"groups":{g:{"sizes":sizes}},
                "users":[[g,10,10] for _ in range(n)],
                "gamma":20,"lambda_b":0.05}
    sim = CachedScheduler(3)
    p = sim.run_batch(batch("A"))
    assert p["levels"] == [1,1] and p["traffic"] == 3
    assert p["distinct_origin_fetches"] == 2
    p = sim.run_batch(batch("A"))
    assert p["traffic"] == 0 and p["cached_deliveries"] == 4
    p = sim.run_batch(batch("B"))
    assert p["traffic"] == 3 and set(p["evicted"]) == {("A",0),("A",1)}
    p = sim.run_batch(batch("A"))
    assert p["traffic"] == 3
    p = CachedScheduler(0).run_batch(batch("A"))
    assert p["traffic"] == 3 and p["cache_used"] == 0
    p = CachedScheduler(1).run_batch(batch("A",(5,),2))
    assert p["levels"] == [0,0] and p["traffic"] == 5 and p["cache_used"] == 0
    # Random batches and cache budgets: independent capacity and accounting checks.
    rng = Random(1987)
    for capacity in [0,1,3,5,10,30]:
        sim = CachedScheduler(capacity)
        groups = {str(i):{"sizes":[rng.randint(1,5) for _ in range(3)]}
                  for i in range(5)}
        for _ in range(100):
            data = {"groups":groups, "gamma":rng.randint(1,20),
                    "users":[[str(rng.randrange(5)), rng.randint(1,20),
                              rng.randint(0,10)] for _ in range(rng.randint(1,8))]}
            snapshot = set(sim.cache.items)
            p = sim.run_batch(data)
            assert all((g,k) not in snapshot for g,k,_,_ in p["bh"])
            assert p["traffic"] == sum(groups[g]["sizes"][k] for g,k,_,_ in p["bh"])
            assert p["cache_used"] <= capacity
            sim.cache.verify()
    print("Targeted LRU, repeated hits, oversized objects and 600 random batches passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Layered BUFF with persistent LRU")
    cli.add_argument("--capacity", default="5", help="persistent cache capacity (Mbit)")
    cli.add_argument("--batches", type=int, default=3)
    cli.add_argument("--input", help="JSON array of batches; segment IDs persist across batches")
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    if args.self_test:
        run_self_tests()
    else:
        if args.batches < 1:
            cli.error("--batches must be positive")
        sim = CachedScheduler(args.capacity)
        if args.input:
            with open(args.input, encoding="utf8") as f:
                inputs = json.load(f)
            if not isinstance(inputs, list):
                cli.error("input must contain an array of batch objects")
        else:
            # Illustrative repeated requests for two segment IDs (not a network trace).
            inputs = [{"groups":{g:{"sizes":[2,1,2]}},
                       "users":[[g,10,10],[g,12,10]],
                       "gamma":20,"lambda_b":0.05}
                      for g in ("A","A","B","A")[:args.batches]]
            if args.batches > 4:
                inputs = [inputs[i % 4] for i in range(args.batches)]
        for t, data in enumerate(inputs,1):
            p = sim.run_batch(data)
            print(f"Batch {t}: levels={p['levels']}, "
                  f"backhaul={p['traffic']:g} Mbit, "
                  f"cache={p['cache_used']:g}/{p['cache_capacity']:g} Mbit, "
                  f"evictions={p['evicted']}, cache LRU->MRU={p['cache_order']}")

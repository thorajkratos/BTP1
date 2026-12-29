"""Experimental rolling append-only shared calendars; no overlap or duplicate origin requests."""
from collections import deque
from extension.layered_buff_lru import Batch,schedule,validate
from .layered import LayeredEdgeDASHAP

class RollingAP(LayeredEdgeDASHAP):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.events=deque()
        self.bh_end=self.dl_end=0.0
        self.inflight={}
        self.base_pending=set()

    def _start_batch(self,now):
        # Don't reserve more than one not-yet-received base per client.
        requests,remaining,seen=[],deque(),set(self.base_pending)
        for req in self.queue:
            if req.client_id in seen: remaining.append(req)
            else:
                requests.append(req);seen.add(req.client_id)
        if not requests:return
        self.queue=remaining
        groups,releases={},{}
        for req in requests:
            g=req.content_key
            if g in groups:continue
            v=self.catalog.get_video(req.video_id)
            s=[v.actual_size_bits(req.chunk_id,k) for k in range(v.num_qualities)]
            sizes=[s[0]]+[b-a for a,b in zip(s,s[1:])]
            cached=[]
            for k in range(len(sizes)):
                key=(*g,k)
                if self.cache.contains(key):cached.append(k)
                elif key in self.inflight:
                    cached.append(k);releases[g,k]=max(0,self.inflight[key]-now)
            groups[g]=dict(sizes=[s/1e6 for s in sizes],cached=cached,bitrates=[v.bitrate_bps(k) for k in range(v.num_qualities)])
        b=Batch(dict(rolling=True,gamma=self.config.backhaul_capacity_mbps,groups=groups,
            users=[(r.content_key,self.clients[r.client_id].capacity_bps*self.config.max_dl_airtime/1e6,
                     self.clients[r.client_id].buffer_s) for r in requests],
            alpha=self.config.layered_alpha,lambda_b=self.config.layered_lambda_b,
            offsets=(max(0,self.bh_end-now),max(0,self.dl_end-now)), releases=releases))
        plan=schedule(b);validate(b,plan)
        self.batches+=1
        scale=b.scale
        events=list(self.events)
        for g,k,s,e in plan['bh']:
            t0,t1=now+s/scale,now+e/scale
            self.bh.append((t0,t1));self.bh_end=t1
            key=(*g,k)
            assert key not in self.inflight
            self.inflight[key]=t1
            events.append((t1,0,key,float(b.sizes[g][k])*1e6))
        for i,k,s,e in plan['dl']:
            req=requests[i];g=req.content_key;key=(*g,k)
            hit=k in b.hits[g] and (g,k) not in releases
            if hit:self.cache.touch(key)
            if k==0:self.base_pending.add(req.client_id)
            self.dl_end=now+e/scale
            events.append((self.dl_end,1,req,k,plan['levels'][i],float(b.sizes[g][k])*1e6,hit))
        self.events=deque(sorted(events,key=lambda x:(x[0],x[1])))

    def step_rai(self,t_start,t_end):
        now=t_start
        # Admit at RAI boundary when either calendar becomes available,
        # or at the next event if it becomes available within this RAI.
        while now<t_end:
            if min(self.bh_end,self.dl_end)<=now+1e-12:
                self._start_batch(now)
            stop=min(t_end,self.events[0][0]) if self.events else t_end
            for start,end in self.bh:
                overlap=max(0,min(end,stop)-max(start,now))
                self.total_backhaul_bits_downloaded+=overlap*self.config.backhaul_capacity_bps()
            self.bh=[(s,e) for s,e in self.bh if e>stop]
            while self.events and self.events[0][0]<=stop:
                t,kind,*payload=self.events.popleft()
                if kind==0:
                    self.inflight.pop(payload[0]);self.cache.put(*payload)
                else:
                    req,k,level,bits,hit=payload
                    self.clients[req.client_id].on_layer_received(req,k,level,bits,hit,t)
                    if k==0:self.base_pending.remove(req.client_id)
            for client in self.clients.values():client.advance_playout_to(stop)
            now=stop

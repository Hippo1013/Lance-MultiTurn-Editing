"""Engineering-only GPU-resident checks and complete per-position statistics.

All comparisons still execute at their original positions. Only CPU observation
is deferred. No generated evidence may be published until flush() succeeds.
"""
from collections import Counter
import time
import torch

class DeferredChecks:
    def __init__(self):self.reset()
    def reset(self):
        self.flags=[];self.labels=[];self.pending=[];self.summary=None;self.constants={}
    def cached(self,key,factory):
        if key not in self.constants:self.constants[key]=factory()
        return self.constants[key]
    def add(self,value,label):
        self.flags.append(value.all().detach());self.labels.append(label)
    def equal(self,a,b,label='exact_identity'):
        if a.shape!=b.shape:raise ValueError(f'{label}: shape mismatch')
        self.add(torch.eq(a,b),label)
        # The eventual CPU branch is checked before any successful receipt.
        return True
    def stats(self,observers,step,layer,pads,stats,delta):
        self.pending.append((observers,step,layer,pads,stats.detach(),delta.detach()))
    def flush(self):
        tick=time.perf_counter()
        flags=torch.stack(self.flags).cpu().tolist() if self.flags else []
        bad=[self.labels[i] for i,x in enumerate(flags) if not x]
        if bad:raise ValueError('Deferred GPU checks failed: '+str(bad[:20]))
        if self.pending:
            stats=torch.stack([x[4] for x in self.pending]).cpu().tolist()
            deltas=torch.stack([x[5] for x in self.pending]).cpu().tolist()
            for (observers,step,layer,pads,_,_),ss,ds in zip(self.pending,stats,deltas,strict=True):
                for b,obs in enumerate(observers):
                    obs.rows.append(dict(step=step,layer=layer,heads=list(range(1,17)),stats=ss[b],
                        output_delta_max=ds[b],physical_key_padding=pads[b]))
        self.summary=dict(status='passed',checks=len(flags),counts=dict(Counter(self.labels)),
            selected_positions=len(self.pending),bulk_readbacks=3,seconds=time.perf_counter()-tick)
        self.flags.clear();self.pending.clear()
        return self.summary

CHECKS=DeferredChecks()

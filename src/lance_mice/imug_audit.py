"""Variable-bucket real Q/K, mask and request-isolation checks; no attention export."""
from __future__ import annotations
import torch
from .cache_semantics import CacheIdentityAudit

class ImugAudit(CacheIdentityAudit):
    def __init__(self, bagel):
        self.batch_n = 0; self.step = 0; self.shapes = []
        super().__init__(bagel, all_layers=True)
        for idx,module in self.layers:
            self.handles.append(module.attn_noncausal_local.register_forward_hook(self._probe(idx),with_kwargs=True))

    def reset(self):
        super().reset(); self.pending=[]; self.labels=[]; self.shapes=[]; self.step=0

    def _equal(self,a,b,kind,idx):
        if a.shape != b.shape: raise ValueError(f'{kind} shape mismatch at {idx}')
        self.check((a == b).all(), f'{kind}:layer{idx}')

    def check(self, value, label):
        self.pending.append(value.detach()); self.labels.append(label)
        self.counts[label]=self.counts.get(label,0)+1

    def _attention(self,idx):
        def hook(module,args,kwargs):
            s=self.states[idx]
            if s is None or s['mode']!='gen': return
            p=s['p']; q,k=s['rope']; ti=p['packed_text_indexes'];vi=p['packed_vae_token_indexes']
            branches=len(p['query_lens']);nt=len(ti)//branches;nv=len(vi)//branches
            aq,ak=args[:2];meta=args[3] if len(args)>3 else kwargs.get('attn_metadata')
            mask=getattr(meta,'attn_mask',None)
            lengths=([0]*branches if s['old'] is None else p['past_key_values'].key_values_lens)
            if lengths is None: lengths=[len(s['old'])]
            if len(lengths)!=branches: raise ValueError('Actual cache branch count')
            if not p['update_past_key_values']:
                if branches not in (self.batch_n,2*self.batch_n) or nt!=2: raise ValueError('CFG layout')
                if idx==0:
                    self.shapes.append(dict(step=self.step,q=list(aq.shape),k=list(ak.shape)))
            offset=0
            for b,length in enumerate(lengths):
                text,vae=ti[b*nt:(b+1)*nt],vi[b*nv:(b+1)*nv]
                eq=torch.cat([q[text],q[vae]])
                ek=torch.cat(([s['old'][offset:offset+length]] if length else [])+[k[text],k[vae]])
                pad=ak.shape[1]-len(ek)
                if pad<0:raise ValueError('Negative padding')
                if mask is not None:
                    if mask.dtype!=torch.bool or mask.ndim!=2 or mask.shape!=(branches,ak.shape[1]):raise ValueError('Mask shape')
                    self._equal(mask[b],torch.arange(ak.shape[1],device=ak.device)>=pad,'padding_mask',idx)
                elif pad:raise ValueError('Unmasked padding')
                self._equal(aq[b],eq,'query_identity',idx)
                self._equal(ak[b,pad:],ek,'key_identity',idx)
                if not p['update_past_key_values']:
                    nq=nv+2
                    self._equal(text,torch.tensor([b*nq,b*nq+nq-1],device=text.device),'target_markers',idx)
                    self._equal(vae,torch.arange(b*nq+1,b*nq+nq-1,device=vae.device),'target_positions',idx)
                offset+=length
        return hook

    def _probe(self,idx):
        def hook(module,args,kwargs,out):
            s=self.states[idx]
            if idx!=0 or self.step!=1 or not self.batch_n or s is None or s['mode']!='gen' or s['p']['update_past_key_values']:return
            q,k,v=args[:3];meta=args[3] if len(args)>3 else kwargs.get('attn_metadata');mask=getattr(meta,'attn_mask',None)
            if mask is not None:
                pk=k.clone();pv=v.clone();pk[~mask]=1000;pv[~mask]=-1000
                other=module.forward(q,pk,pv,meta)
                self._equal(other,out,'padding_poison',idx)
                del pk,pv,other
            if q.shape[0]>1:
                pk=k.clone();pv=v.clone();pk[0]=1000;pv[0]=-1000
                other=module.forward(q,pk,pv,meta)
                self._equal(other[1:],out[1:],'cross_branch_poison',idx)
        return hook

    def finish(self, steps, n):
        if len(self.shapes)!=steps or [s['step'] for s in self.shapes]!=list(range(1,steps+1)):
            raise ValueError('Denoising step coverage')
        cfg_steps=sum(s['q'][0]==2*n for s in self.shapes)
        for idx,_ in self.layers:
            if self.counts.get(f'target_positions:layer{idx}') != n*(steps+cfg_steps):raise ValueError('Layer/branch coverage')
        if not self.pending:raise ValueError('No tensor checks')
        passed=torch.stack(self.pending).cpu().tolist()
        bad=[label for label,ok in zip(self.labels,passed) if not ok]
        if bad:raise ValueError('Tensor audit: '+repr(bad[:10]))
        result=dict(status='passed',checks=dict(self.counts),layers=len(self.layers),steps=steps,cfg_steps=cfg_steps,
                    exact_tensor_checks=len(passed),model_forward_shapes=self.shapes,
                    method='post-RoPE Q/K identity; native masks; isolated padding and cross-branch poison probes')
        self.pending.clear();self.labels.clear()
        return result

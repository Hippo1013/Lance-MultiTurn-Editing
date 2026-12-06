# SPDX-License-Identifier: Apache-2.0
"""One resident Lance; isolated single-image prefill and true packed denoising."""
from __future__ import annotations
import copy
import os
import time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from PIL import Image
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.lance.lance_transformer import NaiveCache
from .omni_pipeline import LanceHistoryPipeline, clone_context
from .imug_pipeline import move, pack_inputs
from .imug_audit import ImugAudit
from .images import image_hash
from .protocol import Segment
from .edival_multipass import SETTINGS, SYSTEM_PROMPT, PROTOCOL, sha, write, validate_request
from .attention_regions_v2 import RegionAttentionObserver, validate_attention

class PackedRegionObserver:
    """Slice native positive Q/K by actual branch lengths before v2 observation."""
    def __init__(self, bagel, items, audit):
        self.bagel=bagel;self.audit=audit;self.handles=[];self.step=-1;self.timesteps=[]
        self.observers=[RegionAttentionObserver(bagel,x['trace'],x['gen']['kv_lens'][0],2,1024,30) for x in items]
    def __enter__(self):
        self.original=self.bagel.forward
        def forward(*args,**kw):
            self.step+=1;self.timesteps.append(kw['timestep'][0].detach().clone())
            return self.original(*args,**kw)
        self.bagel.forward=forward
        for index,layer in self.observers[0].layers:
            def hook(module,args,kwargs,index=index):
                q,k=args[:2];n=len(self.observers)
                if q.shape[0] not in (n,2*n) or q.shape[1]!=1026:raise ValueError('Positive branch layout')
                meta=args[3] if len(args)>3 else kwargs.get('attn_metadata');mask=getattr(meta,'attn_mask',None)
                for b,obs in enumerate(self.observers):
                    length=len(obs.labels);pad=k.shape[1]-length
                    if pad<0:raise ValueError('Observer key length')
                    if mask is not None:
                        expected=torch.arange(k.shape[1],device=k.device)>=pad
                        self.audit.check((mask[b]==expected).all(),f'observer_mask:{index}')
                    elif pad:raise ValueError('Observer unmasked padding')
                    obs.step=self.step
                    if (self.step,index) in obs.rows:raise ValueError('Duplicate observer row')
                    obs.observe(q[b:b+1,2:].permute(0,2,1,3).detach(),k[b:b+1,pad:].permute(0,2,1,3).detach(),index)
            self.handles.append(layer.register_forward_pre_hook(hook,with_kwargs=True))
        return self
    def __exit__(self,*args):
        self.bagel.forward=self.original
        for h in self.handles:h.remove()
        for obs in self.observers:obs.timesteps=self.timesteps;obs.step=self.step

class EdiValMultipassPipeline(LanceHistoryPipeline):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.identity=None
        torch.set_num_threads(4)
        try:torch.set_num_interop_threads(1)
        except RuntimeError:pass
    @staticmethod
    def _segment_strings(task, modality):
        if (task,modality)!=('image_edit','image'):raise ValueError('Image edit only')
        return (f'<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n',
            '<|im_end|>\n<|im_start|>assistant\n')
    def _prepare(self,r,image):
        validate_request(r)
        if image.size!=(512,512) or image_hash(image)!=r['input_hash']:raise ValueError('Input pixels/dimensions')
        self._clear_history();self._audit=True;self._times={};self._counts={'vit_encodes':0,'vae_encodes':0}
        self.identity.orders={}
        header,suffix=self._segment_strings('image_edit','image')
        ctx=self._new_gen_context();trace=[];self._raw_text_prefill(ctx,header)
        # Preserve the original RNG domain of the source image's real ordinal.
        self._prefill_image(ctx,image,r['source_image_turn'],r['session_id'],SETTINGS,(512,512),trace)
        order=self.identity.image_cache_order()
        for x in trace:
            x['source_image_turn']=r['source_image_turn'];x['image_index']=0
            a,b=x['tokens'];x['cache_identity_verified']=True
            if x['kind']=='vit':x.update(marker_key_positions=[a,b-1],cache_order='input-order')
            else:
                if order!=[0,b-a-1]+list(range(1,b-a-1)):raise ValueError('VAE gather identity')
                x.update(marker_key_positions=[a,a+1],spatial_tokens=[a+2,b],cache_order='text-markers-then-spatial')
        neg=clone_context(ctx);nt=copy.deepcopy(trace);gen=ctx
        self._text(gen,Segment('text','label',1,''),trace)
        self._text(gen,Segment('text','current',1,r['instruction']),trace)
        self._text(neg,Segment('text','label',1,''),nt)
        self._raw_text_prefill(gen,suffix);self._raw_text_prefill(neg,suffix)
        gi=self._to_device(self.bagel.prepare_vae_latent(curr_kvlens=gen['kv_lens'],curr_rope=[gen['latest_vae_rope']],image_sizes=[(512,512)],new_token_ids=self.new_token_ids))
        ni=self._to_device(self.bagel.prepare_vae_latent_cfg(curr_kvlens=neg['kv_lens'],curr_rope=[neg['latest_vae_rope']],image_sizes=[(512,512)]))
        self._regen_init_noise_on_device(gi,r['seed'])
        for key in ('key_values_lens','packed_indexes','packed_key_value_indexes'):gi.pop(key,None)
        item=dict(request=r,gen=move(gen,'cpu'),neg=move(neg,'cpu'),gi=move(gi,'cpu'),ni=move(ni,'cpu'),trace=trace,negative_trace=nt)
        self._clear_history()
        return item
    @torch.inference_mode()
    def forward(self,req):
        if len(req.prompts)!=1:raise ValueError('One explicit bundle')
        p=req.prompts[0];bundle=(p.get('extra_args') or {}).get('edival_multipass')
        if bundle is None:
            if self.identity is not None:raise ValueError('Unstructured experiment request')
            return super().forward(req)
        if self.identity is None:self.identity=ImugAudit(self.bagel)
        rs=bundle['requests'];images=p['multi_modal_data']['image'];n=len(rs)
        if n<1 or n>24 or len(images)!=n or len({r['request_key'] for r in rs})!=n:raise ValueError('Request boundaries')
        d=Path(bundle['output_directory']);d.mkdir(exist_ok=False,parents=True)
        write(d/'requests.json',bundle)
        self.identity.reset();self.identity.batch_n=0
        torch.cuda.synchronize(self.device);torch.cuda.reset_peak_memory_stats(self.device)
        start=time.perf_counter();original=self.bagel.forward;items=[]
        try:
            for r,im in zip(rs,images,strict=True):items.append(self._prepare(r,im))
            prefill=time.perf_counter()-start
            gis=[move(x['gi'],self.device) for x in items]
            pcs=[move(x['gen']['past_key_values'],self.device) for x in items]
            ncs=[move(x['neg']['past_key_values'],self.device) for x in items]
            pids=[move(x['ni']['cfg_packed_position_ids'],self.device) for x in items]
            # Single-request reference keeps the original native cache and tensor layout.
            packed=gis[0] if n==1 else pack_inputs(gis)
            pos=pcs[0] if n==1 else NaiveCache.merge(pcs)
            neg=ncs[0] if n==1 else NaiveCache.merge(ncs)
            pids=pids[0] if n==1 else torch.cat(pids,dim=1 if pids[0].ndim==2 else 0)
            self.identity.batch_n=n
            def forward(*args,**kw):
                self.identity.step+=1
                if n>1:kw.update(cfg_vae_lengths=[1024]*n,cfg_text_scales=[kw['cfg_text_scale']]*n,cfg_img_scales=[1.0]*n)
                return original(*args,**kw)
            self.bagel.forward=forward
            observer=PackedRegionObserver(self.bagel,items,self.identity) if bundle.get('observe',True) else None
            tick=time.perf_counter();s=SETTINGS
            with torch.autocast(**self._autocast_kwargs()),(observer or nullcontext()):
                latents,*_=self.bagel.generate_image(past_key_values=pos,cfg_text_past_key_values=neg,cfg_img_past_key_values=pos,
                    num_timesteps=s.steps,timestep_shift=s.timestep_shift,cfg_text_scale=s.cfg_text_scale,cfg_img_scale=1.0,
                    cfg_interval=s.cfg_interval,cfg_renorm_type=s.cfg_renorm_type,cfg_renorm_min=s.cfg_renorm_min,
                    cfg_text_packed_position_ids=pids,cfg_img_packed_position_ids=None,**packed)
            torch.cuda.synchronize(self.device);denoise=time.perf_counter()-tick
            self.identity.batch_n=0;self.bagel.forward=original
            if len(latents)!=n:raise ValueError('Output count')
            for i,(item,latent) in enumerate(zip(items,latents,strict=True)):
                if not bool(torch.isfinite(latent).all()):raise ValueError('Nonfinite latent')
                im=self._decode_image_from_latent(self.bagel,self.vae,latent,(512,512)).convert('RGB');im.save(d/f'{i}.png')
                write(d/f'{i}.first.json',dict(request=item['request'],output_hash=image_hash(im)))
            audit=self.identity.finish(30,n)
            records=[]
            for i,item in enumerate(items):
                att=None
                if observer:
                    att=observer.observers[i].save(d/f'{i}.attention.npz')
                    validate_attention(d/f'{i}.attention.npz',att,item['trace'],item['gen']['kv_lens'][0],30)
                with Image.open(d/f'{i}.png') as im:out_hash=image_hash(im)
                r=dict(request=item['request'],output_hash=out_hash,file_sha256=sha(d/f'{i}.png'),
                    backend=dict(protocol=PROTOCOL,seed=item['request']['seed'],turn=item['request']['turn'],
                        image_hashes=[item['request']['input_hash']],positive_trace=item['trace'],negative_trace=item['negative_trace'],
                        positive_kv_tokens=item['gen']['kv_lens'][0],negative_kv_tokens=item['neg']['kv_lens'][0],
                        prefix_segments_reused=0,attention=att,cache_identity_audit=audit,
                        source_image_turn=item['request']['source_image_turn'],current_instruction_turn=item['request']['turn'],
                        system_prompt_sha256=__import__('hashlib').sha256(SYSTEM_PROMPT.encode()).hexdigest()))
                write(d/f'{i}.json',r);records.append(r)
            ev=dict(status='passed',batch_size=n,records=records,audit=audit,prefill_seconds=prefill,denoise_seconds=denoise,
                wall_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),model_pid=os.getpid(),
                unique_weight_bytes=sum({x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for x in self.bagel.parameters()}.values()),
                attention_bytes=sum((d/f'{i}.attention.npz').stat().st_size for i in range(n)) if observer else 0)
            write(d/'batch.receipt.json',ev)
            with Image.open(d/'0.png') as im:first=im.copy()
            return DiffusionOutput(output=dict(payload=dict(image=first),metadata=dict(edival_multipass=dict(receipt=str(d/'batch.receipt.json'),sha256=sha(d/'batch.receipt.json')))))
        except BaseException as e:
            write(d/'failure.json',dict(error=repr(e),batch_size=n,wall_seconds=time.perf_counter()-start));raise
        finally:
            self.bagel.forward=original;self.identity.batch_n=0;self.identity.pending.clear();self.identity.labels.clear();self._clear_history()

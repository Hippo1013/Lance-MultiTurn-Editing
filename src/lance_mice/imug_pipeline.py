# SPDX-License-Identifier: Apache-2.0
"""IMUG A/B, single resident model, variable-bucket packed denoising.

No old frozen pipeline or installed package is modified. Request-local mRoPE
is preserved while storage indexes alone receive packing offsets.
"""
from __future__ import annotations
import copy
import hashlib
import os
import time
from collections import OrderedDict
from pathlib import Path
import torch
from PIL import Image
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.lance.lance_transformer import NaiveCache
from .omni_pipeline import LanceHistoryPipeline, clone_context
from .imug_audit import ImugAudit
from .imug_data import SETTINGS, validate_request, validate_record, write, sha
from .images import bucket_size, image_hash
from .protocol import digest, prefix_length, segment_signature, reusable_prefix, derive_seed

def move(x, device):
    if isinstance(x, torch.Tensor): return x.detach().to(device)
    if isinstance(x, NaiveCache):
        y=NaiveCache(x.num_layers);y.key_values_lens=copy.deepcopy(x.key_values_lens)
        y.key_cache=move(x.key_cache,device);y.value_cache=move(x.value_cache,device);return y
    if isinstance(x,dict):return {k:move(v,device) for k,v in x.items()}
    if isinstance(x,list):return [move(v,device) for v in x]
    if isinstance(x,tuple):return tuple(move(v,device) for v in x)
    return x

def tensor_bytes(x):
    if isinstance(x,torch.Tensor):return x.numel()*x.element_size()
    if isinstance(x,NaiveCache):return tensor_bytes(x.key_cache)+tensor_bytes(x.value_cache)
    if isinstance(x,dict):return sum(tensor_bytes(v) for v in x.values())
    if isinstance(x,(list,tuple)):return sum(map(tensor_bytes,x))
    return 0

def pack_inputs(items):
    lengths=[int(x['packed_seqlens'].item()) for x in items]
    if len(set(lengths))!=1:raise ValueError('Mixed query shapes')
    result={}
    if any(set(x)!=set(items[0]) for x in items):raise ValueError('Input schema mismatch')
    for key in items[0]:
        xs=[x[key] for x in items]
        if key in ('packed_text_indexes','packed_vae_token_indexes'):
            xs=[x+i*lengths[0] for i,x in enumerate(xs)]
        result[key]=torch.cat(xs,dim=1 if key=='packed_position_ids' and xs[0].ndim==2 else 0)
    return result

class ImugPipeline(LanceHistoryPipeline):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        torch.set_num_threads(4)
        try:torch.set_num_interop_threads(1)
        except RuntimeError:pass
        # The engine runs its stock warmup before any experimental request.
        # Install experiment-only hooks after warmup has finished.
        self.identity=None
        self.pool=OrderedDict();self.pool_limit=int(os.environ.get('IMUG_CPU_CACHE_GIB','16'))*(1<<30)

    def _prefill_image(self,ctx,image,image_index,session_id,settings,target_size,trace):
        self.identity.orders={}
        super()._prefill_image(ctx,image,image_index,session_id,settings,target_size,trace)
        vit,vae=trace[-2:]
        a,b=vae['tokens']; order=self.identity.image_cache_order()
        if order!=[0,b-a-1]+list(range(1,b-a-1)):raise ValueError('VAE cache gather identity')
        vit['cache_order']='input-order';vae['cache_order']='text-markers-then-spatial'
        vae['spatial_tokens']=[a+2,b]
        for x in (vit,vae):x['cache_identity_verified']=True

    def _prepare(self,h,images):
        validate_request(h)
        if len(images)!=len(h['instructions']) or [image_hash(im) for im in images]!=h['image_hashes']:
            raise ValueError('Transport/history RGB mismatch')
        sid=h['session_id'];settings=SETTINGS;self._history_protocol=settings.history_protocol;self._audit=True
        segments=self._history_segments(h['instructions']);boundary=prefix_length(segments)
        signatures=[segment_signature(s,h['image_hashes']) for s in segments[:boundary]]
        cache_key=digest([sid,h['group'],h['negative_mode'],settings.identity()])
        old=self.pool.pop(cache_key,None)
        self._encoded={} if old is None else move(old['encoded'],self.device)
        self._times={};self._counts={'vit_encodes':0,'vae_encodes':0}
        reused=0 if old is None else reusable_prefix(old['signatures'],signatures)
        header,suffix=self._segment_strings('image_edit','image')
        target=bucket_size(*images[0].size,768);w,height=target
        # Check actual flattened learned-position table bounds (Lance mRoPE
        # additionally retains the separate spatial axes).
        if (height//16-1)*self.bagel.max_latent_size+w//16-1>=self.bagel.max_latent_size**2:
            raise ValueError('Learned-position table overflow')
        if reused:ctx=move(old['ctx'],self.device);trace=copy.deepcopy(old['trace'])
        else:
            ctx=self._new_gen_context();trace=[];self._raw_text_prefill(ctx,header)
        for seg in segments[reused:boundary]:
            if seg.kind=='image':self._prefill_image(ctx,images[seg.image_index],seg.image_index,sid,settings,target,trace)
            else:self._text(ctx,seg,trace)
        # The immutable before-current-instruction prefix is copied to CPU.
        saved=dict(ctx=move(ctx,'cpu'),trace=copy.deepcopy(trace),signatures=signatures)
        if h['negative_mode']=='drop_current':
            neg=clone_context(ctx);nt=copy.deepcopy(trace)
        else:
            neg=self._new_gen_context();nt=[];self._raw_text_prefill(neg,header)
            i=len(images)-1
            # SAME image index and encoded image features; NEW contextual KV.
            self._prefill_image(neg,images[i],i,sid,settings,target,nt)
        gen=ctx;gt=copy.deepcopy(trace)
        for seg in segments[boundary:]:
            self._text(gen,seg,gt)
            if h['negative_mode']=='drop_current' and seg.role!='current':self._text(neg,seg,nt)
        self._raw_text_prefill(gen,suffix);self._raw_text_prefill(neg,suffix)
        shape=(height,w)
        gi=self._to_device(self.bagel.prepare_vae_latent(curr_kvlens=gen['kv_lens'],curr_rope=[gen['latest_vae_rope']],image_sizes=[shape],new_token_ids=self.new_token_ids))
        ni=self._to_device(self.bagel.prepare_vae_latent_cfg(curr_kvlens=neg['kv_lens'],curr_rope=[neg['latest_vae_rope']],image_sizes=[shape]))
        self._regen_init_noise_on_device(gi,h['seed'])
        for key in ('key_values_lens','packed_indexes','packed_key_value_indexes'):gi.pop(key,None)
        saved['encoded']=move(self._encoded,'cpu');self._encoded={}
        self.pool[cache_key]=saved
        while sum(tensor_bytes(v) for v in self.pool.values())>self.pool_limit:self.pool.popitem(last=False)
        return dict(request=h,gen=move(gen,'cpu'),neg=move(neg,'cpu'),gi=move(gi,'cpu'),ni=move(ni,'cpu'),
                    positive_trace=gt,negative_trace=nt,shape=shape,target=target,reused=reused,
                    system_header=header,assistant_suffix=suffix,counts=dict(self._counts))

    @torch.inference_mode()
    def forward(self,req):
        if len(req.prompts)!=1:raise ValueError('One explicit IMUG bundle required')
        prompt=req.prompts[0];bundle=(prompt.get('extra_args') or {}).get('imug_batch')
        if bundle is None:
            if self.identity is not None:raise ValueError('Unstructured request after experiment startup')
            return super().forward(req)
        if self.identity is None:self.identity=ImugAudit(self.bagel)
        if bundle.get('clear_cache',False):self.pool.clear();self._encoded={}
        histories=bundle['histories'];n=len(histories)
        if n<1 or len({h['request_key'] for h in histories})!=n:raise ValueError('Duplicate/empty batch')
        if len({h['negative_mode'] for h in histories})!=1:raise ValueError('Mixed CFG policies')
        for h in histories:validate_request(h)
        destination=Path(bundle['output_directory']).resolve()
        if not destination.is_dir() or list(destination.iterdir()):raise ValueError('Nonempty output transaction')
        write(destination/'requests.json',dict(histories=histories,run_fingerprint=bundle['run_fingerprint']))
        images=prompt['multi_modal_data']['image']
        if len(images)!=sum(len(h['instructions']) for h in histories):raise ValueError('Bundle image boundaries')
        self.identity.reset();self.identity.batch_n=0
        torch.cuda.synchronize(self.device);torch.cuda.reset_peak_memory_stats(self.device)
        started=time.perf_counter();items=[];offset=0;original_forward=self.bagel.forward
        try:
            for h in histories:
                count=len(h['instructions']);items.append(self._prepare(h,images[offset:offset+count]));offset+=count
            if len({x['shape'] for x in items})!=1:raise ValueError('Mixed output dimensions')
            prefill_seconds=time.perf_counter()-started
            gi=[move(x['gi'],self.device) for x in items];packed=pack_inputs(gi)
            pos=NaiveCache.merge([move(x['gen']['past_key_values'],self.device) for x in items])
            neg=NaiveCache.merge([move(x['neg']['past_key_values'],self.device) for x in items])
            npids=[move(x['ni']['cfg_packed_position_ids'],self.device) for x in items]
            npids=torch.cat(npids,dim=1 if npids[0].ndim==2 else 0)
            nv=[int(x['gi']['packed_init_noises'].shape[0]) for x in items]
            if any(v!=items[0]['shape'][0]*items[0]['shape'][1]//256 for v in nv):raise ValueError('VAE token geometry')
            def forward(*args,**kw):
                self.identity.step+=1
                kw.update(cfg_vae_lengths=nv,cfg_text_scales=[kw['cfg_text_scale']]*n,cfg_img_scales=[1.0]*n)
                return original_forward(*args,**kw)
            self.bagel.forward=forward;self.identity.batch_n=n
            torch.cuda.synchronize(self.device);tick=time.perf_counter()
            s=SETTINGS
            with torch.autocast(**self._autocast_kwargs()):
                latents,*_=self.bagel.generate_image(past_key_values=pos,cfg_text_past_key_values=neg,cfg_img_past_key_values=pos,
                    num_timesteps=s.steps,timestep_shift=s.timestep_shift,cfg_text_scale=s.cfg_text_scale,cfg_img_scale=1.0,
                    cfg_interval=s.cfg_interval,cfg_renorm_type=s.cfg_renorm_type,cfg_renorm_min=s.cfg_renorm_min,
                    cfg_text_packed_position_ids=npids,cfg_img_packed_position_ids=None,**packed)
            torch.cuda.synchronize(self.device);denoise_seconds=time.perf_counter()-tick
            if len(latents)!=n:raise ValueError('Output count')
            self.identity.batch_n=0;self.bagel.forward=original_forward
            records=[];tick=time.perf_counter()
            # Save all first PNGs before asserting the deferred tensor audit.
            for i,(item,latent) in enumerate(zip(items,latents,strict=True)):
                im=self._decode_image_from_latent(self.bagel,self.vae,latent,item['shape']).convert('RGB')
                path=destination/f'{i}.png';im.save(path)
                with path.open('rb') as f:os.fsync(f.fileno())
                b=dict(seed=item['request']['seed'],input_hashes=item['request']['image_hashes'],
                       encoding_seeds=[dict(image_index=j,vit=derive_seed(42,item['request']['session_id'],'vit',j),
                           vae=derive_seed(42,item['request']['session_id'],'vae',j)) for j in range(len(item['request']['image_hashes']))],
                       positive_trace=item['positive_trace'],negative_trace=item['negative_trace'],
                       positive_kv_tokens=item['gen']['kv_lens'][0],negative_kv_tokens=item['neg']['kv_lens'][0],
                       positive_rope_anchor=item['gen']['latest_vae_rope'],negative_rope_anchor=item['neg']['latest_vae_rope'],
                       system_header=item['system_header'],assistant_suffix=item['assistant_suffix'],
                       prefix_segments_reused=item['reused'],counts=item['counts'])
                r=dict(index=i,request=item['request'],output_hash=image_hash(im),file_sha256=sha(path),size=list(im.size),backend=b)
                write(destination/f'{i}.first.json',r);records.append(r)
            torch.cuda.synchronize(self.device);decode_write_seconds=time.perf_counter()-tick
            audit=self.identity.finish(s.steps,n)
            for r in records:r['backend']['audit']=audit;validate_record(r,r['request'])
            weights={p.untyped_storage().data_ptr():p.untyped_storage().nbytes() for p in self.bagel.parameters()}
            ev=dict(status='passed',records=records,batch_size=n,model_pid=os.getpid(),
                    unique_weight_storages=len(weights),unique_weight_bytes=sum(weights.values()),
                    run_fingerprint=bundle['run_fingerprint'],prefill_seconds=prefill_seconds,denoise_seconds=denoise_seconds,
                    decode_write_seconds=decode_write_seconds,elapsed_seconds=time.perf_counter()-started,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                    total_gpu_bytes=torch.cuda.get_device_properties(self.device).total_memory,
                    cpu_cache_bytes=sum(tensor_bytes(v) for v in self.pool.values()),
                    cache_start='cold' if bundle.get('clear_cache') else 'resident',
                    cfg_normalization='native per-request global norm',audit=audit)
            write(destination/'batch.receipt.json',ev)
            with Image.open(destination/'0.png') as im:first=im.copy()
            return DiffusionOutput(output={'payload':{'image':first},'metadata':{'imug_batch':dict(receipt=str(destination/'batch.receipt.json'),sha256=sha(destination/'batch.receipt.json'),batch_size=n)}})
        except BaseException as e:
            write(destination/'failure.json',dict(error=repr(e),batch_size=n,elapsed_seconds=time.perf_counter()-started,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device)))
            self.pool.clear();self._encoded={}
            raise
        finally:
            self.bagel.forward=original_forward;self.identity.batch_n=0
            self.identity.pending.clear();self.identity.labels.clear();self._clear_history()

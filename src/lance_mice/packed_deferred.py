# SPDX-License-Identifier: Apache-2.0
# Portions adapted from vLLM-Omni Lance/BAGEL; see THIRD_PARTY_NOTICES.md.
"""Single-weight, request-isolated packed Lance denoising for engineering benchmarks.

Prefill is the unchanged frozen single-request preparation, done separately.
Only compatible 512px requests share transformer denoising. No scheduler or
production-runtime changes are made by this module. See docs/packed-batch.md.
"""
from __future__ import annotations
import copy
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.lance.lance_transformer import NaiveCache
from .omni_pipeline import LanceHistoryPipeline, clone_context
from .semantic_pipeline import SemanticLancePipeline
from .cache_semantics import CacheIdentityAudit
from .images import bucket_size, image_hash
from .protocol import derive_seed, digest, prefix_length, reusable_prefix, segment_signature
from .settings import Settings
from .intervention import AttentionIntervention, biased_attention
from .deferred_checks import CHECKS


def key_padding(mask, branch, total, valid):
    """Validate the actual native mask, then return physical left padding.

    A boolean True is a real key in this pinned backend; no causal masking is
    applied to denoising. Padding is storage only and never changes RoPE.
    """
    pad = total - valid
    if pad < 0:
        raise ValueError('Negative padding')
    if mask is None:
        if pad:
            raise ValueError('Missing padding mask')
    else:
        if mask.dtype != torch.bool or mask.ndim != 2 or mask.shape[1] != total:
            raise ValueError('Unsupported native key mask')
        expected = torch.arange(total, device=mask.device) >= pad
        if not CHECKS.equal(mask[branch], expected, 'padding_mask'):
            raise ValueError('Native mask permits padding or hides real keys')
    return pad


def pack_inputs(items):
    """Pack query storage indexes; preserve request-local 3-axis mRoPE IDs."""
    lens = [int(x['packed_seqlens'].item()) for x in items]
    if len(set(lens)) != 1 or lens[0] != 1026:
        raise ValueError('Only matching 512px query buckets are admitted')
    result = {}
    for key in items[0]:
        xs = [x[key] for x in items]
        if key in ('packed_text_indexes', 'packed_vae_token_indexes'):
            offset = 0; shifted = []
            for x, n in zip(xs, lens, strict=True):
                shifted.append(x + offset); offset += n
            result[key] = torch.cat(shifted)
        else:
            result[key] = torch.cat(xs, dim=1 if key == 'packed_position_ids' and xs[0].ndim == 2 else 0)
    return result


def packed_biased_attention(q,k,v,keys,pads,alpha=2,chunk=64):
    """[B,H,Q/K,D] full-key formula; each request has its own mask and bias."""
    outputs=[];stats=[]
    with torch.autocast(q.device.type,enabled=False):
        k,v=k.float(),v.float()
        pad_tensor=CHECKS.cached(('pads',str(k.device),tuple(pads)),lambda:torch.tensor(pads,device=k.device))
        valid=torch.arange(k.shape[2],device=k.device)[None,:]>=pad_tensor[:,None]
        selected=torch.zeros((len(keys),k.shape[2]),dtype=torch.bool,device=k.device)
        for b,positions in enumerate(keys):selected[b,positions]=True
        CHECKS.add(~(selected & ~valid).any(),'selected_keys_not_padding')
        bias=selected.float()[:,None,None,:]*math.log(alpha)
        selector=selected[:,None,None,:]
        for start in range(0,q.shape[2],chunk):
            logits=q[:,:,start:start+chunk].float()@k.transpose(-1,-2)*q.shape[-1]**-.5
            logits.masked_fill_(~valid[:,None,None,:],float('-inf'))
            before=(logits.softmax(-1)*selector).sum(-1)
            probs=(logits+bias).softmax(-1)
            after=(probs*selector).sum(-1)
            expected=alpha*before/(1+(alpha-1)*before)
            stats.append(torch.stack((before.sum(-1),after.sum(-1),(after-expected).abs().amax(-1),(probs.sum(-1)-1).abs().amax(-1)),-1))
            outputs.append(probs@v)
        rows=torch.stack(stats)
        result=torch.stack((rows[...,0].sum(0)/q.shape[2],rows[...,1].sum(0)/q.shape[2],rows[...,2].amax(0),rows[...,3].amax(0)),-1)
    return torch.cat(outputs,2).to(q.dtype),result


class BatchCacheIdentityAudit(CacheIdentityAudit):
    def __init__(self, bagel, all_layers=True):
        self.active_batch = None
        super().__init__(bagel, all_layers=all_layers)

    def _attention(self, idx):
        single = super()._attention(idx)
        def hook(module, args, kwargs):
            if self.active_batch is None:
                return single(module, args, kwargs)
            state = self.states[idx]
            if state is None or state['mode'] != 'gen' or state['p']['update_past_key_values']:
                raise ValueError('Unexpected operation during batched denoising')
            p = state['p']; q, k = state['rope']; ti = p['packed_text_indexes']; vi = p['packed_vae_token_indexes']
            n = len(self.active_batch); branches = len(p['query_lens'])
            if branches not in (n, 2*n):
                raise ValueError('Unexpected request/CFG branch layout')
            nt, nv = len(ti)//branches, len(vi)//branches
            if (nt, nv) != (2, 1024):
                raise ValueError('Unexpected marker/target counts')
            cache = p['past_key_values']; lengths = cache.key_values_lens
            if len(lengths) != branches or sum(lengths) != len(state['old']):
                raise ValueError('Cache boundary mismatch')
            aq, ak, av = args[:3]
            metadata = args[3] if len(args)>3 else kwargs.get('attn_metadata')
            mask = getattr(metadata, 'attn_mask', None)
            offset = 0
            references=CHECKS.cached(('query_indices',branches,str(ti.device)),lambda:(
                torch.arange(branches,device=ti.device)[:,None]*1026+torch.arange(2,device=ti.device)[None,:]*1025,
                torch.arange(branches,device=ti.device)[:,None]*1026+torch.arange(1,1025,device=ti.device)[None,:]))
            for b, length in enumerate(lengths):
                text, vae = ti[b*nt:(b+1)*nt], vi[b*nv:(b+1)*nv]
                if not CHECKS.equal(text,references[0][b],'text_index') or not CHECKS.equal(vae, references[1][b],'vae_index'):
                    raise ValueError('Packed query identity or request offset mismatch')
                expected_q = torch.cat([q[text], q[vae]])
                expected_k = torch.cat([state['old'][offset:offset+length], k[text], k[vae]])
                pad = key_padding(mask,b,ak.shape[1],len(expected_k))
                # Check every positive AND negative branch, on all 36 layers.
                if not CHECKS.equal(aq[b], expected_q,'native_query') or not CHECKS.equal(ak[b,pad:], expected_k,'native_key'):
                    raise ValueError(f'Batched native Q/K identity failure layer={idx} branch={b}')
                if not CHECKS.equal(aq[b,2:],q[vae],'target_query'):
                    raise ValueError('Batched target-query identity failure')
                if b<n:
                    evidence = self.active_batch[b]
                    for kind in ('positive_query','positive_key','target_query'):
                        key=f'{kind}:layer{idx}'; evidence['checks'][key]=evidence['checks'].get(key,0)+1
                    evidence.setdefault('batch_padding',{}).setdefault(str(idx),set()).add(pad)
                else:
                    evidence=self.active_batch[b-n]
                    key=f'negative_key:layer{idx}';evidence['checks'][key]=evidence['checks'].get(key,0)+1
                offset += length
        return hook


class PackedIntervention:
    """One hook applies each request's intervention to its own positive branch."""
    def __init__(self, bagel, items):
        self.bagel=bagel; self.items=items; self.step=0; self.handles=[];self.shapes=[];self.mask_poison_exact=None;self.cross_request_exact=None
        self.observers=[AttentionIntervention(bagel,x['gen_trace'],x['gen']['kv_lens'][0],2,1024,x['settings'].steps,x['history']['intervention']) for x in items]
        if any(o.steps!=self.observers[0].steps for o in self.observers):raise ValueError('Mixed steps')
        scopes=[(o.selected_steps,o.selected_heads) for o in self.observers]
        if any(x!=scopes[0] for x in scopes):raise ValueError('Packed requests must share step/layer/head scope')
        if any(o.config.alpha!=2 or o.config.query_chunk!=64 or
               any(h!=list(range(1,17)) for h in o.selected_heads.values()) for o in self.observers):
            raise ValueError('Packed intervention requires alpha2, chunk64 and all heads')

    def __enter__(self):
        self.original=self.bagel.forward
        def forward(*args,**kw):
            if args:raise ValueError('Keyword forward required')
            self.step+=1
            kw.update(cfg_vae_lengths=[1024]*len(self.items),cfg_text_scales=[kw['cfg_text_scale']]*len(self.items),cfg_img_scales=[1.0]*len(self.items))
            return self.original(**kw)
        self.bagel.forward=forward
        for index,module in self.observers[0].layers:
            self.handles.append(module.register_forward_hook(self._hook(index+1),with_kwargs=True))
        return self

    def _hook(self,layer):
        def hook(module,args,kwargs,output):
            q,k,v=args[:3];n=len(self.items)
            if q.ndim!=4 or output.shape!=q.shape or k.shape!=v.shape or q.shape[0] not in (n,2*n) or q.shape[1]!=1026 or q.shape[2]!=16:
                raise ValueError('Unsupported packed attention shape')
            meta=args[3] if len(args)>3 else kwargs.get('attn_metadata');mask=getattr(meta,'attn_mask',None)
            if layer==1:self.shapes.append(dict(step=self.step,q=list(q.shape),k=list(k.shape)))
            if layer==1 and self.step==1:
                # Invoke the SAME native backend directly, bypassing hooks, with
                # poisoned padding. No live tensor is changed. A correct mask
                # makes even extreme padding values exactly unobservable.
                poison_k=k.clone();poison_v=v.clone()
                if mask is not None:
                    poison_k[~mask]=1000;poison_v[~mask]=-1000
                poisoned=module.forward(q,poison_k,poison_v,meta)
                self.mask_poison_exact=CHECKS.equal(poisoned,output,'native_mask_poison')
                if not self.mask_poison_exact:raise ValueError('Native backend padding-poison isolation failed')
                # Change one real request's entire K/V; every other attention
                # branch must remain exactly unchanged. No live tensor mutates.
                poison_k=k.clone();poison_v=v.clone();poison_k[1]=1000;poison_v[1]=-1000
                poisoned=module.forward(q,poison_k,poison_v,meta)
                self.cross_request_exact=CHECKS.equal(poisoned[:1],output[:1],'native_cross_request_0') and CHECKS.equal(poisoned[2:],output[2:],'native_cross_request_rest')
                if not self.cross_request_exact:raise ValueError('Native backend cross-request isolation failed')
            pads=[];keys=[]
            for b,obs in enumerate(self.observers):
                coordinate=(self.step,layer)
                if coordinate in obs.visited or not 1<=self.step<=obs.steps:raise ValueError('Duplicate denoise coordinate')
                obs.step=self.step;obs.visited.add(coordinate)
                pad=key_padding(mask,b,k.shape[1],len(obs.layout['labels']));pads.append(pad)
                base_keys=CHECKS.cached(('target_keys',b,str(q.device)),lambda:torch.as_tensor(obs.keys,device=q.device))
                keys.append(base_keys+pad)
            if self.step not in self.observers[0].selected_steps or layer not in self.observers[0].selected_heads:
                # Keep the actual native tensor; this is not an FP32 no-op recomputation.
                return output
            # One B*H batched matmul for the expensive FP32 intervention path.
            # Invalid left padding receives -inf before BOTH softmax operations.
            qq=q[:n,2:].permute(0,2,1,3)
            repeat=q.shape[2]//k.shape[2]
            kk=k[:n].repeat_interleave(repeat,dim=2).permute(0,2,1,3)
            vv=v[:n].repeat_interleave(repeat,dim=2).permute(0,2,1,3)
            changed,stats=packed_biased_attention(qq,kk,vv,keys,pads,2,64)
            CHECKS.add(torch.isfinite(changed),'finite_value_output')
            CHECKS.add(torch.isfinite(stats),'finite_statistics')
            CHECKS.add(stats[:,:,2:].amax()<=5e-6,'formula_and_normalization')
            CHECKS.add(~(stats[:,:,1]+2e-6<stats[:,:,0]).any(),'target_mass_monotonic')
            result=output.clone();result[:n,2:]=changed.permute(0,2,1,3)
            if not CHECKS.equal(result[n:],output[n:],'negative_branch_unchanged') or not CHECKS.equal(result[:n,:2],output[:n,:2],'marker_queries_unchanged'):
                raise ValueError('Intervention changed negative branch or markers')
            delta=(changed-output[:n,2:].permute(0,2,1,3)).abs().flatten(1).amax(1)
            CHECKS.stats(self.observers,self.step,layer,pads,stats,delta)
            return result
        return hook

    def __exit__(self,*exc):
        for h in self.handles:h.remove()
        self.bagel.forward=self.original
        if exc[0] is None:CHECKS.flush()


class PackedLancePipeline(SemanticLancePipeline):
    def __init__(self,**kwargs):
        LanceHistoryPipeline.__init__(self,**kwargs)
        self.identity_audit=BatchCacheIdentityAudit(self.bagel,all_layers=True)

    def _prepare_history_batch_item(self, req, history):
        settings = Settings(**{**history["settings"], "cfg_interval": tuple(history["settings"]["cfg_interval"])})
        if history.get("protocol") != settings.history_protocol:
            raise ValueError("History protocol version mismatch")
        self._history_protocol = settings.history_protocol
        instructions = history["instructions"]
        session_id = history["session_id"]
        images = (req.prompts[0].get("multi_modal_data") or {}).get("image")
        if not isinstance(images, list) or len(images) != len(instructions):
            raise ValueError("Need one ordered input image for every instruction")
        if not all(isinstance(im, Image.Image) for im in images):
            raise ValueError("History images must be decoded PIL images")
        segments = self._history_segments(instructions)
        image_hashes = [image_hash(im) for im in images]
        if image_hashes != history["image_hashes"]:
            raise ValueError("Image content changed in request transport")
        seed = derive_seed(settings.seed, session_id, "noise", len(instructions))
        if req.sampling_params.seed != seed or req.sampling_params.num_inference_steps != settings.steps:
            raise ValueError("Sampling parameters disagree with history settings")

        session_key = digest([session_id, settings.identity(), history.get("audit", False)])
        if session_key != self._session_key or len(instructions) == 1:
            self._clear_history()
        self._session_key = session_key
        self._audit = bool(history.get("audit", False))
        self._times, self._counts = {}, {"vit_encodes": 0, "vae_encodes": 0}
        torch.cuda.reset_peak_memory_stats(self.device)
        target_size = bucket_size(*images[0].size, settings.resolution)
        # Flat learned positional indices must stay in the released table.
        w, h = target_size
        if (h // 16 - 1) * self.bagel.max_latent_size + w // 16 - 1 >= self.bagel.max_latent_size**2:
            raise ValueError(f"Target bucket exceeds learned positional table: {target_size}")

        boundary = prefix_length(segments)
        signatures = [segment_signature(s, image_hashes) for s in segments[:boundary]]
        reused = (reusable_prefix(self._prefix_signatures, signatures)
                  if settings.cache_mode == "prefix" and self._prefix is not None else 0)
        header, suffix = self._segment_strings("image_edit", "image")
        with self._measure("prefill_total"):
            if reused:
                ctx, trace = clone_context(self._prefix), copy.deepcopy(self._prefix_trace)
            else:
                ctx, trace = self._new_gen_context(), []
                self._raw_text_prefill(ctx, header)
            for segment in segments[reused:boundary]:
                if segment.kind == "image":
                    self._prefill_image(ctx, images[segment.image_index], segment.image_index,
                                        session_id, settings, target_size, trace)
                else:
                    self._text(ctx, segment, trace)
            if settings.cache_mode == "prefix":
                self._prefix = clone_context(ctx)
                self._prefix_signatures = signatures
                self._prefix_trace = copy.deepcopy(trace)

            gen = clone_context(ctx)
            neg = clone_context(ctx) if settings.cfg_text_scale > 1 else None
            gen_trace = copy.deepcopy(trace)
            neg_trace = copy.deepcopy(trace) if neg is not None else []
            for segment in segments[boundary:]:
                self._text(gen, segment, gen_trace)
                if neg is not None and segment.role != "current":
                    self._text(neg, segment, neg_trace)
            self._raw_text_prefill(gen, suffix)
            if neg is not None:
                self._raw_text_prefill(neg, suffix)

        shape = (h, w)
        gen_input = self.bagel.prepare_vae_latent(
            curr_kvlens=gen["kv_lens"], curr_rope=[ctx["latest_vae_rope"]],
            image_sizes=[shape], new_token_ids=self.new_token_ids)
        gen_input = self._to_device(gen_input)
        neg_input = self.bagel.prepare_vae_latent_cfg(
            curr_kvlens=(neg or gen)["kv_lens"], curr_rope=[ctx["latest_vae_rope"]], image_sizes=[shape])
        neg_input = self._to_device(neg_input)
        self._regen_init_noise_on_device(gen_input, seed)
        for key in ("key_values_lens", "packed_indexes", "packed_key_value_indexes"):
            gen_input.pop(key, None)

        return dict(settings=settings,history=history,gen=gen,neg=neg or gen,gen_input=gen_input,neg_input=neg_input,
                    gen_trace=gen_trace,neg_trace=neg_trace,session_id=session_id,instructions=instructions,seed=seed,
                    image_hashes=image_hashes,target_size=target_size,shape=shape,reused=reused,
                    times=dict(self._times),counts=dict(self._counts))

    @torch.inference_mode()
    def forward(self, req):
        if len(req.prompts)!=1:
            raise ValueError('Engineering batch uses one explicit bundle transport')
        prompt=req.prompts[0];bundle=(prompt.get('extra_args') or {}).get('lance_batch')
        if bundle is None:
            return super().forward(req)
        histories=bundle['histories'];n=len(histories)
        if n not in (2,4,8,12,16,32):raise ValueError('Only batch2,4,8,12,16,32')
        CHECKS.reset()
        destination=Path(bundle['output_directory']).resolve()
        if not destination.is_dir() or list(destination.iterdir()):raise ValueError('Need empty precreated engineering destination')
        images=(prompt.get('multi_modal_data') or {})['image']
        if len(images)!=sum(len(x['instructions']) for x in histories):raise ValueError('Bundle image count mismatch')
        items=[];offset=0;started=time.perf_counter()
        try:
            for history in histories:
                if not history.get('end_session') or not history.get('intervention'):raise ValueError('Benchmark requires session end and intervention')
                count=len(history['instructions']);ims=images[offset:offset+count];offset+=count
                self.identity_audit.reset();self._clear_history()
                child=SimpleNamespace(prompts=[dict(multi_modal_data=dict(image=ims))],sampling_params=SimpleNamespace(
                    seed=derive_seed(history['settings']['seed'],history['session_id'],'noise',count),
                    num_inference_steps=history['settings']['steps']))
                item=self._prepare_history_batch_item(child,history)
                item['cache_identity_audit']=copy.deepcopy(self.identity_audit.evidence());items.append(item)
            if len({json.dumps(x['settings'].identity(),sort_keys=True) for x in items})!=1:raise ValueError('Incompatible settings')
            if any(x['shape']!=(512,512) for x in items):raise ValueError('Only matching 512px bucket')
            # Each item has its independently sampled initial noise from its seed.
            # Concatenation changes storage only, never RNG stream or mRoPE.
            packed=pack_inputs([x['gen_input'] for x in items])
            poscache=NaiveCache.merge([x['gen']['past_key_values'] for x in items])
            negcache=NaiveCache.merge([x['neg']['past_key_values'] for x in items])
            negpids=[x['neg_input']['cfg_packed_position_ids'] for x in items]
            negpids=torch.cat(negpids,dim=1 if negpids[0].ndim==2 else 0)
            settings=items[0]['settings'];prefill_seconds=time.perf_counter()-started
            self.identity_audit.active_batch=[x['cache_identity_audit'] for x in items]
            intervention=PackedIntervention(self.bagel,items)
            torch.cuda.synchronize(self.device);tick=time.perf_counter();torch.cuda.reset_peak_memory_stats(self.device)
            with torch.autocast(**self._autocast_kwargs()),intervention:
                latents,*_=self.bagel.generate_image(past_key_values=poscache,cfg_text_past_key_values=negcache,
                    cfg_img_past_key_values=poscache,num_timesteps=settings.steps,timestep_shift=settings.timestep_shift,
                    cfg_text_scale=settings.cfg_text_scale,cfg_img_scale=1.0,cfg_interval=settings.cfg_interval,
                    cfg_renorm_type=settings.cfg_renorm_type,cfg_renorm_min=settings.cfg_renorm_min,
                    cfg_text_packed_position_ids=negpids,cfg_img_packed_position_ids=None,**packed)
            torch.cuda.synchronize(self.device);denoise_seconds=time.perf_counter()-tick
            if len(latents)!=n:raise ValueError('Batch result count mismatch')
            records=[]
            # Persist every first image before the final evidence validators run.
            for i,(item,latent) in enumerate(zip(items,latents,strict=True)):
                tick=time.perf_counter()
                image=self._decode_image_from_latent(self.bagel,self.vae,latent,item['shape'])
                torch.cuda.synchronize(self.device);decode_seconds=time.perf_counter()-tick
                tick=time.perf_counter();image.save(destination/f'{i}.png');write_seconds=time.perf_counter()-tick
                metadata=dict(protocol=settings.history_protocol,session_id=item['session_id'],turn=len(item['instructions']),
                    image_hashes=item['image_hashes'],seed=item['seed'],size=item['target_size'],prefix_segments_reused=item['reused'],
                    counts=item['counts'],seconds=dict(item['times'],denoise=denoise_seconds,decode=decode_seconds,write=write_seconds),
                    positive_trace=item['gen_trace'],negative_trace=item['neg_trace'],positive_kv_tokens=item['gen']['kv_lens'][0],
                    negative_kv_tokens=item['neg']['kv_lens'][0],peak_memory_bytes=torch.cuda.max_memory_allocated(self.device),
                    cache_identity_audit=item['cache_identity_audit'])
                # Sets are for cheap in-memory collection; serialize deterministic lists.
                metadata['cache_identity_audit']['batch_padding']={k:sorted(v) for k,v in metadata['cache_identity_audit'].get('batch_padding',{}).items()}
                record=dict(index=i,output_hash=image_hash(image),backend=metadata)
                (destination/f'{i}.first.json').write_text(json.dumps(record))
                records.append(record)
            for record,obs in zip(records,intervention.observers,strict=True):
                record['backend']['intervention']=obs.evidence()
                for layer in range(36):
                    if record['backend']['cache_identity_audit']['checks'].get(f'target_query:layer{layer}')!=settings.steps:
                        raise ValueError('Incomplete packed cache identity audit')
            weights={p.untyped_storage().data_ptr():p.untyped_storage().nbytes() for p in self.bagel.parameters()}
            evidence=dict(records=records,batch_size=n,model_pid=os.getpid(),unique_weight_storages=len(weights),
                unique_weight_bytes=sum(weights.values()),one_shared_bagel_object=id(self.bagel),
                prefill_seconds=prefill_seconds,denoise_seconds=denoise_seconds,deferred_gpu_checks=CHECKS.summary,model_forward_shapes=intervention.shapes,
                native_mask_poison_exact=intervention.mask_poison_exact,
                native_cross_request_exact=intervention.cross_request_exact,
                cfg_normalization='native _combine_cfg_per_request; independent 1024-token norms',
                key_layout='native left_pad_stack; masks exactly verified; logical key coordinates unchanged',
                output_directory=str(destination),elapsed_seconds=time.perf_counter()-started)
            (destination/'batch.receipt.json').write_text(json.dumps(evidence))
            with Image.open(destination/'0.png') as first:first=first.copy()
            return DiffusionOutput(output=dict(payload=dict(image=first),metadata=dict(lance_batch=evidence)))
        finally:
            self.identity_audit.active_batch=None
            self._clear_history()

from .speed_instrumentation import instrument
instrument(globals())

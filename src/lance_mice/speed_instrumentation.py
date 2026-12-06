"""Engineering profiler: first denoising step only, never production capture."""
import functools
import json
import os
from pathlib import Path
import time
import torch


def instrument(namespace):
    Pipeline=namespace['PackedLancePipeline'];Intervention=namespace['PackedIntervention'];Audit=namespace['BatchCacheIdentityAudit']
    state={'destination':None,'profile':False,'captured':False}
    def region(fn,name):
        @functools.wraps(fn)
        def run(*a,**kw):
            with torch.profiler.record_function(name):return fn(*a,**kw)
        return run
    original_factory=Audit._attention
    def factory(self,idx):return region(original_factory(self,idx),'CHECK.cache_identity')
    Audit._attention=factory
    original_hook=Intervention._hook
    def hook(self,idx):return region(original_hook(self,idx),'INTERVENTION.hook')
    Intervention._hook=hook
    original_bias=namespace['packed_biased_attention']
    def bias(q,k,v,keys,pads,*a,**kw):
        if os.environ.get('LANCE_SPEED_CAPTURE') and not state['captured']:
            dest=Path(os.environ['LANCE_SPEED_CAPTURE']);dest.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(q=q[:2,:,:128].detach().cpu(),k=k[:2].detach().cpu(),v=v[:2].detach().cpu(),
                keys=[x.detach().cpu() for x in keys[:2]],pads=pads[:2],
                scope='first selected layer, first two real requests, first128 target queries, all keys and heads'),dest)
            state['captured']=True
        with torch.profiler.record_function('BIAS.fp32_attention_and_statistics'):
            return original_bias(q,k,v,keys,pads,*a,**kw)
    namespace['packed_biased_attention']=bias
    original_init=Pipeline.__init__
    def initialize(self,*a,**kw):
        original_init(self,*a,**kw)
        for module in self.bagel.modules():
            if hasattr(module,'attn_noncausal_local'):
                m=module.attn_noncausal_local;m.forward=region(m.forward,'MODEL.native_attention')
    Pipeline.__init__=initialize
    original_forward=Pipeline.forward
    def forward(self,req):
        bundle=(req.prompts[0].get('extra_args') or {}).get('lance_batch')
        state['profile']=bool(bundle and bundle.get('speed_profile'));state['destination']=Path(bundle['output_directory']) if bundle else None
        return original_forward(self,req)
    Pipeline.forward=forward
    original_enter=Intervention.__enter__
    def enter(self):
        out=original_enter(self)
        if not state['profile']:return out
        previous=self.bagel.forward;count=0
        def model(*a,**kw):
            nonlocal count
            count+=1
            if count!=1:return previous(*a,**kw)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False) as prof:
                with torch.profiler.record_function('MODEL.complete_step'):result=previous(*a,**kw)
            events=[]
            selected=('CHECK.','BIAS.','INTERVENTION.','MODEL.','aten::equal','aten::_local_scalar_dense','aten::_to_copy','aten::item','cudaStreamSynchronize','cudaDeviceSynchronize','cudaMemcpyAsync')
            for x in prof.key_averages():
                if x.key.startswith(selected):
                    events.append(dict(name=x.key,count=x.count,cpu_total_us=x.cpu_time_total,cpu_self_us=x.self_cpu_time_total,
                        device_total_us=getattr(x,'device_time_total',0),device_self_us=getattr(x,'self_device_time_total',0)))
            (state['destination']/'first_step_profile.json').write_text(json.dumps(dict(scope='first denoising step only; inclusive regions overlap',events=events),indent=2))
            return result
        self.bagel.forward=model
        return out
    Intervention.__enter__=enter

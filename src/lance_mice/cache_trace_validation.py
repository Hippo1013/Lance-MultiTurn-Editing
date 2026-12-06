"""Validation-only pipeline: exact prefill K identity, no attention intervention.

Unlike the historical 512px semantic observer, this audit checks only cache
appends/prefixes, so it imposes no target-query resolution assumption.
"""
from .cache_semantics import CacheIdentityAudit
from .quality_pipeline import QualityLancePipeline


class PrefillIdentityAudit(CacheIdentityAudit):
    def _attention(self, idx):
        # CacheIdentityAudit still captures post-RoPE K and validates the actual
        # cache after every native append. Do not audit denoising/target queries.
        return lambda module, args, kwargs: None


class CacheTraceValidationPipeline(QualityLancePipeline):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cache_trace_audit = PrefillIdentityAudit(self.bagel, all_layers=True)

    def _prefill_image(self, ctx, image, image_index, session_id, settings, target_size, trace):
        self.cache_trace_audit.orders = {}
        super()._prefill_image(ctx, image, image_index, session_id, settings, target_size, trace)
        vit, vae = trace[-2:]
        a, b = vae['tokens']
        if self.cache_trace_audit.image_cache_order() != [0, b-a-1] + list(range(1, b-a-1)):
            raise ValueError('Native VAE gather differs from trace schema')
        for row in (vit, vae):
            a, b = row['tokens']
            expected = [a+1, b-1] if row['kind'] == 'vit' else [a+2, b]
            if row['spatial_tokens'] != expected or row['input_spatial_tokens'] != [a+1, b-1]:
                raise ValueError('Trace coordinate mismatch')
            if expected[1]-expected[0] != row['grid_hw'][0]*row['grid_hw'][1]:
                raise ValueError('Trace grid mismatch')
            row['cache_identity_verified'] = True

    def _forward_history(self, req, history):
        self.cache_trace_audit.reset()
        result = super()._forward_history(req, history)
        evidence = self.cache_trace_audit.evidence()
        for layer in evidence['layers']:
            if evidence['checks'].get(f'cache_append:layer{layer}', 0) == 0:
                raise ValueError('Missing real prefill cache checks')
        evidence['method'] = 'exact BF16 post-RoPE K versus actual cache append and retained prefix, all layers; no target-query or attention-magnitude audit'
        result.output['metadata']['lance_history']['prefill_identity_audit'] = evidence
        return result

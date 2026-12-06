"""Quality protocol, all-layer prefill identity verification and focus generation."""
from .cache_trace_validation import CacheTraceValidationPipeline


class FocusQualityPipeline(CacheTraceValidationPipeline):
    allow_focus_intervention = True

    def _build_intervention(self, *args, **kwargs):
        with self._measure('focus_mapping'):
            return super()._build_intervention(*args, **kwargs)

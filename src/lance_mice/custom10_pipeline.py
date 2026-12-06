"""Experiment-local official system string; shared dependencies stay untouched."""
from .custom10 import SYSTEM_SHA256, system_segments
from .omni_pipeline import LanceHistoryPipeline


class Custom10LancePipeline(LanceHistoryPipeline):
    @staticmethod
    def _segment_strings(task, modality):
        if (task, modality) != ('image_edit', 'image'):
            raise ValueError('Custom ten-set supports image editing only')
        return system_segments()

    def _forward_history(self, req, history):
        result = super()._forward_history(req, history)
        result.output['metadata']['lance_history'].update(
            system_prompt_sha256=SYSTEM_SHA256, system_segments=list(system_segments()))
        return result

"""Experiment-local numbered WEAVE history; unchanged official system text."""
from .omni_pipeline import LanceHistoryPipeline
from .quality_protocol import VERSION, SYSTEM_SHA256, segments, strings


class QualityLancePipeline(LanceHistoryPipeline):
    allow_focus_intervention = False
    def _history_segments(self, instructions):
        return segments(instructions, self._quality_numbered)

    def _segment_strings(self, task, modality):
        if (task, modality) != ('image_edit', 'image'):
            raise ValueError('Quality evaluation supports image editing only')
        return strings(self._quality_turn, self._quality_numbered)

    def _forward_history(self, req, history):
        if (history.get('intervention') is not None and not self.allow_focus_intervention) or history.get('attention_output'):
            raise ValueError('Baseline forbids intervention and attention collection')
        if self.allow_focus_intervention and (history.get('intervention') or {}).get('focus') is None:
            raise ValueError('Focus pipeline requires a resolved focus intervention')
        self._quality_numbered = history['session_id'].startswith('weave/')
        self._quality_turn = len(history['instructions'])
        result = super()._forward_history(req, history)
        result.output['metadata']['lance_history'].update(
            quality_protocol=VERSION, numbered_images=self._quality_numbered,
            system_prompt_sha256=SYSTEM_SHA256,
            system_segments=list(strings(self._quality_turn, self._quality_numbered)))
        return result

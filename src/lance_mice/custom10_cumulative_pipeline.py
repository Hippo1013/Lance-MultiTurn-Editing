"""Original image followed by all edit instructions in one bare user message."""
from .custom10_pipeline import Custom10LancePipeline
from .protocol import derive_seed
from .custom10_cumulative_segments import cumulative_segments, joined_instructions




class Custom10CumulativePipeline(Custom10LancePipeline):
    def _history_segments(self, instructions):
        return cumulative_segments(self._cumulative_instructions)

    def _target_noise_seed(self, settings, session_id, instructions, history):
        return derive_seed(settings.seed, session_id, 'noise', len(self._cumulative_instructions))

    def _forward_history(self, req, history):
        instructions = history.get('cumulative_instructions')
        if (not isinstance(instructions, list) or len(instructions) not in (1, 2, 3, 4)
                or history['instructions'] != [joined_instructions(instructions)]
                or not history.get('end_session')):
            raise ValueError('Expected original image and cumulative instruction text')
        self._cumulative_instructions = instructions
        cumulative_segments(instructions)
        self._clear_history()
        try:
            result = super()._forward_history(req, history)
            result.output['metadata']['lance_history'].update(
                turn=len(instructions), source_image_turn=0, input_image_count=1,
                input_instruction_count=len(instructions), cumulative_instructions=instructions,
                context_reset=True)
            return result
        finally:
            self._clear_history()

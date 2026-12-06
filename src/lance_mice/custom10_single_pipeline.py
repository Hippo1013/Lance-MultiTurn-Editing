"""Isolated one-image edits with RNG ordinals paired to the history reference."""
from .custom10_pipeline import Custom10LancePipeline
from .protocol import derive_seed


class Custom10SinglePipeline(Custom10LancePipeline):
    def _target_noise_seed(self, settings, session_id, instructions, history):
        return derive_seed(settings.seed, session_id, 'noise', self._single_turn)

    def _prefill_image(self, ctx, image, image_index, session_id, settings, target_size, trace):
        if image_index != 0:
            raise ValueError('Single edit must contain exactly one input image')
        # Pair the latest image's ViT/VAE RNG domain with its real chain ordinal.
        super()._prefill_image(ctx, image, self._single_turn - 1, session_id,
                              settings, target_size, trace)
        for segment in trace:
            if segment['kind'] in ('vit', 'vae'):
                segment.update(source_image_turn=self._single_turn - 1, image_index=0)

    def _forward_history(self, req, history):
        turn = history.get('single_edit_turn')
        if (type(turn) is not int or turn < 1
                or len(history['instructions']) != 1 or not history.get('end_session')):
            raise ValueError('Expected one current instruction and isolated edit boundary')
        self._single_turn = turn
        self._clear_history()
        try:
            result = super()._forward_history(req, history)
            result.output['metadata']['lance_history'].update(
                single_edit_turn=turn, source_image_turn=turn - 1,
                input_image_count=1, input_instruction_count=1, context_reset=True)
            return result
        finally:
            self._clear_history()

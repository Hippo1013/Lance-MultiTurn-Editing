"""exp1 Lance generation protocol constants (identical to exp0 quality chat-v1)."""
from __future__ import annotations

import hashlib
from dataclasses import asdict

from ..protocol import CHAT_PROTOCOL_VERSION
from ..settings import Settings

PROTOCOL = "exp1-lance-quality-chat-v1"
INTERVENTION_SCHEMA = "exp1-focus-intervention-v1"
# Official Lance image_edit system prompt, as in exp0 quality runs.
SYSTEM_PROMPT = (
    'Describe the key features of the input image (color, shape, size, '
    'texture, objects, background), then explain how the user’s text '
    'instruction should alter or modify the image. Generate a new image '
    'that meets the user’s requirements while maintaining consistency '
    'with the original input where appropriate.'
)
SYSTEM_SHA256 = "fd17d2bf186ddbfbd985af0db10314fedf49a29ef55103da23309fe51491f75b"
if hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() != SYSTEM_SHA256:
    raise RuntimeError("Official Lance system prompt changed")
SYSTEM_HEADER = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
SYSTEM_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

# exp0 quality settings: 30 steps, shift 3.5, text CFG 4 on (0.4, 1], image CFG 1,
# 768 area buckets, base seed 42. Every turn recomputes its full history
# (workers interleave sessions); exp0 verified this equals prefix caching.
SETTINGS = Settings(cache_mode="none", history_protocol=CHAT_PROTOCOL_VERSION,
                    attention_format="target-token-region-stats-v2")


def settings_dict():
    return asdict(SETTINGS)

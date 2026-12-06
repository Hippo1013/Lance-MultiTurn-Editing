"""Single-source, full-history protocol for the frozen quality evaluation set."""
from .protocol import CHAT_PROTOCOL_VERSION, Segment, history_segments
from .custom10 import SYSTEM_PROMPT, SYSTEM_SHA256, system_segments

VERSION = 'quality-chat-v1'


def segments(instructions, numbered=False):
    original = history_segments(instructions, version=CHAT_PROTOCOL_VERSION)
    if not numbered:
        return original
    result = []
    for segment in original:
        if segment.kind == 'image':
            result.append(Segment('text', 'image_label', segment.turn,
                                  f'Image #{segment.image_index + 1}:\n'))
        result.append(segment)
    return result


def strings(turn, numbered=False):
    header, suffix = system_segments()
    return header, suffix + (f'Image #{turn + 1}:\n' if numbered else '')

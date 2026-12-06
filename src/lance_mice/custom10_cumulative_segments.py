"""CPU-only original-image cumulative text layout."""
from .protocol import Segment


def joined_instructions(instructions):
    return ''.join(s.text for s in cumulative_segments(instructions) if s.kind == 'text')


def cumulative_segments(instructions):
    if not instructions or any(not isinstance(s, str) or not s.strip() for s in instructions):
        raise ValueError('Expected nonempty cumulative instructions')
    result = [Segment('image', 'image', 0, image_index=0)]
    for turn, text in enumerate(instructions, 1):
        result += [Segment('text', 'label', turn, ''),
                   Segment('text', 'current' if turn == len(instructions) else 'history', turn, text.removesuffix('。') if turn < len(instructions) else text)]
        if turn < len(instructions):
            result.append(Segment('text', 'separator', turn, '；'))
    return result


"""Strict VLM focus contract and deterministic source-to-cache mapping.

All boxes use the displayed, uncropped input image, normalized to 0..1000.
Text offsets are Python character offsets in the untouched instruction body.
No Torch or VLM tokenizer is needed here.
"""
from __future__ import annotations

import math
import os
import re
import numpy as np

VERSION = 'quality-focus-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value, prefix, maximum, minimum):
    require(isinstance(value, str) and re.fullmatch(prefix + r'(0|[1-9][0-9]*)', value),
            f'Invalid {prefix} identifier: {value!r}')
    index = int(value[1:])
    require(minimum <= index <= maximum, f'Unavailable history identifier: {value}')
    return index


def resolve_focus(value, instructions):
    """Validate the model's JSON; resolve exact quotations without fuzzy repair."""
    if os.environ.get('LANCE_FOCUS_SELECTION_POLICY') == 'compatible':
        from .focus_compatible import resolve_compatible_focus
        return resolve_compatible_focus(value, instructions)[0]
    require(isinstance(value, dict) and set(value) == {'images', 'texts'}, 'Expected images/texts object')
    n = len(instructions)
    require(n > 0, 'Empty instruction history')
    require(isinstance(value['images'], list) and len(value['images']) <= n, 'Images must belong to the supplied history')
    require(isinstance(value['texts'], list) and 1 <= len(value['texts']) <= 2, 'One or two instructions required')
    images, texts, seen = [], [], set()
    for item in value['images']:
        require(isinstance(item, dict) and set(item) == {'image_id', 'boxes', 'reason'}, 'Invalid image fields')
        index = identifier(item['image_id'], 'I', n-1, 0)
        require(index not in seen, 'Duplicate image ID')
        seen.add(index)
        require(isinstance(item['reason'], str) and item['reason'].strip(), 'Image reason required')
        require(isinstance(item['boxes'], list) and item['boxes'], 'Nonempty boxes required per image')
        boxes = []
        for box in item['boxes']:
            require(isinstance(box, list) and len(box) == 4 and all(
                type(x) in (int, float) and math.isfinite(x) for x in box), 'Invalid box coordinates')
            x0, y0, x1, y1 = box
            require(0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000, 'Box outside 0..1000 or empty')
            boxes.append(list(box))
        images.append(dict(image_id=item['image_id'], boxes=boxes, reason=item['reason']))
    require(not images or n-1 in seen, 'Image selections must include the latest image')
    seen = set()
    for item in value['texts']:
        require(isinstance(item, dict) and set(item) == {'instruction_id', 'spans'}, 'Invalid text fields')
        turn = identifier(item['instruction_id'], 'T', n, 1)
        require(turn not in seen, 'Duplicate instruction ID')
        seen.add(turn)
        require(isinstance(item['spans'], list) and 1 <= len(item['spans']) <= 3, 'One to three spans per instruction')
        spans = []
        for span in item['spans']:
            require(isinstance(span, dict) and set(span) == {'quote', 'occurrence'}, 'Invalid span fields')
            quote, occurrence = span['quote'], span['occurrence']
            require(isinstance(quote, str) and quote.strip() and type(occurrence) is int and occurrence >= 1,
                    'Nonempty quotation and one-based occurrence required')
            start = -1
            for _ in range(occurrence):
                start = instructions[turn-1].find(quote, start+1)
                require(start >= 0, f'Exact quotation absent: T{turn} {quote!r} occurrence {occurrence}')
            spans.append(dict(quote=quote, occurrence=occurrence, start=start, end=start+len(quote)))
        texts.append(dict(instruction_id=item['instruction_id'], spans=spans))
    require(n in seen, 'Current instruction must be selected')
    return dict(version=VERSION, images=images, texts=texts)


def box_patches(box, row):
    """Map source box through the actual two-stage crop/resize into patch IDs."""
    sw, sh = row['source_size']
    geometry = row['geometry']
    l, t, r, b = geometry['source_crop_box']
    rw, rh = geometry['resized_size']
    pl, pt, pr, pb = geometry['post_resize_crop_box']
    ew, eh = geometry['encoded_size']
    gh, gw = row['grid_hw']
    require(r > l and b > t and ew == pr-pl and eh == pb-pt and gh > 0 and gw > 0,
            'Invalid image transform geometry')
    x0, y0, x1, y1 = (box[0]*sw/1000, box[1]*sh/1000, box[2]*sw/1000, box[3]*sh/1000)
    encoded = [max(0., (max(x0, l)-l)*rw/(r-l)-pl),
               max(0., (max(y0, t)-t)*rh/(b-t)-pt),
               min(float(ew), (min(x1, r)-l)*rw/(r-l)-pl),
               min(float(eh), (min(y1, b)-t)*rh/(b-t)-pt)]
    a, c, z, d = encoded
    if a >= z or c >= d:
        return [], dict(encoded_box=encoded, fallback=False, unavailable=True)
    xs, ys = (np.arange(gw)+.5)*ew/gw, (np.arange(gh)+.5)*eh/gh
    mask = ((ys[:, None] >= c) & (ys[:, None] < d) & (xs[None, :] >= a) & (xs[None, :] < z))
    positions = np.flatnonzero(mask).tolist()
    fallback = not positions
    if fallback:
        xx, yy = np.arange(gw)*ew/gw, np.arange(gh)*eh/gh
        overlap = (np.maximum(0., np.minimum(yy+eh/gh, d)-np.maximum(yy, c))[:, None]
                   * np.maximum(0., np.minimum(xx+ew/gw, z)-np.maximum(xx, a))[None, :])
        require(float(overlap.max()) > 0, 'Nonempty encoded box has no intersecting patch')
        positions = [int(overlap.argmax())]
    return positions, dict(encoded_box=encoded, fallback=fallback, unavailable=False)


def focus_keys(trace, focus):
    """Resolve against the live positive-branch trace, never a baseline KV trace."""
    require(focus.get('version') == VERSION, 'Unknown resolved focus version')
    instructions = {row['turn']: row for row in trace if row.get('role') in {'current', 'history'}}
    require(sorted(instructions) == list(range(1, len(instructions)+1)), 'Incomplete instruction trace')
    raw = dict(images=focus['images'], texts=[dict(instruction_id=x['instruction_id'],
               spans=[dict(quote=s['quote'], occurrence=s['occurrence']) for s in x['spans']]) for x in focus['texts']])
    expected = resolve_focus(raw, [instructions[i]['text'] for i in sorted(instructions)])
    require(focus == expected, 'Resolved character ranges or focus identity changed')
    keys, counts, details = set(), {}, []
    for item in focus['texts']:
        row = instructions[int(item['instruction_id'][1:])]
        lo, hi = row['tokens']
        require(len(row['offsets']) == hi-lo == len(row['token_ids']), 'Text tokenizer offsets mismatch')
        positions = {lo+i for i, (a, b) in enumerate(row['offsets']) for span in item['spans']
                     if b > a and a < span['end'] and b > span['start']}
        require(positions, 'Empty selected text tokens')
        keys.update(positions)
        counts[item['instruction_id']] = len(positions)
        details.append(dict(id=item['instruction_id'], keys=sorted(positions), spans=item['spans']))
    for item in focus['images']:
        index = int(item['image_id'][1:])
        for kind in ('vit', 'vae'):
            rows = [r for r in trace if r['kind'] == kind and r['image_index'] == index]
            require(len(rows) == 1, 'Image modality absent or duplicated')
            row = rows[0]
            a, b = row['tokens']; lo, hi = row['spatial_tokens']
            require(row.get('cache_identity_verified') and [lo, hi] == ([a+1, b-1] if kind == 'vit' else [a+2, b]),
                    'Unverified or incorrect image cache order')
            require(hi-lo == math.prod(row['grid_hw']), 'Image grid does not match spatial cache range')
            positions, boxes = set(), []
            for box in item['boxes']:
                patches, evidence = box_patches(box, row)
                positions.update(lo+p for p in patches)
                boxes.append(dict(source_box=box, **evidence))
            require(not positions.intersection(row['marker_key_positions']), 'Selected image marker')
            keys.update(positions)
            name = item['image_id']+'_'+kind
            counts[name] = len(positions)
            details.append(dict(id=name, keys=sorted(positions), boxes=boxes, geometry=row['geometry']))
    require(keys, 'No keys selected')
    return np.array(sorted(keys), dtype=np.int64), counts, details

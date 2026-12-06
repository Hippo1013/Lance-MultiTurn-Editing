"""Resolve usable first-response selections without prompt-compliance gates."""
import math
import re

POLICY = 'valid-history-regions-and-exact-quotes-v1'


def resolve_compatible_focus(value, instructions):
    if not isinstance(value, dict):
        raise ValueError('Selection is not a JSON object')
    n = len(instructions)
    images, texts, warnings = {}, {}, []
    for item in value.get('images', []):
        if not isinstance(item, dict):
            warnings.append('Ignored a non-object image selection'); continue
        name = item.get('image_id', '')
        if not isinstance(name, str) or not re.fullmatch(r'I(0|[1-9][0-9]*)', name) or int(name[1:]) >= n:
            warnings.append('Ignored unavailable image ID: ' + str(name)); continue
        boxes = []
        for box in item.get('boxes', []):
            if (isinstance(box, list) and len(box) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in box)
                    and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
                if box not in boxes: boxes.append(list(box))
            else: warnings.append('Ignored an unmappable box for ' + name)
        if not boxes: continue
        if name in images:
            warnings.append('Merged repeated image ID: ' + name)
            for box in boxes:
                if box not in images[name]['boxes']: images[name]['boxes'].append(box)
        else:
            images[name] = dict(image_id=name, boxes=boxes, reason=str(item.get('reason', '')))
    if images and 'I' + str(n - 1) not in images:
        warnings.append('Accepted valid historical selection without latest image')
    for item in value.get('texts', []):
        if not isinstance(item, dict):
            warnings.append('Ignored a non-object text selection'); continue
        name = item.get('instruction_id', '')
        if not isinstance(name, str) or not re.fullmatch(r'T[1-9][0-9]*', name) or int(name[1:]) > n:
            warnings.append('Ignored unavailable instruction ID: ' + str(name)); continue
        spans = []
        for span in item.get('spans', []):
            if not isinstance(span, dict): continue
            quote, occurrence = span.get('quote'), span.get('occurrence', 1)
            if not isinstance(quote, str) or not quote.strip() or type(occurrence) is not int or occurrence < 1:
                warnings.append('Ignored an invalid quotation for ' + name); continue
            start = -1
            for _ in range(occurrence):
                start = instructions[int(name[1:]) - 1].find(quote, start + 1)
                if start < 0: break
            if start < 0:
                warnings.append('Ignored a quotation absent from original instruction: ' + name); continue
            resolved = dict(quote=quote, occurrence=occurrence, start=start, end=start + len(quote))
            if resolved not in spans: spans.append(resolved)
        if not spans: continue
        if name in texts:
            warnings.append('Merged repeated instruction ID: ' + name)
            for span in spans:
                if span not in texts[name]['spans']: texts[name]['spans'].append(span)
        else: texts[name] = dict(instruction_id=name, spans=spans)
    if not images and not texts:
        raise ValueError('First response has no usable image region or exact quotation')
    return dict(version='quality-focus-v1', images=list(images.values()), texts=list(texts.values())), warnings

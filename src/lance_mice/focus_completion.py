"""Audited, request-bound first-answer repairs for the authorized alpha5 completion."""
import copy
import hashlib
import json
import re
from pathlib import Path

from .focus import require, resolve_focus
from .focus_json import decode_focus_json
from .protocol import digest

POLICY = 'authorized-focus-completion-20261031-v1'


def format_value(content):
    """Only unambiguous syntax/representation repairs; never choose new content."""
    text = content.strip()
    operations = []
    if text.startswith('```json\n') and text.endswith('\n```'):
        text = text[8:-4]
        operations.append('remove_markdown_json_fence')
    # A missing quote/colon in an otherwise numeric occurrence field.
    text, count = re.subn(r'"occurrence\s+(\d+)(?=\s*})', r'"occurrence":\1', text)
    if count:
        operations.append('restore_occurrence_key_punctuation')
    # An image reason accidentally placed inside the boxes array. Move only
    # container delimiters; preserve every coordinate and the reason string.
    pattern = r'("boxes"\s*:\s*\[\s*\[[^\[\]]+\])\s*,\s*("reason"\s*:\s*"(?:[^"\\]|\\.)*")\s*\]'
    text, count = re.subn(pattern, r'\1],\2', text)
    if count:
        operations.append('move_reason_out_of_boxes_array')
    value, eof = decode_focus_json(text)
    if eof:
        operations.append('append_missing_container_closers')
    merged = {}
    images = []
    for item in value['images']:
        key = item['image_id']
        if key in merged:
            existing = merged[key]
            for box in item['boxes']:
                if box not in existing['boxes']:
                    existing['boxes'].append(box)
            existing['reason'] += '；' + item['reason']
            operations.append('merge_duplicate_image_entries_preserve_box_union')
        else:
            merged[key] = copy.deepcopy(item)
            images.append(merged[key])
    value['images'] = images
    return value, operations


def read_answer(raw, directory, instructions):
    """Return parsed value, old EOF repair, and explicit completion provenance."""
    directory = Path(directory)
    sidecar = directory/'authorized-repair.json'
    if sidecar.exists():
        note = json.loads(sidecar.read_text())
        require(note['identity'] == digest({k:v for k,v in note.items() if k != 'identity'}), 'Repair receipt changed')
        require(note['policy'] == POLICY and note['request_fingerprint'] == raw['fingerprint'], 'Repair request changed')
        require(note['raw_response_sha256'] == hashlib.sha256((directory/'response.json').read_bytes()).hexdigest(),
                'First response changed after repair')
        require(note['image_hashes'] == raw['request']['image_hashes']
                and raw['request']['instructions'] == list(instructions), 'Repair history changed')
        resolve_focus(note['parsed'], instructions)
        return note['parsed'], None, dict(policy=POLICY, identity=note['identity'],
            sidecar_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest(), operations=note['operations'])
    choice = raw['response']['choices'][0]
    require(choice['finish_reason'] == 'stop', 'Incomplete first response requires explicit completion')
    parsed, repair = decode_focus_json(choice['message']['content'])
    return parsed, repair, None

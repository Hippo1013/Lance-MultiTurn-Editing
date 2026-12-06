"""Lossless EOF container completion; never invent fields, values or strings."""
import hashlib
import json

POLICY='append-missing-container-closers-v1'


def decode_focus_json(content):
    try:return json.loads(content),None
    except json.JSONDecodeError as original:
        stack=[];quoted=False;escaped=False
        for char in content:
            if quoted:
                if escaped:escaped=False
                elif char=='\\':escaped=True
                elif char=='"':quoted=False
            elif char=='"':quoted=True
            elif char in '{[':stack.append('}' if char=='{' else ']')
            elif char in '}]':
                if not stack or char!=stack.pop():raise original
        if quoted or escaped or not stack:raise original
        suffix=''.join(reversed(stack))
        try:parsed=json.loads(content+suffix)
        except json.JSONDecodeError:raise original
        return parsed,dict(policy=POLICY,appended_suffix=suffix,
            original_content_sha256=hashlib.sha256(content.encode()).hexdigest(),
            completed_content_sha256=hashlib.sha256((content+suffix).encode()).hexdigest())

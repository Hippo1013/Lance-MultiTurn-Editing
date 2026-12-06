"""Explicit, evidence-preserving comparison policy; strict without user approval."""
import re


def prompt_text(call):
    parts=[]
    for m in call['messages']:
        content=m['content']
        if isinstance(content,str):parts.append(content)
        else:parts.extend(x['text'] for x in content if x['type']=='text')
    return '\n'.join(parts)


def binary_format_equivalent(reference,observed):
    """Only explicit binary prompts and standalone YES/NO plus terminal punctuation."""
    if not re.search(r'\b(answer|respond)\b[\s\S]*\byes\b[\s\S]*\bno\b',prompt_text(reference),re.I):return False
    def answer(text):
        match=re.fullmatch(r'\s*(yes|no)\s*[.!?。！？]*\s*',text,re.I)
        return match.group(1).lower() if match else None
    expected=answer(reference['response']);actual=answer(observed['response'])
    return expected is not None and expected==actual


def difference_kind(reference,observed):
    if reference['prompt_token_ids']!=observed['prompt_token_ids']:return 'prompt_tokens'
    if reference['output_token_ids']==observed['output_token_ids'] and reference['response']==observed['response']:return 'exact'
    if binary_format_equivalent(reference,observed):return 'binary_format_only'
    return 'other_response_difference'


def acceptance_policy(root):
    from .common import read,sha
    path=root/'acceptance_policy.json'
    if not path.exists():return {'mode':'strict'}
    policy=read(path)
    if policy['mode']!='binary_format_only' or policy['manifest_sha256']!=sha(root/'manifest.json'):
        raise RuntimeError('Unrecognized or unbound acceptance policy')
    return dict(policy,sha256=sha(path))


def permitted(reference,observed,policy):
    return (policy.get('mode')=='binary_format_only'
        and difference_kind(reference,observed)=='binary_format_only')

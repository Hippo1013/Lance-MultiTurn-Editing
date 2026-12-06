"""Positive-branch target-query logit interventions, with bounded FP32 workspace.

Coordinates in the public configuration are all one-based. The native result is
retained outside the selection; selected queries use explicit full-key softmax.
Alpha=1 normally bypasses recomputation. recompute_noop=True supplies a matched
kernel control for measuring native BF16 versus FP32 recomputation differences.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .attention_regions_v2 import region_layout

VERSION = 'positive-target-logit-bias-v1'


@dataclass(frozen=True)
class InterventionConfig:
    objects: tuple[str, ...] = ()
    alpha: float = 2.0
    steps: tuple[int, ...] | None = None
    layers: tuple[int, ...] | None = None
    heads: tuple[int, ...] | None = None
    layer_heads: tuple[tuple[int, int], ...] | None = None
    query_chunk: int = 64
    recompute_noop: bool = False
    focus: dict | None = None

    @classmethod
    def parse(cls, value):
        value = dict(value)
        for key in ('objects', 'steps', 'layers', 'heads'):
            if value.get(key) is not None:
                value[key] = tuple(value[key])
        if value.get('layer_heads') is not None:
            value['layer_heads'] = tuple(tuple(x) for x in value['layer_heads'])
        return cls(**value)

    def __post_init__(self):
        if bool(self.objects) == (self.focus is not None) or len(set(self.objects)) != len(self.objects):
            raise ValueError('Select either distinct objects or a resolved focus plan')
        if any(not isinstance(x, str) or len(x) < 2 or x[0] not in 'TI'
               or not x[1:].isdigit() or (x[0] == 'T' and int(x[1:]) < 1)
               or x != x[0] + str(int(x[1:])) for x in self.objects):
            raise ValueError('Objects must be canonical T1..., I0... identifiers')
        if isinstance(self.alpha, bool) or not math.isfinite(self.alpha) or self.alpha < 1:
            raise ValueError('Finite alpha >= 1 required')
        if type(self.query_chunk) is not int or not 1 <= self.query_chunk <= 256:
            raise ValueError('query_chunk must be in 1..256')
        if type(self.recompute_noop) is not bool or (self.recompute_noop and self.alpha != 1):
            raise ValueError('recompute_noop is only valid for alpha=1')
        for name in ('steps', 'layers', 'heads'):
            values = getattr(self, name)
            if values is not None and (not values or len(set(values)) != len(values)
                    or any(type(x) is not int or x < 1 for x in values)):
                raise ValueError(f'Invalid one-based {name}')
        if self.layer_heads is not None:
            if (not self.layer_heads or len(set(self.layer_heads)) != len(self.layer_heads)
                    or any(len(x) != 2 or any(type(y) is not int or y < 1 for y in x)
                           for x in self.layer_heads)):
                raise ValueError('Invalid one-based layer_heads')

    def selection(self, steps, layers, heads):
        for name, maximum in [('steps', steps), ('layers', layers), ('heads', heads)]:
            if any(x > maximum for x in (getattr(self, name) or ())):
                raise ValueError(f'{name} outside model bounds')
        if any(l > layers or h > heads for l, h in (self.layer_heads or ())):
            raise ValueError('layer_heads outside model bounds')
        result = {}
        for layer in (self.layers or range(1, layers + 1)):
            selected = [h for h in (self.heads or range(1, heads + 1))
                        if self.layer_heads is None or (layer, h) in self.layer_heads]
            if selected:
                result[layer] = sorted(selected)
        if not result:
            raise ValueError('Empty intersection of layer and head selections')
        return sorted(self.steps or range(1, steps + 1)), result


def object_keys(layout, objects):
    """Reuse corrected spatial-only image groups and instruction-body groups."""
    keys, counts = [], {}
    for obj in objects:
        names = [obj] if obj.startswith('T') else [obj + '_vit', obj + '_vae']
        if any(name not in layout['names'] for name in names):
            raise ValueError(f'Object absent from this history: {obj}')
        pos = np.flatnonzero(np.isin(layout['labels'], [layout['names'].index(n) for n in names]))
        if not len(pos):
            raise ValueError(f'Empty object: {obj}')
        counts[obj] = int(len(pos))
        keys.extend(pos.tolist())
    return np.array(sorted(set(keys)), dtype=np.int64), counts


def biased_attention(q, k, v, target_keys, alpha, chunk=64):
    """[heads, queries/keys, dim], FP32 full-key softmax and Value product.

    Statistics compare pre/post on the SAME Q/K, not across different trajectories.
    Returns per-head [pre mass, post mass, formula error, normalization error].
    """
    import torch
    outputs, stats = [], []
    with torch.autocast(q.device.type, enabled=False):
        k, v = k.float(), v.float()
        bias = torch.zeros(k.shape[1], device=q.device, dtype=torch.float32)
        bias[target_keys] = math.log(alpha)
        for start in range(0, q.shape[1], chunk):
            logits = q[:, start:start+chunk].float() @ k.transpose(-1, -2) * q.shape[-1] ** -.5
            before = logits.softmax(-1)[..., target_keys].sum(-1)
            probs = (logits + bias).softmax(-1)
            after = probs[..., target_keys].sum(-1)
            expected = alpha * before / (1 + (alpha - 1) * before)
            stats.append(torch.stack((before.sum(-1), after.sum(-1),
                                     (after - expected).abs().amax(-1),
                                     (probs.sum(-1) - 1).abs().amax(-1)), -1))
            outputs.append(probs @ v)
        rows = torch.stack(stats)
        result = torch.stack((rows[..., 0].sum(0) / q.shape[1], rows[..., 1].sum(0) / q.shape[1],
                              rows[..., 2].amax(0), rows[..., 3].amax(0)), -1)
    return torch.cat(outputs, 1).to(q.dtype), result


class AttentionIntervention:
    def __init__(self, bagel, trace, context_tokens, marker_tokens, target_tokens, steps, config):
        self.config = InterventionConfig.parse(config)
        self.bagel, self.steps = bagel, steps
        self.marker_tokens, self.target_tokens = marker_tokens, target_tokens
        self.layout = region_layout(trace, context_tokens, marker_tokens, target_tokens)
        self.focus_mapping = None
        if self.config.focus is not None:
            from .focus import focus_keys
            self.keys, self.object_counts, self.focus_mapping = focus_keys(trace, self.config.focus)
        else:
            self.keys, self.object_counts = object_keys(self.layout, self.config.objects)
        self.layers = sorted((m.layer_idx, m.attn_noncausal_local) for m in bagel.modules()
                             if hasattr(m, '_forward_gen') and hasattr(m, 'attn_noncausal_local'))
        if [i for i, _ in self.layers] != list(range(bagel.config.llm_config.num_hidden_layers)):
            raise ValueError('Unexpected layer inventory')
        self.selected_steps, self.selected_heads = self.config.selection(
            steps, len(self.layers), bagel.config.llm_config.num_attention_heads)
        self.step, self.handles, self.rows, self.visited = 0, [], [], set()

    def __enter__(self):
        self.original_forward = self.bagel.forward
        def forward(*args, **kwargs):
            if args:
                raise ValueError('Keyword denoising interface required')
            self.step += 1
            return self.original_forward(**kwargs)
        self.bagel.forward = forward
        for index, module in self.layers:
            self.handles.append(module.register_forward_hook(self._hook(index + 1), with_kwargs=True))
        return self

    def _hook(self, layer):
        def hook(module, args, kwargs, output):
            import torch
            coordinate = (self.step, layer)
            if coordinate in self.visited or not 1 <= self.step <= self.steps:
                raise ValueError('Duplicate or out-of-range denoising call')
            self.visited.add(coordinate)
            if self.step not in self.selected_steps or layer not in self.selected_heads:
                return output
            q, k, v = args[:3]
            if (q.ndim != 4 or output.shape != q.shape or k.shape != v.shape
                    or q.shape[1] != self.marker_tokens + self.target_tokens
                    or k.shape[1] != len(self.layout['labels']) or q.shape[2] % k.shape[2]):
                raise ValueError('Unsupported attention layout')
            metadata = args[3] if len(args) > 3 else kwargs.get('attn_metadata')
            mask = getattr(metadata, 'attn_mask', None)
            if mask is not None:
                mask = mask[0]
                if not bool(mask.all() if mask.dtype == torch.bool else (mask == 0).all()):
                    raise ValueError('Positive branch contains masked keys; unsupported')
            heads = torch.tensor(self.selected_heads[layer], device=q.device) - 1
            if self.config.alpha == 1 and not self.config.recompute_noop:
                self.rows.append({'step': self.step, 'layer': layer, 'heads': (heads + 1).tolist(), 'bypassed': True})
                return output
            kvheads = heads // (q.shape[2] // k.shape[2])
            qq = q[0, self.marker_tokens:].index_select(1, heads).transpose(0, 1)
            kk = k[0].index_select(1, kvheads).transpose(0, 1)
            vv = v[0].index_select(1, kvheads).transpose(0, 1)
            changed, stats = biased_attention(qq, kk, vv, torch.as_tensor(self.keys, device=q.device),
                                              self.config.alpha, self.config.query_chunk)
            if not bool(torch.isfinite(changed).all()) or not bool(torch.isfinite(stats).all()):
                raise ValueError('Nonfinite intervention output')
            if float(stats[:, 2:].max()) > 5e-6 or bool((stats[:, 1] + 2e-6 < stats[:, 0]).any()):
                raise ValueError('Full-key normalization or target mass formula failed')
            result = output.clone()
            result[0, self.marker_tokens:, heads, :] = changed.transpose(0, 1)
            # Exact tensor checks on every executed position, including CFG negatives.
            others = [h for h in range(q.shape[2]) if h not in (heads.tolist())]
            if (not torch.equal(result[1:], output[1:])
                    or not torch.equal(result[0, :self.marker_tokens], output[0, :self.marker_tokens])
                    or (others and not torch.equal(result[0, self.marker_tokens:, others], output[0, self.marker_tokens:, others]))):
                raise ValueError('Intervention leaked outside selected queries/heads/branch')
            self.rows.append({'step': self.step, 'layer': layer, 'heads': (heads + 1).tolist(),
                              'stats': stats.cpu().tolist(),
                              'output_delta_max': float((changed - output[0, self.marker_tokens:].index_select(1, heads).transpose(0, 1)).abs().max())})
            return result
        return hook

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.bagel.forward = self.original_forward

    def evidence(self):
        expected = {(s, l) for s in self.selected_steps for l in self.selected_heads}
        if self.step != self.steps or len(self.visited) != self.steps * len(self.layers):
            raise ValueError('Missing step/layer coverage')
        if {(r['step'], r['layer']) for r in self.rows} != expected:
            raise ValueError('Intervention selector coverage mismatch')
        evidence = {'version': VERSION, 'config': asdict(self.config), 'branch': 'positive',
                'key_positions': self.keys.tolist(), 'object_token_counts': self.object_counts,
                'target_query_count': self.target_tokens, 'visited_positions': len(self.visited),
                'selected_positions': len(expected), 'rows': self.rows,
                'unselected_output_exact': True, 'status': 'passed'}
        if self.focus_mapping is not None:
            # Keep scalar summaries, not per-step attention arrays, for focus runs.
            stats = [s for row in self.rows for s in row.get('stats', [])]
            evidence['summary'] = (dict(mean_pre_mass=float(np.mean([s[0] for s in stats])),
                mean_post_mass=float(np.mean([s[1] for s in stats])),
                max_formula_error=max(s[2] for s in stats), max_normalization_error=max(s[3] for s in stats),
                max_output_delta=max(r.get('output_delta_max', 0.) for r in self.rows)) if stats else {'bypassed': True})
            evidence['focus_mapping'] = self.focus_mapping
            evidence.pop('rows')
        return evidence

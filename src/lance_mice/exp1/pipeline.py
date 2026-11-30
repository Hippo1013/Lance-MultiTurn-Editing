# SPDX-License-Identifier: Apache-2.0
"""exp1 Lance pipeline: exp0 quality history protocol plus a fast logit-bias intervention.

Generation input is exactly the exp0 quality protocol for non-WEAVE sessions:
official image_edit system, chat-v1 user/assistant interleaving, every image as
ViT and VAE tokens, text-CFG reference without the current instruction.

Intervention (exp0 definition): on the positive branch only, for every target
spatial query, all 36 layers, all heads and all denoising steps, add ln(alpha)
to the logits of the selected keys and softmax over all keys. exp0 recomputed
this in FP32 chunks (~0.08 s per layer-step on A100). Here the positive-branch
target rows are recomputed with one BF16 SDPA call carrying an additive key bias
(~0.0025 s), and each turn compares two layer-steps against an FP32 reference.
"""
from __future__ import annotations

import copy
import inspect
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from PIL import Image
from vllm_omni.diffusion.data import DiffusionOutput

from ..images import bucket_size, image_hash
from ..omni_pipeline import LanceHistoryPipeline, clone_context
from ..protocol import CHAT_PROTOCOL_VERSION, derive_seed, history_segments, prefix_length
from ..settings import Settings
from .mapping import select_keys
from .protocol import INTERVENTION_SCHEMA, PROTOCOL, SYSTEM_HEADER, SYSTEM_SHA256, SYSTEM_SUFFIX

VERSION = "exp1-positive-logit-bias-sdpa-v1"
CHECK_QUERIES = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Exp1LancePipeline(LanceHistoryPipeline):
    """Baseline and intervention turns share this class; only the payload differs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        layers = sorted((m.layer_idx, m) for m in self.bagel.modules()
                        if hasattr(m, "_forward_gen") and hasattr(m, "attn_noncausal_local"))
        self._capture = None
        # Record the native VAE gather order during prefill on the first and
        # last layer; denoising calls pass straight through.
        for idx, module in (layers[0], layers[-1]):
            original = module._forward_gen
            signature = inspect.signature(original)

            def wrapped(*args, _idx=idx, _original=original, _sig=signature, **kwargs):
                if self._capture is not None:
                    bound = _sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    p = bound.arguments
                    if p["update_past_key_values"]:
                        order = torch.cat([p["packed_text_indexes"], p["packed_vae_token_indexes"]])
                        self._capture[_idx] = order.cpu().tolist()
                return _original(*args, **kwargs)
            module._forward_gen = wrapped

    def _segment_strings(self, task, modality):
        require((task, modality) == ("image_edit", "image"), "exp1 supports image editing only")
        return SYSTEM_HEADER, SYSTEM_SUFFIX

    def _history_segments(self, instructions):
        return history_segments(instructions, version=CHAT_PROTOCOL_VERSION)

    def _prefill_image(self, ctx, image, image_index, session_id, settings, target_size, trace):
        self._capture = {}
        try:
            super()._prefill_image(ctx, image, image_index, session_id, settings, target_size, trace)
            orders = list(self._capture.values())
        finally:
            self._capture = None
        vit, vae = trace[-2:]
        a, b = vae["tokens"]
        expected = [0, b - a - 1] + list(range(1, b - a - 1))
        require(len(orders) == 2 and all(order == expected for order in orders),
                "Native VAE cache order differs from the trace schema")
        # Cache-order layout (exp0 image-cache-layout-v2): generation attention
        # gathers the two VAE markers before the VAE patches.
        a, b = vit["tokens"]
        vit.update(spatial_tokens=[a + 1, b - 1], marker_key_positions=[a, b - 1],
                   cache_order="input-order", image_trace_schema="image-cache-layout-v2")
        a, b = vae["tokens"]
        vae.update(spatial_tokens=[a + 2, b], input_spatial_tokens=[a + 1, b - 1], marker_key_positions=[a, a + 1],
                   cache_order="text-markers-then-spatial", image_trace_schema="image-cache-layout-v2")
        for row in (vit, vae):
            lo, hi = row["spatial_tokens"]
            require(hi - lo == math.prod(row["grid_hw"]), "Image grid differs from the cache layout")
            row["cache_identity_verified"] = True

    def _forward_history(self, req, history):
        """exp0 quality forward with cache_mode=none; intervention optional."""
        require(not history.get("attention_output"), "exp1 does not record attention")
        config = history.get("intervention")
        require(config is None or config.get("schema") == INTERVENTION_SCHEMA, "Unknown exp1 intervention payload")
        settings = Settings(**{**history["settings"], "cfg_interval": tuple(history["settings"]["cfg_interval"])})
        require(history.get("protocol") == settings.history_protocol == CHAT_PROTOCOL_VERSION
                and settings.cache_mode == "none", "exp1 uses chat-v1 without cross-request caches")
        self._history_protocol = settings.history_protocol
        instructions, session_id = history["instructions"], history["session_id"]
        images = (req.prompts[0].get("multi_modal_data") or {}).get("image")
        require(isinstance(images, list) and len(images) == len(instructions)
                and all(isinstance(im, Image.Image) for im in images), "Need one decoded image per instruction")
        segments = self._history_segments(instructions)
        image_hashes = [image_hash(im) for im in images]
        require(image_hashes == history["image_hashes"], "Image content changed in request transport")
        seed = derive_seed(settings.seed, session_id, "noise", len(instructions))
        require(req.sampling_params.seed == seed and req.sampling_params.num_inference_steps == settings.steps,
                "Sampling parameters disagree with history settings")
        self._clear_history()
        self._audit = False
        self._times, self._counts = {}, {"vit_encodes": 0, "vae_encodes": 0}
        torch.cuda.reset_peak_memory_stats(self.device)
        target_size = bucket_size(*images[0].size, settings.resolution)
        w, h = target_size
        require((h // 16 - 1) * self.bagel.max_latent_size + w // 16 - 1 < self.bagel.max_latent_size ** 2,
                f"Target bucket exceeds learned positional table: {target_size}")
        boundary = prefix_length(segments)
        with self._measure("prefill_total"):
            ctx, trace = self._new_gen_context(), []
            self._raw_text_prefill(ctx, SYSTEM_HEADER)
            for segment in segments[:boundary]:
                if segment.kind == "image":
                    self._prefill_image(ctx, images[segment.image_index], segment.image_index,
                                        session_id, settings, target_size, trace)
                else:
                    self._text(ctx, segment, trace)
            gen = clone_context(ctx)
            neg = clone_context(ctx) if settings.cfg_text_scale > 1 else None
            gen_trace = copy.deepcopy(trace)
            neg_trace = copy.deepcopy(trace) if neg is not None else []
            for segment in segments[boundary:]:
                self._text(gen, segment, gen_trace)
                if neg is not None and segment.role != "current":
                    self._text(neg, segment, neg_trace)
            self._raw_text_prefill(gen, SYSTEM_SUFFIX)
            if neg is not None:
                self._raw_text_prefill(neg, SYSTEM_SUFFIX)
        shape = (h, w)
        gen_input = self._to_device(self.bagel.prepare_vae_latent(
            curr_kvlens=gen["kv_lens"], curr_rope=[ctx["latest_vae_rope"]],
            image_sizes=[shape], new_token_ids=self.new_token_ids))
        neg_input = self._to_device(self.bagel.prepare_vae_latent_cfg(
            curr_kvlens=(neg or gen)["kv_lens"], curr_rope=[ctx["latest_vae_rope"]], image_sizes=[shape]))
        self._regen_init_noise_on_device(gen_input, seed)
        for key in ("key_values_lens", "packed_indexes", "packed_key_value_indexes"):
            gen_input.pop(key, None)
        intervention = None
        if config is not None:
            with self._measure("focus_mapping"):
                intervention = BiasedIntervention(
                    self.bagel, gen_trace, gen["kv_lens"][0], int(gen_input["packed_text_ids"].numel()),
                    int(gen_input["packed_init_noises"].shape[0]), settings.steps, config)
        with self._measure("denoise"), torch.autocast(**self._autocast_kwargs()), (intervention or nullcontext()):
            latents, *_ = self.bagel.generate_image(
                past_key_values=gen["past_key_values"],
                cfg_text_past_key_values=(neg or gen)["past_key_values"],
                cfg_img_past_key_values=gen["past_key_values"],
                num_timesteps=settings.steps, timestep_shift=settings.timestep_shift,
                cfg_text_scale=settings.cfg_text_scale, cfg_img_scale=1.0,
                cfg_interval=settings.cfg_interval, cfg_renorm_type=settings.cfg_renorm_type,
                cfg_renorm_min=settings.cfg_renorm_min,
                cfg_text_packed_position_ids=neg_input["cfg_packed_position_ids"],
                cfg_img_packed_position_ids=None, **gen_input)
        with self._measure("decode"):
            image = self._decode_image_from_latent(self.bagel, self.vae, latents[0], shape)
        self._times["prefill_excluding_encoders"] = max(0.0, self._times["prefill_total"]
            - self._times.get("vit_encode", 0) - self._times.get("vae_encode", 0))
        metadata = {
            "protocol": settings.history_protocol, "exp1_protocol": PROTOCOL, "session_id": session_id,
            "turn": len(instructions), "image_hashes": image_hashes, "seed": seed, "size": target_size,
            "system_prompt_sha256": SYSTEM_SHA256, "system_segments": [SYSTEM_HEADER, SYSTEM_SUFFIX],
            "counts": self._counts, "seconds": self._times, "positive_trace": gen_trace,
            "negative_trace": neg_trace, "positive_kv_tokens": gen["kv_lens"][0],
            "negative_kv_tokens": (neg or gen)["kv_lens"][0],
            "peak_memory_bytes": torch.cuda.max_memory_allocated(self.device),
        }
        if intervention is not None:
            metadata["intervention"] = intervention.evidence()
        self._clear_history()
        return DiffusionOutput(output={"payload": {"image": image},
                                       "metadata": {"image": {"shape": shape}, "lance_history": metadata}},
                               stage_durations=dict(self._times))


class BiasedIntervention:
    backend = None  # chosen once per process: cuDNN, else memory-efficient SDPA

    def __init__(self, bagel, trace, context_tokens, marker_tokens, target_tokens, steps, config):
        self.bagel, self.steps = bagel, steps
        self.alpha, self.tokens = float(config["alpha"]), config["tokens"]
        require(self.alpha > 1 and math.isfinite(self.alpha), "alpha must exceed 1")
        self.keys, self.mapping = select_keys(trace, config["selection"], self.tokens)
        self.context_tokens, self.marker_tokens, self.target_tokens = context_tokens, marker_tokens, target_tokens
        self.total_keys = context_tokens + marker_tokens + target_tokens
        require(not self.keys or self.keys[-1] < context_tokens, "Selected keys must lie in the history context")
        self.layers = sorted((m.layer_idx, m.attn_noncausal_local) for m in bagel.modules()
                             if hasattr(m, "_forward_gen") and hasattr(m, "attn_noncausal_local"))
        require([i for i, _ in self.layers] == list(range(bagel.config.llm_config.num_hidden_layers)),
                "Unexpected layer inventory")
        self.check_points = {(1, 1), (steps, len(self.layers))}
        self.step, self.handles, self.visited, self.checks = 0, [], set(), []
        self.bias = self.key_index = None
        self.bias_value = None

    def __enter__(self):
        if not self.keys:
            return self
        self.original_forward = self.bagel.forward

        def forward(*args, **kwargs):
            require(not args, "Keyword denoising interface required")
            self.step += 1
            return self.original_forward(**kwargs)
        self.bagel.forward = forward
        for index, module in self.layers:
            self.handles.append(module.register_forward_hook(self._hook(index + 1), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        if self.keys:
            self.bagel.forward = self.original_forward

    def _prepare(self, q):
        if self.bias is None:
            self.key_index = torch.as_tensor(self.keys, device=q.device)
            bias = torch.zeros(1, 1, 1, self.total_keys, device=q.device, dtype=q.dtype)
            bias[..., self.key_index] = math.log(self.alpha)
            self.bias = bias
            self.bias_value = float(bias[0, 0, 0, self.key_index[0]].float())

    def _sdpa(self, q, k, v, mask, scale):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        options = ([BiasedIntervention.backend] if BiasedIntervention.backend
                   else ["CUDNN_ATTENTION", "EFFICIENT_ATTENTION"])
        last = None
        for name in options:
            try:
                with sdpa_kernel([getattr(SDPBackend, name)]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
                BiasedIntervention.backend = name
                return out
            except RuntimeError as exc:
                last = exc
        raise last

    def _hook(self, layer):
        def hook(module, args, kwargs, output):
            coordinate = (self.step, layer)
            require(coordinate not in self.visited and 1 <= self.step <= self.steps,
                    "Duplicate or out-of-range denoising call")
            self.visited.add(coordinate)
            q, k, v = args[:3]
            require(q.ndim == 4 and output.shape == q.shape and k.shape == v.shape
                    and q.shape[1] == self.marker_tokens + self.target_tokens
                    and k.shape[1] == self.total_keys and q.shape[2] % k.shape[2] == 0,
                    "Unsupported attention layout")
            metadata = args[3] if len(args) > 3 else kwargs.get("attn_metadata")
            mask = getattr(metadata, "attn_mask", None)
            if mask is not None:
                mask = mask[0]
                require(bool(mask.all() if mask.dtype == torch.bool else (mask == 0).all()),
                        "Positive branch contains masked keys")
            self._prepare(q)
            heads, kv_heads, dim = q.shape[2], k.shape[2], q.shape[3]
            qq = q[:1, self.marker_tokens:].transpose(1, 2)
            kk = k[:1].transpose(1, 2).repeat_interleave(heads // kv_heads, dim=1)
            vv = v[:1].transpose(1, 2).repeat_interleave(heads // kv_heads, dim=1)
            changed = self._sdpa(qq, kk, vv, self.bias.expand(1, heads, qq.shape[2], kk.shape[2]), dim ** -0.5)
            changed = changed[0].transpose(0, 1)  # [queries, heads, dim]
            require(bool(torch.isfinite(changed).all()), "Nonfinite intervention output")
            if coordinate in self.check_points:
                self._verify(q, k, v, output, changed, coordinate)
            result = output.clone()
            result[0, self.marker_tokens:] = changed.to(output.dtype)
            return result
        return hook

    def _verify(self, q, k, v, output, changed, coordinate):
        """FP32 reference on a query subset: native layout and the biased result."""
        heads, kv_heads, dim = q.shape[2], k.shape[2], q.shape[3]
        index = torch.linspace(0, self.target_tokens - 1, CHECK_QUERIES, device=q.device).long()
        qs = q[0, self.marker_tokens:].index_select(0, index).float().transpose(0, 1)
        ks = k[0].float().transpose(0, 1).repeat_interleave(heads // kv_heads, dim=0)
        vs = v[0].float().transpose(0, 1).repeat_interleave(heads // kv_heads, dim=0)
        with torch.autocast(q.device.type, enabled=False):
            logits = qs @ ks.transpose(-1, -2) * dim ** -0.5
            pre = logits.softmax(-1)
            bias = torch.zeros(self.total_keys, device=q.device)
            bias[self.key_index] = math.log(self.alpha)
            post = (logits + bias).softmax(-1)
            native_ref, biased_ref = pre @ vs, post @ vs
        native = output[0, self.marker_tokens:].index_select(0, index).float().transpose(0, 1)
        biased = changed.index_select(0, index).float().transpose(0, 1)
        scale = float(native_ref.abs().max())
        native_error = float((native - native_ref).abs().max())
        biased_error = float((biased - biased_ref).abs().max())
        mass_pre = pre[..., self.key_index].sum(-1)
        mass_post = post[..., self.key_index].sum(-1)
        # Kernel-level effect: the same SDPA call and bias with an indicator value
        # vector returns each query's attention mass on the selected keys.
        qq = q[:1, self.marker_tokens:].index_select(1, index).transpose(1, 2)
        kk = k[:1].transpose(1, 2).repeat_interleave(heads // kv_heads, dim=1)
        indicator = torch.zeros(1, heads, kk.shape[2], dim, device=q.device, dtype=q.dtype)
        indicator[:, :, self.key_index, 0] = 1
        kernel_mass = self._sdpa(qq, kk, indicator, self.bias.expand(1, heads, qq.shape[2], kk.shape[2]),
                                 dim ** -0.5)[0, :, :, 0].float()
        mass_error = float(((kernel_mass - mass_post).abs() / (0.02 * mass_post + 2e-4)).max())
        tolerance = 0.03 * scale + 1e-3
        row = {"step": coordinate[0], "layer": coordinate[1], "reference_scale": scale,
               "native_max_error": native_error, "biased_max_error": biased_error, "tolerance": tolerance,
               "mean_selected_mass_before": float(mass_pre.mean()),
               "mean_selected_mass_after": float(mass_post.mean()),
               "mean_kernel_selected_mass": float(kernel_mass.mean()),
               "max_kernel_mass_error_ratio": mass_error}
        self.checks.append(row)
        require(native_error <= tolerance, "Native attention differs from the assumed layout")
        require(biased_error <= tolerance, "Biased attention differs from the FP32 reference")
        require(mass_error <= 1, "Kernel attention mass on selected keys differs from the FP32 reference")

    def evidence(self):
        evidence = {"version": VERSION, "branch": "positive", "queries": "all target spatial queries",
                    "alpha": self.alpha, "tokens": self.tokens, "key_count": len(self.keys),
                    "objects": self.mapping["objects"], "mapping": self.mapping}
        if not self.keys:
            return dict(evidence, status="no_keys")
        require(self.step == self.steps and len(self.visited) == self.steps * len(self.layers),
                "Missing step/layer coverage")
        require(len(self.checks) == len(self.check_points), "Missing FP32 reference checks")
        return dict(evidence, status="passed", alpha_bias_bf16=self.bias_value,
                    alpha_effective=math.exp(self.bias_value), sdpa_backend=BiasedIntervention.backend,
                    intervened_positions=len(self.visited), steps=self.steps, layers=len(self.layers),
                    checks=self.checks)

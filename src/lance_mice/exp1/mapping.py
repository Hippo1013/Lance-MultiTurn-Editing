"""Map a validated exp1 selection onto the live positive-branch KV positions.

Text: every token of each selected history instruction (whole sentence), via the
trace's prefill range, which equals the instruction's own tokenization.
Images: boxes go through the actual ViT / VAE crop-resize into patch centres
(exp0 ``focus.box_patches``); boxes of one image are united. CPU-only.
"""
from __future__ import annotations

import math

import numpy as np

VERSION = "exp1-key-mapping-v1"
TOKEN_KINDS = {"vit": ("vit",), "vae": ("vae",), "both": ("vit", "vae")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def box_patches(box, row):
    """Map a 0..1000 source box through the two-stage crop/resize into patch IDs."""
    sw, sh = row["source_size"]
    geometry = row["geometry"]
    l, t, r, b = geometry["source_crop_box"]
    rw, rh = geometry["resized_size"]
    pl, pt, pr, pb = geometry["post_resize_crop_box"]
    ew, eh = geometry["encoded_size"]
    gh, gw = row["grid_hw"]
    require(r > l and b > t and ew == pr - pl and eh == pb - pt and gh > 0 and gw > 0,
            "Invalid image transform geometry")
    x0, y0, x1, y1 = (box[0] * sw / 1000, box[1] * sh / 1000, box[2] * sw / 1000, box[3] * sh / 1000)
    encoded = [max(0., (max(x0, l) - l) * rw / (r - l) - pl),
               max(0., (max(y0, t) - t) * rh / (b - t) - pt),
               min(float(ew), (min(x1, r) - l) * rw / (r - l) - pl),
               min(float(eh), (min(y1, b) - t) * rh / (b - t) - pt)]
    a, c, z, d = encoded
    if a >= z or c >= d:
        return [], {"encoded_box": encoded, "fallback": False, "unavailable": True}
    xs, ys = (np.arange(gw) + .5) * ew / gw, (np.arange(gh) + .5) * eh / gh
    mask = (ys[:, None] >= c) & (ys[:, None] < d) & (xs[None, :] >= a) & (xs[None, :] < z)
    positions = np.flatnonzero(mask).tolist()
    fallback = not positions
    if fallback:
        xx, yy = np.arange(gw) * ew / gw, np.arange(gh) * eh / gh
        overlap = (np.maximum(0., np.minimum(yy + eh / gh, d) - np.maximum(yy, c))[:, None]
                   * np.maximum(0., np.minimum(xx + ew / gw, z) - np.maximum(xx, a))[None, :])
        require(float(overlap.max()) > 0, "Nonempty encoded box has no intersecting patch")
        positions = [int(overlap.argmax())]
    return positions, {"encoded_box": encoded, "fallback": fallback, "unavailable": False}


def select_keys(trace, selection, tokens):
    """Return (sorted key positions, mapping evidence) for one group's token arm."""
    require(tokens in TOKEN_KINDS, f"Unknown token arm: {tokens}")
    texts = {row["turn"]: row for row in trace
             if row.get("kind") == "text" and row.get("role") in ("history", "current")}
    keys, objects, details = set(), {}, []
    for instruction_id in selection["instructions"]:
        turn = int(instruction_id[1:])
        row = texts.get(turn)
        require(row is not None and row["role"] == "history", f"{instruction_id} is not a history instruction")
        lo, hi = row["tokens"]
        require(hi > lo and len(row["token_ids"]) == hi - lo == len(row["offsets"]),
                "Instruction prefill differs from its tokenization")
        keys.update(range(lo, hi))
        objects[instruction_id] = hi - lo
        details.append({"id": instruction_id, "key_range": [lo, hi]})
    boxes_by_image = {}
    for region in selection["regions"]:
        boxes_by_image.setdefault(region["image_id"], []).append(region["box"])
    for image_id in sorted(boxes_by_image, key=lambda x: int(x[1:])):
        index = int(image_id[1:])
        for kind in TOKEN_KINDS[tokens]:
            rows = [r for r in trace if r.get("kind") == kind and r.get("image_index") == index]
            require(len(rows) == 1, f"{image_id} {kind} tokens absent or duplicated")
            row = rows[0]
            a, b = row["tokens"]
            lo, hi = row["spatial_tokens"]
            require(row.get("cache_identity_verified") and [lo, hi] == ([a + 1, b - 1] if kind == "vit" else [a + 2, b]),
                    "Unverified or unexpected image cache layout")
            require(hi - lo == math.prod(row["grid_hw"]), "Image grid does not match its spatial cache range")
            positions, boxes = set(), []
            for box in boxes_by_image[image_id]:
                patches, evidence = box_patches(box, row)
                positions.update(lo + p for p in patches)
                boxes.append({"source_box": box, **evidence})
            require(not positions.intersection(row["marker_key_positions"]), "Selected an image marker")
            keys.update(positions)
            name = f"{image_id}_{kind}"
            objects[name] = len(positions)
            details.append({"id": name, "patches": len(positions), "grid_hw": row["grid_hw"], "boxes": boxes})
    return sorted(keys), {"version": VERSION, "tokens": tokens, "objects": objects, "details": details}

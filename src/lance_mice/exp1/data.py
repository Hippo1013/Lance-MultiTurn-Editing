"""The frozen 200-session, 694-turn exp1 evaluation manifest and experiment groups."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

MANIFEST = Path("/home/chs/umm_image_edit/outputs/benchmark_selection_20261129/selected-max5turns-omni50.json")
MANIFEST_SHA256 = "4a67a97e52877a7173af610b0b8416a2537d966c81e0a56241776f38f9922392"
SOURCES = ("mse", "mice", "occur", "omni")

# Image-token arms of the plan; text keys (selected history instructions) are
# identical across arms. Groups are named as in exp1/docs/实验方案.md.
GROUPS = {"L-base": {"alpha": None, "tokens": None}}
for _tokens in ("vit", "vae", "both"):
    for _alpha in ("1.2", "1.5", "2"):
        GROUPS[f"L-{_tokens}-a{_alpha}"] = {"alpha": float(_alpha), "tokens": _tokens}
DEFAULT_GROUPS = ("L-base", "L-vit-a1.2", "L-vit-a1.5", "L-vit-a2", "L-both-a1.2", "L-both-a1.5", "L-both-a2")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_sessions(path=MANIFEST, expected_sha256=MANIFEST_SHA256, *, check_images=True):
    """Return sessions in manifest order: id, source, English instructions, I0 file."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("exp1 evaluation manifest changed")
    rows = json.loads(raw)["samples"]
    sessions = []
    for row in rows:
        sources = [image for image in row["images"] if image["role"] == "source"]
        instructions = row["instructions"]
        if len(sources) != 1 or not instructions or any(not isinstance(x, str) or not x.strip() for x in instructions):
            raise ValueError(f"Malformed manifest row: {row.get('dataset')}/{row.get('id')}")
        source = sources[0]
        if check_images and sha256_file(source["path"]) != source["sha256"]:
            raise ValueError(f"I0 SHA-256 mismatch: {source['path']}")
        sessions.append({"session_id": f"{row['dataset']}/{row['id']}", "dataset": row["dataset"],
                         "id": row["id"], "category": row.get("category"),
                         "instructions": list(instructions), "source_path": source["path"],
                         "source_sha256": source["sha256"]})
    counts = collections.Counter(s["dataset"] for s in sessions)
    if (len(sessions) != 200 or len({s["session_id"] for s in sessions}) != 200
            or sum(len(s["instructions"]) for s in sessions) != 694
            or counts != dict.fromkeys(SOURCES, 50) or max(len(s["instructions"]) for s in sessions) > 5):
        raise ValueError("Expected 200 sessions, 694 turns, 50 per source, at most five turns")
    return sessions


def load_source(path):
    """Decoded I0 shared by the VLM and Lance: EXIF orientation applied, RGB."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")

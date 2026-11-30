"""Small I/O helpers shared by the scoring runner, workers and tests."""
from __future__ import annotations

import ast
import contextlib
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value) -> str:
    return sha256_bytes(canonical(value).encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomic JSON write; NaN is rejected so every stored score is a real number."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    return path


def write_json_gz(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
    temp.replace(path)
    return path


def read_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


@contextlib.contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_module(name, path):
    """Import an upstream file as a module without touching its CLI."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_functions(path, namespace, names=(), assignments=(), identity_path=None):
    """Execute selected original top-level definitions of an upstream file.

    Used where importing the whole file would run dataset downloads or CLI code.
    The executed AST nodes are hashed into ``identity_path`` so the exact
    upstream code that produced a score can be audited later.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in node.targets):
            nodes.append(node)
    found = {getattr(n, "name", None) for n in nodes} | {
        t.id for n in nodes if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    missing = (set(names) | set(assignments)) - found
    if missing:
        raise RuntimeError(f"Upstream definitions missing in {path}: {sorted(missing)}")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes,
                        type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    if identity_path is not None:
        identity = {getattr(n, "name", None) or ",".join(t.id for t in n.targets if isinstance(t, ast.Name)):
                    sha256_bytes(ast.dump(n, include_attributes=False).encode()) for n in nodes}
        write_json(identity_path, {"file": str(path), "file_sha256": sha256_file(path), "definitions": identity})
    return SimpleNamespace(**namespace)


def image_hash(image) -> str:
    """RGB pixel identity, identical to lance_mice.images.image_hash."""
    rgb = image.convert("RGB")
    h = hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()

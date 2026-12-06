#!/usr/bin/env python3
"""Serve a frozen sample-quality shortlist and its original images on loopback."""

import argparse
import hashlib
import json
import mimetypes
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

DIMENSIONS = {
    "alignment": 30,
    "clarity": 20,
    "plausibility": 20,
    "image_quality": 15,
    "chain_evaluation": 15,
}


def load_translations(path, manifest_bytes, samples):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("Instruction translations do not match this candidate manifest")
    translations = data["instructions"]
    if set(translations) != {row["id"] for row in samples}:
        raise ValueError("Instruction translations do not cover all candidate IDs")
    for sample in samples:
        text = translations[sample["id"]]
        if (
            not isinstance(text, list)
            or len(text) != len(sample["instructions"])
            or any(not isinstance(turn, str) or not turn.strip() for turn in text)
        ):
            raise ValueError(f"Invalid instruction translations: {sample['id']}")
    return translations


def handler_for(manifest, page, benchmark_root, translation_path=None):
    raw_manifest = manifest.read_bytes()
    data = json.loads(raw_manifest)
    translations = (
        load_translations(translation_path, raw_manifest, data["samples"])
        if translation_path is not None
        else {}
    )
    images = {}
    for sample in data["samples"]:
        sample_id = sample["id"]
        if sample_id in images:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        path = Path(sample["image"]).resolve(strict=True)
        if not path.is_relative_to(benchmark_root) or not path.is_file():
            raise ValueError(f"Invalid image path: {path}")
        images[sample_id] = path
        if sample["score"] != sum(sample["scores"].values()) or any(
            not 0 <= sample["scores"][key] <= limit
            for key, limit in DIMENSIONS.items()
        ):
            raise ValueError(f"Invalid quality score: {sample_id}")
    public_samples = []
    for row in data["samples"]:
        public_row = {key: value for key, value in row.items() if key != "image"}
        if row["id"] in translations:
            public_row["instructions_zh"] = translations[row["id"]]
        public_samples.append(public_row)
    payload = {**data, "samples": public_samples}
    routes = {
        "/": (page.read_bytes(), "text/html; charset=utf-8"),
        "/api/candidates": (
            json.dumps(payload, ensure_ascii=False).encode(),
            "application/json; charset=utf-8",
        ),
    }

    class ReviewHandler(BaseHTTPRequestHandler):
        def send_content_headers(self, content_type, length):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def respond(self, body):
            path = unquote(urlsplit(self.path).path)
            if path in routes:
                content, mime = routes[path]
                self.send_content_headers(mime, len(content))
                if body:
                    self.wfile.write(content)
                return
            prefix = "/images/"
            image = images.get(path.removeprefix(prefix)) if path.startswith(prefix) else None
            if image is None:
                self.send_error(404)
                return
            with image.open("rb") as source:
                mime = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
                self.send_content_headers(mime, image.stat().st_size)
                if body:
                    shutil.copyfileobj(source, self.wfile)

        def do_GET(self):
            self.respond(body=True)

        def do_HEAD(self):
            self.respond(body=False)

    return ReviewHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--page", type=Path, default=Path(__file__).resolve().parents[1] / "web/history-quality-review.html")
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--translations", type=Path, help="Chinese instructions for the frozen candidate manifest")
    parser.add_argument("--port", type=int, default=8852)
    args = parser.parse_args()
    handler = handler_for(
        args.manifest, args.page, args.benchmark_root.resolve(strict=True), args.translations
    )
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()

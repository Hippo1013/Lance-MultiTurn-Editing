#!/usr/bin/env python3
"""Exercise one model-parallel endpoint with text and eight controlled images."""
import argparse
import base64
import json
from pathlib import Path
import time
import urllib.request

from PIL import Image, ImageDraw


def request(base_url, payload):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.load(response)
    return {"elapsed_seconds": time.perf_counter() - start, "response": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    common = {
        "model": args.model, "temperature": 0, "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    cases = [(
        "text", [{"role": "user", "content": "Calculate 19 times 23. Return only the integer."}],
        "437",
    )]
    content = []
    colors = ["red", "green", "blue", "yellow"] * 2
    rgb = {"red": (255, 0, 0), "green": (0, 160, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0)}
    for i, color in enumerate(colors):
        image_path = args.output / f"image-{i + 1:02d}.png"
        image = Image.new("RGB", (512, 512), rgb[color])
        # Distinct markers prevent repeated colors from producing identical
        # image payloads and being satisfied by duplicate-image encoder caching.
        ImageDraw.Draw(image).rectangle((16 + i * 24, 16,31 + i * 24, 31), fill=(0, 0, 0))
        image.save(image_path)
        encoded = base64.b64encode(image_path.read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
    content.append({"type": "text", "text": (
        "Name the dominant color of each of these eight images, in their input order. "
        "Return only eight lowercase English color names separated by commas, without explanations."
    )})
    cases.append(("eight_images", [{"role": "user", "content": content}], ", ".join(colors)))
    summary = []
    for name, messages, expected in cases:
        payload = dict(common, messages=messages)
        result = request(args.base_url, payload)
        response = result["response"]
        text = response["choices"][0]["message"].get("content") or ""
        normalized = ",".join(part.strip().lower() for part in text.strip().strip(".\n").split(","))
        expected_normalized = ",".join(part.strip() for part in expected.split(","))
        result.update({"case": name, "expected": expected, "passed": normalized == expected_normalized})
        (args.output / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        item = {k: result[k] for k in ["case", "elapsed_seconds", "passed", "expected"]}
        item.update({"content": text, "usage": response.get("usage"), "finish_reason": response["choices"][0].get("finish_reason")})
        summary.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if not all(x["passed"] for x in summary):
        raise SystemExit("A content check failed; inspect preserved responses before drawing conclusions")


if __name__ == "__main__":
    main()

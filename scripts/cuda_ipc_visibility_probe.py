#!/usr/bin/env python3
"""Check CUDA IPC mapping across four processes with independently limited GPUs.

Run one process per GPU, with rank 0/1 on host 0 and rank 2/3 on host 1.
The shared output directory must be new; allocations stay alive until every
rank finishes importing. This uses CUDA APIs only, without modifying isolation.
"""
import argparse
import base64
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import socket
import time


class Handle(C.Structure):
    _fields_ = [("reserved", C.c_char * 64)]


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def wait_json(path, deadline):
    while time.monotonic() < deadline:
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.1)
    raise TimeoutError(str(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, choices=range(4), required=True)
    p.add_argument("--device", type=int, choices=(0, 1), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cudart", required=True)
    p.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()
    lib = C.CDLL(args.cudart)
    signatures = {
        "cudaGetDeviceCount": [C.POINTER(C.c_int)],
        "cudaSetDevice": [C.c_int],
        "cudaDeviceCanAccessPeer": [C.POINTER(C.c_int), C.c_int, C.c_int],
        "cudaMalloc": [C.POINTER(C.c_void_p), C.c_size_t],
        "cudaFree": [C.c_void_p],
        "cudaMemset": [C.c_void_p, C.c_int, C.c_size_t],
        "cudaDeviceSynchronize": [],
        "cudaIpcGetMemHandle": [C.POINTER(Handle), C.c_void_p],
        "cudaIpcOpenMemHandle": [C.POINTER(C.c_void_p), Handle, C.c_uint],
        "cudaIpcCloseMemHandle": [C.c_void_p],
        "cudaMemcpy": [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int],
    }
    for name, types in signatures.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = types, C.c_int
    lib.cudaGetErrorString.argtypes = [C.c_int]
    lib.cudaGetErrorString.restype = C.c_char_p
    lib.cudaGetErrorName.argtypes = [C.c_int]
    lib.cudaGetErrorName.restype = C.c_char_p

    def status(code):
        return {"code": code, "name": lib.cudaGetErrorName(code).decode(),
                "description": lib.cudaGetErrorString(code).decode()}

    def check(name, *values):
        rc = getattr(lib, name)(*values)
        if rc:
            raise RuntimeError(f"{name}: {status(rc)}")

    args.output.mkdir(parents=True, exist_ok=True)
    assert not (args.output / f"export-{args.rank}.json").exists()
    record = {"rank": args.rank, "device": args.device,
              "hostname": socket.gethostname(), "pid": os.getpid(),
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "namespaces": {n: os.readlink(f"/proc/self/ns/{n}") for n in ("ipc", "pid")},
              "boot_id_sha256": hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
              "imports": []}
    count = C.c_int()
    check("cudaGetDeviceCount", C.byref(count))
    record["cuda_device_count"] = count.value
    check("cudaSetDevice", args.device)
    peer_access = C.c_int()
    check("cudaDeviceCanAccessPeer", C.byref(peer_access), args.device, 1 - args.device)
    record["local_peer_access"] = bool(peer_access.value)
    allocated = []
    deadline = time.monotonic() + args.timeout
    try:
        nbytes = 1024 * 1024
        src, dst = C.c_void_p(), C.c_void_p()
        for ptr in (src, dst):
            check("cudaMalloc", C.byref(ptr), nbytes)
            allocated.append(ptr)
        check("cudaMemset", src, args.rank + 1, nbytes)
        check("cudaDeviceSynchronize")
        handle = Handle()
        check("cudaIpcGetMemHandle", C.byref(handle), src)
        write_json(args.output / f"export-{args.rank}.json", {
            "rank": args.rank, "bytes": nbytes,
            "handle": base64.b64encode(bytes(handle)).decode(),
            "metadata": record.copy()})
        for other in range(4):
            if other == args.rank:
                continue
            export = wait_json(args.output / f"export-{other}.json", deadline)
            imported = C.c_void_p()
            h = Handle.from_buffer_copy(base64.b64decode(export["handle"]))
            rc = lib.cudaIpcOpenMemHandle(C.byref(imported), h, 1)
            item = {"peer_rank": other, "cross_instance": args.rank // 2 != other // 2,
                    "open": status(rc), "payload_valid": False}
            if rc == 0:
                try:
                    check("cudaMemcpy", dst, imported, nbytes, 3)
                    check("cudaDeviceSynchronize")
                    host = C.create_string_buffer(nbytes)
                    check("cudaMemcpy", host, dst, nbytes, 2)
                    item["payload_valid"] = host.raw == bytes([other + 1]) * nbytes
                except Exception as exc:
                    item["copy_error"] = str(exc)
                finally:
                    item["close"] = status(lib.cudaIpcCloseMemHandle(imported))
            record["imports"].append(item)
        write_json(args.output / f"result-{args.rank}.json", record)
        for rank in range(4):
            wait_json(args.output / f"result-{rank}.json", deadline)
        print(json.dumps(record), flush=True)
    finally:
        for ptr in reversed(allocated):
            lib.cudaFree(ptr)


if __name__ == "__main__":
    main()

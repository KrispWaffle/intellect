"""Fetch one expert of Inkling-2-Mini's MoE layers into OUT_DIR/expert.safetensors.

The checkpoint is one 20 GB safetensors file. This reads its header, then only
the bytes of the chosen expert's tensors, with HTTP range requests: about
12 MB for the default expert 3 of layers 0 (NVFP4) and 20 (MXFP8). Each
tensor keeps its name and dtype, with its expert axis cut to 1.

usage: fetch.py OUT_DIR [--expert E] [--layers L ...]
"""
import argparse
import json
import struct
import urllib.request
from pathlib import Path

REVISION = "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"
URL = ("https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/"
       f"{REVISION}/model-00001-of-00001.safetensors")


def fetch(begin, end):
    request = urllib.request.Request(URL, headers={"Range": f"bytes={begin}-{end - 1}"})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
        status = response.status
    if status != 206 or len(data) != end - begin:
        raise SystemExit(f"asked for bytes [{begin}, {end}) and got HTTP {status} with {len(data)} bytes")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--expert", type=int, default=3)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 20])
    args = parser.parse_args()

    (length,) = struct.unpack("<Q", fetch(0, 8))
    header = json.loads(fetch(8, 8 + length))
    tensors = {}
    for layer in args.layers:
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        experts = header[prefix + "w13_weight"]["shape"][0]
        if not 0 <= args.expert < experts:
            raise SystemExit(f"layer {layer} has experts 0 to {experts - 1}")
        for name in sorted(n for n in header if n.startswith(prefix)):
            dtype, shape, (begin, end) = header[name]["dtype"], header[name]["shape"], header[name]["data_offsets"]
            # The outer scale denominator is one value for all experts.
            if shape[0] == experts:
                size = (end - begin) // experts
                begin += args.expert * size
                end = begin + size
                shape = [1, *shape[1:]]
            tensors[name] = (dtype, shape, fetch(8 + length + begin, 8 + length + end))
            print(f"{name}: {dtype} {shape}, {end - begin} bytes")

    entries = {"__metadata__": {"source": URL, "expert": str(args.expert)}}
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    text = json.dumps(entries).encode()
    text += b" " * (-len(text) % 8)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "expert.safetensors", "wb") as file:
        file.write(struct.pack("<Q", len(text)))
        file.write(text)
        for _, _, data in tensors.values():
            file.write(data)
    print(f"wrote {args.out / 'expert.safetensors'}")


if __name__ == "__main__":
    main()

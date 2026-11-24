"""Write what transformers and PyTorch give, for dequantize.cpp to compare with.

  DIR/reference.safetensors  float32 tensors: each w13 and w2 weight in
                             DIR/expert.safetensors dequantized by
                             transformers 5.24's Inkling2LoopDequantizeExperts,
                             under the weight's name, and PyTorch's widening of
                             every e2m1, e4m3 and e8m0 code, named codes.e2m1,
                             codes.e4m3 and codes.e8m0
  DIR/codes.safetensors      those codes as the checkpoint stores them: e2m1
                             two to a byte and e8m0 as U8, e4m3 as F8_E4M3

PyTorch has no cast from float4_e2m1fn_x2, so e2m1 widens through the
conversion PyTorch's own tests use, which must agree with transformers' table.

usage: reference.py DIR
"""
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from torch.testing._internal.common_quantized import _floatx_unpacked_to_f32, pack_uint4
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

if not __debug__:
    raise SystemExit("this script checks with assert; run it without python -O")


class Float32Model:
    # The op dequantizes to the dtype of the parameter it asks the model for,
    # and to bfloat16 without a model.
    def get_parameter(self, name):
        return torch.empty(0, dtype=torch.float32)


def main():
    directory = Path(sys.argv[1])
    expert = load_file(directory / "expert.safetensors")
    reference = {}
    for name in sorted(expert):
        if not name.endswith("_weight"):
            continue
        sources = [name + suffix for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")]
        inputs = {source: expert[source] for source in sources if source in expert}
        weight = Inkling2LoopDequantizeExperts().convert(inputs, sources, ["weight"], model=Float32Model(),
                                                         full_layer_name=name)["weight"]
        assert weight.dtype == torch.float32, weight.dtype
        reference[name] = weight
        if len(inputs) == 4:
            print(f"{name}: NVFP4, dequantized {list(weight.shape)}")
        else:
            scale, bits = inputs[name + "_scale"], inputs[name].view(torch.uint8)
            subnormal = int(((bits & 0x78) == 0).logical_and((bits & 7) != 0).sum())
            print(f"{name}: MXFP8, dequantized {list(weight.shape)}, scales 2^{int(scale.min()) - 127} "
                  f"to 2^{int(scale.max()) - 127}, {subnormal} subnormal e4m3 values")

    bytes_ = torch.arange(256, dtype=torch.uint8)
    nibbles = torch.arange(16, dtype=torch.uint8)
    reference["codes.e2m1"] = _floatx_unpacked_to_f32(nibbles, 2, 1)
    reference["codes.e4m3"] = bytes_.view(torch.float8_e4m3fn).float()
    reference["codes.e8m0"] = bytes_.view(torch.float8_e8m0fnu).float()
    table = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)
    assert torch.equal(reference["codes.e2m1"].view(torch.int32), table.view(torch.int32)), \
        "PyTorch and transformers widen e2m1 alike"
    save_file(reference, directory / "reference.safetensors")
    save_file({"e2m1": pack_uint4(nibbles), "e4m3": bytes_.clone().view(torch.float8_e4m3fn), "e8m0": bytes_},
              directory / "codes.safetensors")
    print(f"torch {torch.__version__}, transformers {transformers.__version__}")


if __name__ == "__main__":
    main()

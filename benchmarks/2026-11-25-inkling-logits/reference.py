"""Write the prompt and the logits transformers gives for it, for compare.py.

  WORK/ids.txt                 the prompt's token ids, from the checkpoint's
                               chat template with reasoning effort none
  WORK/reference.safetensors   logits [positions, vocab] of transformers
                               5.24's Inkling2LoopForCausalLM at every
                               position, in float32

The float32 model is about 106 GB, so accelerate keeps what does not fit in
--memory of RAM in WORK/offload on disk. transformers has no quantizer for
the checkpoint's "modelopt" method, so WORK/model holds a text-only config
without quantization_config next to links to the weights, and transformers'
conversion mapping dequantizes the experts as it loads them.

usage: reference.py MODEL_DIR WORK [--memory 14GiB] [--prompt TEXT]
"""
import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, Inkling2LoopForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--memory", default="14GiB")
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    args = parser.parse_args()

    model_dir = args.work / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.model_dir / "config.json").read_text())["text_config"]
    config.update(model_type="inkling2_loop_text", architectures=["Inkling2LoopForCausalLM"])
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))
    for name in ["model-00001-of-00001.safetensors", "model.safetensors.index.json"]:
        link = model_dir / name
        if not link.exists():
            link.symlink_to((args.model_dir / name).resolve())

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], tokenize=True, reasoning_effort="none"
    )
    ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
    # The template has no generation prompt; the model opens its own turn.
    (args.work / "ids.txt").write_text(" ".join(map(str, ids)) + "\n")
    print(f"{len(ids)} prompt tokens: {tokenizer.decode(ids)!r}", flush=True)

    start = time.time()
    model = Inkling2LoopForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        device_map="auto",
        max_memory={"cpu": args.memory},
        offload_folder=str(args.work / "offload"),
    )
    model.eval()
    print(f"loaded in {time.time() - start:.0f} s", flush=True)
    start = time.time()
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0].float().contiguous()
    print(f"forward in {time.time() - start:.0f} s, logits {list(logits.shape)}", flush=True)
    print("top tokens:", [tokenizer.decode([int(i)]) for i in logits.argmax(-1)], flush=True)
    save_file({"logits": logits}, str(args.work / "reference.safetensors"))


if __name__ == "__main__":
    main()

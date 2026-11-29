#!/usr/bin/env python3
"""A random Inkling-2-Mini in miniature, for examples/inkling's tests.

  inkling_tiny.py OUT_DIR                  write OUT_DIR/config.json, ids.txt,
                                           tokenizer.json and
                                           model-00001-of-00001.safetensors
  inkling_tiny.py OUT_DIR --reference FILE also run transformers and tokenizers
                                           on them and write what the test
                                           expects: the logits, and the ids of
                                           each of TEXTS

The checkpoint has the real one's tensor names, dtypes and layout (packed
NVFP4 experts in its first layers, MXFP8 in its last, w13's rows interleaved)
at sizes a test decodes in milliseconds: 6 layers of 64 dimensions, layers 2
and 3 looped three times, a sliding window of 6 positions, 8 experts. Every
value comes from Python's random.Random, whose stream does not change between
Python versions, so the file is the same wherever this runs and the logits in
inkling_tiny_reference.txt stay its reference.

The tokenizer is the real one's byte-level BPE with its split pattern and
ignore_merges, over a vocabulary of the 256 bytes and the few merges below.

Writing the files needs only the standard library. --reference needs torch,
tokenizers and transformers 5.24 or later, which has the model
(benchmarks/studies/2026-11-25-inkling-logits.md describes such an environment).
"""
import argparse
import json
import random
import struct
from pathlib import Path

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM = 64, 6, 4, 2, 16
D_REL, WINDOW, CONV, BLOCK = 8, 6, 4, 2
EXPERTS, TOP_K, INTERMEDIATE = 8, 2, 32
VOCAB, PADDED_VOCAB = 96, 128
LOOP_BEGIN, LOOP_END, PASSES, GATE_RANK = 2, 4, 3, 4
SLIDING = [0, 2, 4]
NVFP4_LAYERS = 4
# 14 positions: more than the window holds, so a sliding layer's cache wraps.
IDS = [5, 71, 12, 90, 33, 2, 64, 47, 18, 81, 9, 56, 27, 73]

# Cased words, a word that is a whole token although its merges would split it
# another way, digits in threes, contractions, runs of spaces and line breaks,
# punctuation, and letters, marks and symbols beyond ASCII.
TEXTS = [
    "the then THE Then tHEN",
    "anther another 12345 and 7",
    "it's THEY'RE we'll o'clock",
    "a  b   c\n\n  d \n",
    "wait... (what?) -- yes/no\r\n",
    "caf\u00e9 na\u00efve \u00c9t\u00e9 \u0434\u0430 \u041d\u0435\u0442 \u03b1\u0392",
    "\u4f60\u597d \u2764\ufe0f e\u0301 \U0001f600!",
    "",
]
MERGES = [("t", "h"), ("th", "e"), ("\u0120", "the"), ("i", "n"), ("a", "n"), ("an", "o"), ("\u0120", "a"),
          ("e", "r"), ("the", "r"), ("ano", "ther"), ("1", "2"), ("12", "3"), ("'", "s"), ("\u0120", "\u0120"),
          ("\u010a", "\u010a"), (".", "."), ("\u00c3", "\u00a9"), ("T", "H"), ("TH", "E")]
# "anther" is no merge of the pairs above: ignore_merges makes it one token.
WHOLE_WORDS = ["anther"]
SPECIALS = ["<|message_user|>", "<|message_model|>", "<|message_system|>", "<|content_text|>",
            "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>"]
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

CONFIG = {
    "model_type": "inkling2_loop",
    "eos_token_id": VOCAB - 1,
    "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "vocab_size": PADDED_VOCAB,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "d_rel": D_REL,
        "rel_extent": WINDOW,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 4,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 8.0,
        "rel_l2_clip_threshold": 4.0,
        "local_layer_ids": SLIDING,
        "sconv_kernel_size": CONV,
        "unpadded_vocab_size": VOCAB,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": HEAD_DIM,
        "swa_num_attention_heads": HEADS,
        "swa_num_key_value_heads": KV_HEADS,
        "sliding_window_size": WINDOW,
        "n_layers_per_attn_res_block": BLOCK,
        "attn_res_normalize_values": True,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "n_shared_experts": 0,
        "intermediate_size": INTERMEDIATE,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
        "loop_config": {
            "core_start": LOOP_BEGIN,
            "core_end": LOOP_END,
            "num_passes": PASSES,
            "gate_rank": GATE_RANK,
            "is_varloop": False,
        },
    },
}


def count(shape):
    n = 1
    for extent in shape:
        n *= extent
    return n


def tensors():
    """Yields (name, dtype, shape, bytes) in the order the file stores them."""
    rng = random.Random(20261125)

    def bf16(shape, scale, around=0.0):
        # A float32's upper half is the bfloat16 below it in magnitude.
        halves = (struct.unpack("<I", struct.pack("<f", around + rng.gauss(0, scale)))[0] >> 16
                  for _ in range(count(shape)))
        return "BF16", shape, struct.pack(f"<{count(shape)}H", *halves)

    def f32(shape, scale, around=0.0):
        return "F32", shape, struct.pack(f"<{count(shape)}f", *(around + rng.gauss(0, scale)
                                                                 for _ in range(count(shape))))

    def codes(dtype, shape, low, high):
        return dtype, shape, bytes(rng.randint(low, high) for _ in range(count(shape)))

    def weight(shape):
        return bf16(shape, shape[-1] ** -0.5)

    attention, kv, relative = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, HEADS * D_REL
    later = (PASSES - 1) * (LOOP_END - LOOP_BEGIN)
    llm = "model.llm."
    for layer in range(LAYERS - 1):
        sliding = layer + 1 in SLIDING
        yield (f"{llm}attn_res.attn_queries.{layer}",) + f32([HIDDEN] if sliding else [3, HIDDEN], 0.5)
    for layer in range(LAYERS):
        yield (f"{llm}attn_res.mlp_queries.{layer}",) + f32([HIDDEN], 0.5)
    yield (f"{llm}attn_res.output_query",) + f32([HIDDEN], 0.5)
    yield (f"{llm}embed.weight",) + bf16([PADDED_VOCAB, HIDDEN], 1.0)
    yield (f"{llm}embed_norm.weight",) + bf16([HIDDEN], 0.1, 1.0)
    for layer in range(LAYERS):
        p = f"{llm}layers.{layer}."
        yield (p + "attn.attn_sink_proj.weight",) + weight([HEADS, HIDDEN])
        yield (p + "attn.gate_attn.weight",) + weight([attention, HIDDEN])
        yield (p + "attn.q_l2_clip.scale",) + bf16([HEADS, HEAD_DIM], 0.1, 1.0)
        yield (p + "attn.rel_l2_clip.scale",) + bf16([HEADS, D_REL], 0.1, 1.0)
        yield (p + "attn.rel_logits_proj.proj",) + bf16([D_REL, WINDOW], 0.3)
        yield (p + "attn.wk_dv.weight",) + weight([kv, HIDDEN])
        yield (p + "attn.wo_ud.weight",) + weight([HIDDEN, attention])
        yield (p + "attn.wq_du.weight",) + weight([attention, HIDDEN])
        yield (p + "attn.wr_du.weight",) + weight([relative, HIDDEN])
        yield (p + "attn.wv_dv.weight",) + weight([kv, HIDDEN])
        yield (p + "attn_sconv.weight",) + bf16([HIDDEN, 1, CONV], 0.3)
        yield (p + "mlp_norm.weight",) + bf16([HIDDEN], 0.1, 1.0)
        yield (p + "mlp_sconv.weight",) + bf16([HIDDEN, 1, CONV], 0.3)
        yield (p + "mlp.gate.weight",) + weight([EXPERTS, HIDDEN])
        yield (p + "mlp.gate.bias",) + f32([EXPERTS], 0.2)
        if layer in SLIDING:
            yield (p + "attn_norm.weight",) + bf16([HIDDEN], 0.1, 1.0)
            for kind in "kv":
                yield (p + f"attn.{kind}_sconv.weight",) + bf16([kv, 1, CONV], 0.3)
        else:
            for kind in "kv":
                yield (p + f"attn.{kind}_sconv.static_w",) + bf16([CONV, kv], 0.3)
                yield (p + f"attn.{kind}_sconv.weight_proj",) + weight([KV_HEADS * CONV, HIDDEN])
            for kind in "qkv":
                yield (p + f"{kind}_input_norm.weight",) + bf16([HIDDEN], 0.1, 1.0)
        if LOOP_BEGIN <= layer < LOOP_END:
            for name in ("attn", "k", "v", "mlp"):
                c = p + f"controllers.{name}."
                yield (c + "down_weight",) + weight([GATE_RANK, 2 * HIDDEN])
                yield (c + "forget_weight",) + bf16([HIDDEN, GATE_RANK], 0.3)
                yield (c + "gain_weight",) + bf16([HIDDEN, GATE_RANK], 0.3)
        # w13 is [experts, 2 * intermediate, hidden] with gate and up rows
        # interleaved, and w2 [experts, hidden, intermediate].
        for name, rows, columns in (("w13", 2 * INTERMEDIATE, HIDDEN), ("w2", HIDDEN, INTERMEDIATE)):
            e = p + f"mlp.experts.{name}_weight"
            if layer < NVFP4_LAYERS:
                # Two e2m1 codes a byte, an e4m3 scale per 16 values (0.5 to
                # 0.94 here), and amax / denominator per expert.
                yield (e,) + codes("U8", [EXPERTS, rows, columns // 2], 0, 255)
                yield (e + "_scale",) + codes("F8_E4M3", [EXPERTS, rows, columns // 16], 0x30, 0x37)
                yield (e + "_amax",) + f32([EXPERTS], 0.05, 0.4)
                yield (e + "_outer_scale_denominator",) + ("F32", [1], struct.pack("<f", 16.0))
            else:
                # e4m3 values of magnitude 0.5 to 0.94 with either sign, and
                # an e8m0 scale per 32 values, 2^-3 to 2^-1.
                signs = codes("F8_E4M3", [EXPERTS, rows, columns], 0, 1)[2]
                values = codes("F8_E4M3", [EXPERTS, rows, columns], 0x30, 0x37)[2]
                yield e, "F8_E4M3", [EXPERTS, rows, columns], bytes(s << 7 | v for s, v in zip(signs, values))
                yield (e + "_scale",) + codes("U8", [EXPERTS, rows, columns // 32], 124, 126)
    yield (f"{llm}middle_cycle_cross_pass_kv_queries",) + f32([later, HIDDEN], 0.5)
    yield (f"{llm}middle_cycle_cross_pass_queries",) + f32([later, HIDDEN], 0.5)
    yield (f"{llm}norm.weight",) + bf16([HIDDEN], 0.1, 1.0)
    yield (f"{llm}unembed.weight",) + weight([PADDED_VOCAB, HIDDEN])


def tokenizer():
    # GPT-2's byte symbols: a printable byte is its own character, and the
    # others take the code points from 256 up.
    printable = [b for b in range(256) if 0x21 <= b <= 0x7E or 0xA1 <= b <= 0xAC or b >= 0xAE]
    symbols = [chr(b) for b in printable] + [chr(256 + n) for n in range(256 - len(printable))]
    vocab = {symbol: i for i, symbol in enumerate(symbols)}
    for token in ["".join(pair) for pair in MERGES] + WHOLE_WORDS:
        vocab[token] = len(vocab)
    byte_level = {"add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [{"id": len(vocab) + i, "content": name, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True}
                         for i, name in enumerate(SPECIALS)],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": False},
            dict(byte_level, type="ByteLevel")]},
        "post_processor": None,
        "decoder": dict(byte_level, type="ByteLevel"),
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": [list(pair) for pair in MERGES]},
    }


def write(out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    (out / "tokenizer.json").write_text(json.dumps(tokenizer(), ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "ids.txt").write_text(" ".join(map(str, IDS)) + "\n")
    header, data = {}, bytearray()
    for name, dtype, shape, raw in tensors():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    (out / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)


def reference(out, path):
    import tokenizers
    import torch
    from transformers import Inkling2LoopForCausalLM

    model_dir = out / "transformers"
    model_dir.mkdir(exist_ok=True)
    # transformers has no quantizer for the checkpoint's method, and its
    # conversion mapping dequantizes the experts of a text-only config. Its
    # config names each layer's kind where the checkpoint's lists the sliding
    # layers, and makes every sixth layer a full one when given neither.
    config = dict(CONFIG["text_config"], architectures=["Inkling2LoopForCausalLM"], eos_token_id=VOCAB - 1,
                  layer_types=["hybrid_sliding" if layer in SLIDING else "hybrid" for layer in range(LAYERS)])
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))
    link = model_dir / "model.safetensors"
    if not link.exists():
        link.symlink_to((out / "model-00001-of-00001.safetensors").resolve())
    model, loading = Inkling2LoopForCausalLM.from_pretrained(model_dir, dtype=torch.float32, output_loading_info=True)
    unread = [k for kind in ("missing_keys", "unexpected_keys", "mismatched_keys") for k in loading[kind]]
    if unread:
        raise SystemExit(f"transformers did not load the checkpoint as written: {unread[:8]}")
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([IDS])).logits[0].float()
    if list(logits.shape) != [len(IDS), VOCAB] or not bool(torch.isfinite(logits).all()):
        raise SystemExit(f"expected finite logits [{len(IDS)}, {VOCAB}], got {list(logits.shape)}")
    lines = [f"# transformers {__import__('transformers').__version__}, torch {torch.__version__}, tokenizers "
             f"{tokenizers.__version__} on inkling_tiny.py's files. A logits line is one position of its ids,",
             "# and a text line a text's UTF-8 bytes in hex, then its ids."]
    lines += ["logits " + " ".join(float(v).hex() for v in row) for row in logits]
    encoder = tokenizers.Tokenizer.from_file(str(out / "tokenizer.json"))
    for text in TEXTS:
        ids = encoder.encode(text, add_special_tokens=False).ids
        if encoder.decode(ids, skip_special_tokens=False) != text:
            raise SystemExit(f"tokenizers does not decode its ids of {text!r} to the text")
        lines.append(" ".join(["text", text.encode().hex() or "-", *map(str, ids)]))
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}: top tokens {[int(i) for i in logits.argmax(-1)]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    write(args.out)
    if args.reference:
        reference(args.out, args.reference)


if __name__ == "__main__":
    main()

"""Inspect ordered local parts or run a Muse token prompt on Apple silicon."""

import argparse
import json
import sys
import tempfile
from collections import Counter

from pcc_llm.experts import ExpertCache
from pcc_llm.muse import MuseLayout
from pcc_llm.packs import open_pack


def describe(pack):
    result = {
        "format": pack.format,
        "architecture": pack.architecture,
        "tensors": len(pack.weights),
        "encodings": dict(Counter(w.encoding for w in pack.weights.values())),
        "indexed_tensor_bytes": sum(w.span.size for w in pack.weights.values()),
    }
    if pack.format == "Strata":
        result["experts"] = len(pack.experts)
        result["largest_expert_bytes"] = max(e.body.size for e in pack.experts.values())
    elif pack.architecture == "muse-glimmer":
        layout = MuseLayout(pack)
        layout.check_encodings()
        result.update(layers=layout.layers, width=layout.width, vocab=layout.vocab,
                      local_layers=sum(layout.local))
    else:
        name = "blk.0.ffn_gate_exps.weight"
        if name in pack.weights:
            cache = ExpertCache(pack, 1)
            result["layer_zero_expert_bytes"] = sum(s.size for s in cache.spans(0, 0))
            result["layer_zero_experts"] = pack.weights[name].shape[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", help="model files in on-disk order")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokens", type=int, nargs="+", help="run these Muse token IDs")
    mode.add_argument("--prompt", help="Muse user message")
    mode.add_argument("--chat", action="store_true", help="read a Muse chat JSON object on stdin")
    parser.add_argument("--encode-only", action="store_true", help="render and encode without a GPU")
    parser.add_argument("--count", type=int, help="maximum new tokens")
    args = parser.parse_args()
    with open_pack(*args.parts) as pack:
        result = describe(pack)
        tokens = args.tokens
        chat = None
        if args.prompt is not None or args.chat:
            from pcc_llm.muse_chat import MuseChat

            if pack.architecture != "muse-glimmer":
                parser.error("chat requires Muse Glimmer")
            request = json.load(sys.stdin) if args.chat else {
                "messages": [{"role": "user", "content": args.prompt}]}
            if not isinstance(request, dict) or "messages" not in request:
                parser.error("expected an object with messages")
            allowed = {"messages", "current_date", "cutoff_date", "reasoning_effort", "tools",
                       "deferred_render_mode", "response_format"}
            if request.keys() - allowed:
                parser.error("unsupported chat field")
            chat = MuseChat(pack.metadata)
            if chat.tokenizer.vocab_size != result["vocab"]:
                parser.error("Muse tokenizer and embedding sizes differ")
            tokens = chat.encode_chat(**request)
        elif args.encode_only:
            parser.error("--encode-only requires --chat or --prompt")
        if args.encode_only:
            result = {"tokens": tokens}
        elif tokens:
            from pcc_llm.muse_metal import MetalMuse, build_muse_runner

            count = args.count if args.count is not None else (256 if chat else 1)
            if pack.architecture != "muse-glimmer" or count < 1 or len(tokens)+count > pack.metadata["muse-glimmer.context_length"]:
                parser.error("generation requires Muse Glimmer and a valid context budget")
            with (
                tempfile.TemporaryDirectory() as work,
                MetalMuse(pack, build_muse_runner(work), len(tokens)+count) as model,
            ):
                if chat:
                    result = chat.complete_prompt(model, tokens, count)
                else:
                    result["tokens"] = model.generate(tokens, count)
                result["metal_launches"] = model.launches
        print(json.dumps(result, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Inspect ordered local parts or run a Muse token prompt on Apple silicon."""

import argparse
import json
import sys
from collections import Counter

from pcc_llm.experts import ExpertCache
from pcc_llm.muse import MuseLayout
from pcc_llm.muse_options import add_inference_options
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
    if pack.architecture == "deepseek41" and pack.format == "GGUF":
        # Engram embeddings stay on disk. Their projection weights do not.
        routed = sum(w.span.size for k, w in pack.weights.items()
                     if k.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")))
        engram = sum(w.span.size for k, w in pack.weights.items() if k.endswith(".engram_embd.weight"))
        result.update(engram_table_bytes=engram, routed_expert_bytes=routed,
                      other_tensor_bytes=result["indexed_tensor_bytes"] - routed - engram)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", help="model files in on-disk order")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokens", type=int, nargs="+", help="run these Muse token IDs")
    mode.add_argument("--prompt", help="Muse user message")
    mode.add_argument("--chat", action="store_true", help="read a Muse chat JSON object on stdin")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"),
                        help="reasoning effort for --prompt (default: low)")
    parser.add_argument("--encode-only", action="store_true", help="render and encode without a GPU")
    parser.add_argument("--count", type=int, help="maximum new tokens")
    add_inference_options(parser)
    parser.add_argument("--no-driver-cache", action="store_true", help="rebuild the Muse driver for this invocation")
    parser.add_argument("--context", type=int, help="plan a session of this size, even without a prompt")
    parser.add_argument("--buffer-mib", type=int, help="limit the Metal arena and codebook buffers")
    parser.add_argument("--stats", action="store_true", help="include the plan and dispatch counters")
    args = parser.parse_args()
    if args.reasoning_effort is not None and args.prompt is None:
        parser.error("--reasoning-effort requires --prompt. For --chat set reasoning_effort in the request.")
    with open_pack(*args.parts) as pack:
        result = describe(pack)
        tokens = args.tokens
        chat = None
        if args.prompt is not None or args.chat:
            from pcc_llm.muse_chat import MuseChat

            if pack.architecture != "muse-glimmer":
                parser.error("chat requires Muse Glimmer")
            request = json.load(sys.stdin) if args.chat else {
                "messages": [{"role": "user", "content": args.prompt}],
                "reasoning_effort": args.reasoning_effort or "low",
            }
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
        elif tokens or args.context is not None:
            from pcc_llm.muse_driver import muse_runner
            from pcc_llm.muse_metal import MetalMuse, MusePlan

            count = args.count if args.count is not None else (256 if chat else 1)
            context = args.context if args.context is not None else len(tokens)+count
            if (pack.architecture != "muse-glimmer" or count < 1
                    or (tokens and len(tokens)+count > context)):
                parser.error("generation requires Muse Glimmer and a valid context budget")
            budget = None if args.buffer_mib is None else args.buffer_mib * (1 << 20)
            options = {"batch_size": args.batch_size, "kv_dtype": args.kv_dtype, "budget_bytes": budget}
            plan = MusePlan(pack, context, **options)
            if not tokens:
                result["plan"] = plan.describe()
            else:
                with (
                    muse_runner(args.compiler, cache=not args.no_driver_cache) as (runner, driver),
                    MetalMuse(pack, runner, context, **options) as model,
                ):
                    if chat:
                        result = chat.complete_prompt(model, tokens, count)
                    else:
                        result["tokens"] = model.generate(tokens, count)
                    result["metal_launches"] = model.launches
                    if args.stats:
                        result.update(driver=driver, plan=model.plan.describe(), counters=model.counters(),
                                      timing=model.last_generation, memory=model.memory())
        print(json.dumps(result, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

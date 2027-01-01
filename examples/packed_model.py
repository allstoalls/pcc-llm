"""Inspect local weights or run Muse, Flash 1214 or Qwen4 on Apple silicon."""

import argparse
import json
import sys
from collections import Counter

from pcc_llm.experts import ExpertCache
from pcc_llm.muse import MuseLayout
from pcc_llm.muse_options import DEFAULT_BATCH_SIZE, DEFAULT_KV_DTYPE, add_inference_options
from pcc_llm.packs import open_pack


def describe(pack):
    result = {
        "format": pack.format,
        "architecture": pack.architecture,
        "tensors": len(pack.weights),
        "encodings": dict(Counter(w.encoding for w in pack.weights.values())),
        "indexed_tensor_bytes": sum(w.span.size for w in pack.weights.values()),
    }
    if pack.architecture == "qwen4exp" and pack.format == "GGUF":
        from pcc_llm.qwen4 import describe_qwen4
        result.update(describe_qwen4(pack))
    elif pack.format == "Strata":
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


def _flash(parser, args, pack):
    from pcc_llm.flash_layout import VOCAB
    from pcc_llm.flash_metal import FlashSession
    from pcc_llm.flash_tokenizer import FlashTokenizer
    from pcc_llm.muse_driver import flash_runner

    if args.chat or args.reasoning_effort or args.buffer_mib is not None or args.compiler != "pcc1":
        parser.error("Flash uses pcc1 with --prompt or --tokens and --cache-gib")
    tok = FlashTokenizer(pack.metadata)
    if len(tok.pieces) != VOCAB:
        parser.error("Flash tokenizer and embedding sizes differ")
    tokens = tok.chat(args.prompt) if args.prompt is not None else args.tokens
    if not tokens:
        parser.error("Flash requires --prompt or --tokens")
    if args.encode_only:
        return {"tokens": tokens}
    count = args.count if args.count is not None else (1 if args.tokens else 256)
    context = args.context if args.context is not None else 4608
    if count < 1 or len(tokens)+count > context or not 1 <= context <= 4608:
        parser.error("Flash needs room for input and output in at most 4608 tokens")
    batch = min(len(tokens), 4096) if args.batch_size is None else args.batch_size
    budget = args.cache_gib
    if not 1 <= batch <= 4096 or (budget is not None and not 1 <= budget <= 48):
        parser.error("Flash needs --batch-size 1..4096 and --cache-gib 1..48")
    if any(not 0 <= t < VOCAB for t in tokens):
        parser.error("invalid Flash token ID")
    with (
        flash_runner(cache=not args.no_driver_cache, hybrid=args.hybrid) as (runner, driver),
        FlashSession(pack, context=context, batch=batch, cache_gib=budget,
                     runner=runner, hybrid=args.hybrid) as session,
    ):
        def emit(token):
            sys.stdout.buffer.write(tok.pieces[token])
            sys.stdout.buffer.flush()

        ids, stats = session.generate(tokens, count, on_token=emit if args.stream else None)
        result = {"tokens": ids}
        if args.prompt is not None:
            result["message"] = {"role": "assistant", "content": tok.decode(ids)}
        if args.stats:
            result.update(driver=driver, timing=stats, cache_gib=session.engine.cache_gib)
        return result


def _qwen4(args, pack):
    from pcc_llm.qwen4_metal import generate
    from pcc_llm.qwen4 import Qwen4Tokenizer, describe_qwen4

    if (args.compiler != "pcc1" or args.hybrid or args.kv_dtype or args.batch_size not in (None, 1)
            or args.cache_gib is not None):
        raise ValueError("Qwen4 requires pcc1 and batch size 1. Omit --hybrid, --kv-dtype and --cache-gib.")
    info = describe_qwen4(pack)
    tok = Qwen4Tokenizer(pack.metadata)
    effort = args.reasoning_effort or "off"
    if args.chat:
        request = json.load(sys.stdin)
        if not isinstance(request, dict) or request.keys() - {"messages", "reasoning_effort"}:
            raise ValueError("expected Qwen4 messages and optional reasoning_effort")
        effort = request.get("reasoning_effort", "off")
        ids = tok.chat(request.get("messages"), effort)
    elif args.prompt is not None:
        ids = tok.chat([{"role": "user", "content": args.prompt}], effort)
    elif args.tokens:
        ids = args.tokens
    else:
        raise ValueError("Qwen4 generation requires --prompt, --chat or --tokens")
    if args.encode_only:
        if args.tokens:
            raise ValueError("--encode-only requires --chat or --prompt")
        return {"tokens": ids}

    def emit(token):
        sys.stdout.buffer.write(tok.pieces[token])
        sys.stdout.buffer.flush()

    default_count = 1 if args.tokens else 256
    output, timing = generate(
        pack, ids, args.count if args.count is not None else default_count,
        context=2048 if args.context is None else args.context,
        cache=not args.no_driver_cache, buffer_mib=args.buffer_mib, on_token=emit if args.stream else None,
    )
    result = {"tokens": output, "backend": "pcc1-metal"}
    if not args.tokens:
        message = {"role": "assistant"}
        text = tok.decode(output)
        if effort != "off":
            reasoning, _, text = text.partition("</think>")
            message["reasoning_content"] = reasoning
        message["content"] = text
        result["message"] = message
    if args.stats:
        result.update(timing=timing, model=info)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from pcc_llm.qwen4 import model_parts

    parser.add_argument("parts", nargs="+", help="model files, GGUF folder, first shard or qwen4")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokens", type=int, nargs="+", help="run these raw token IDs")
    mode.add_argument("--prompt", help="user message")
    mode.add_argument("--chat", action="store_true", help="read a Muse or Qwen4 chat JSON object on stdin")
    parser.add_argument("--reasoning-effort", choices=("off", "low", "medium", "high", "xhigh"),
                        help="reasoning effort for --prompt (Muse defaults to low, Qwen4 to off)")
    parser.add_argument("--encode-only", action="store_true", help="render and encode without a GPU")
    parser.add_argument("--count", type=int, help="maximum new tokens")
    add_inference_options(parser, flash=True)
    parser.set_defaults(batch_size=None, kv_dtype=None)
    parser.add_argument("--stream", action="store_true", help="stream Flash or Qwen4 text on stdout, stats on stderr")
    parser.add_argument("--hybrid", action="store_true", help="enable experimental NEON and Metal Flash prefill")
    parser.add_argument("--cache-gib", type=int, help="Flash expert slots including staging (default automatic)")
    parser.add_argument("--no-driver-cache", action="store_true", help="rebuild the driver for this invocation")
    parser.add_argument("--context", type=int, help="context size in tokens (Muse also accepts it for planning)")
    parser.add_argument("--buffer-mib", type=int, help="limit Metal buffers, including Qwen4 weight mappings")
    parser.add_argument("--stats", action="store_true", help="include timings and model-specific counters")
    args = parser.parse_args()
    if args.reasoning_effort is not None and args.prompt is None:
        parser.error("--reasoning-effort requires --prompt. For --chat set reasoning_effort in the request.")
    try:
        parts = model_parts(args.parts)
    except ValueError as exc:
        parser.error(str(exc))
    with open_pack(*parts) as pack:
        if pack.architecture == "qwen4exp" and pack.format == "GGUF":
            if args.stream and (args.encode_only or (not args.chat and args.prompt is None)):
                parser.error("--stream requires Qwen4 --prompt or --chat")
            try:
                if args.prompt is not None or args.chat or args.tokens or args.encode_only:
                    result = _qwen4(args, pack)
                else:
                    result = describe(pack)
            except (ValueError, RuntimeError, OSError) as exc:
                parser.error("\n".join([str(exc), *getattr(exc, "__notes__", [])]))
            if args.stream:
                print()
                if args.stats:
                    print(json.dumps(result["timing"]), file=sys.stderr)
            else:
                print(json.dumps(result, ensure_ascii=False))
            return
        if args.reasoning_effort == "off":
            parser.error("--reasoning-effort off requires Qwen4")
        if args.stream and (args.prompt is None or args.encode_only or pack.architecture != "deepseek41"):
            parser.error("--stream requires a Flash --prompt")
        if pack.architecture == "deepseek41" and (args.prompt is not None or args.tokens or args.chat):
            if args.kv_dtype is not None:
                parser.error("--kv-dtype only applies to Muse")
            result = _flash(parser, args, pack)
            if args.stream:
                print()
                if args.stats:
                    print(json.dumps({"driver": result["driver"], "timing": result["timing"],
                                      "cache_gib": result["cache_gib"]}), file=sys.stderr)
            else:
                print(json.dumps(result, sort_keys=True, ensure_ascii=False))
            return
        if args.hybrid:
            parser.error("--hybrid requires Flash generation")
        if args.cache_gib is not None:
            parser.error("--cache-gib requires Flash generation")
        if args.batch_size is None:
            args.batch_size = DEFAULT_BATCH_SIZE
        args.kv_dtype = args.kv_dtype or DEFAULT_KV_DTYPE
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

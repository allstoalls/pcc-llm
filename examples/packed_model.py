"""Inspect ordered local parts or run a Muse token prompt on Apple silicon."""

import argparse
import json
import tempfile
from collections import Counter

from pcc_llm.experts import ExpertCache
from pcc_llm.muse import Muse, MuseLayout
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
    parser.add_argument("--tokens", type=int, nargs="+", help="run these Muse token IDs")
    parser.add_argument("--count", type=int, default=1, help="maximum new tokens")
    args = parser.parse_args()
    with open_pack(*args.parts) as pack:
        result = describe(pack)
        if args.tokens:
            from pcc.gpu_runtime.metal_host import build_packet_runner

            from pcc_llm.packed_metal import MetalMatvec

            if pack.architecture != "muse-glimmer" or args.count < 1:
                parser.error("generation requires Muse Glimmer and a positive token count")
            with tempfile.TemporaryDirectory() as work:
                matvec = MetalMatvec(build_packet_runner(work))
                model = Muse(pack, matvec, len(args.tokens) + args.count)
                result["tokens"] = model.generate(args.tokens, args.count)
                result["metal_launches"] = matvec.launches
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

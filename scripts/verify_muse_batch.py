"""Compare split and unsplit Metal prompts to offline reference logits."""

import argparse
import json
import math
import struct
import tempfile

from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.packs import open_pack
from scripts.verify_muse_sequence import logits_digest


def split_cases(length, count, max_prefix=None):
    """Each pair is a distinct prefix length and a split before its final chunk."""
    if max_prefix is not None:
        if not 1 <= max_prefix <= length <= 128:
            raise ValueError("prefix limit exceeds reference bounds")
        length = max_prefix
    if not 1 <= length <= 128 or not 1 <= count <= length * (length+1) // 2:
        raise ValueError("not enough distinct prefix splits for the requested cases")
    if count == 1:
        return [(length, 0)]
    pairs = [(n, cut) for n in range(1, length+1) for cut in range(n)]
    return [pairs[i * (len(pairs)-1) // (count-1)] for i in range(count)]


def check(model, tokens, rows, cases, atol, max_prefix=None):
    def compare(actual, index):
        token, logits = actual
        expected = rows[index]
        if not all(math.isfinite(v) for v in logits):
            raise AssertionError("nonfinite device output")
        error = max(abs(x-y) for x, y in zip(logits, expected, strict=True))
        reference = expected.index(max(expected))
        if error > atol or token != reference:
            raise AssertionError((index, token, reference, error, atol))
        return token, error, logits_digest(logits)

    results = []
    for end, cut in split_cases(len(tokens), cases, max_prefix):
        model.reset()
        before = model.counters()
        if cut:
            model.prefill(tokens[:cut], project_last=False)
        token, error, digest = compare(model.prefill(tokens[cut:end], logits=True), end-1)
        record = {"length": end, "split": cut, "token": token, "error": error, "logits_sha256": digest}
        if end < len(tokens):
            # Teacher-force the next real prompt token, testing the very first
            # decode after the batch without changing the reference sequence.
            choice, step_error, step_digest = compare(model.step(tokens[end], logits=True), end)
            record.update(decode_token=choice, decode_error=step_error, decode_logits_sha256=step_digest)
        record.update(batches=model.batches-before["batches"],
                      command_buffers=model.command_buffers-before["command_buffers"])
        results.append(record)
    return results


def load_reference(path, pack):
    with open(path, "rb") as stream:
        info = json.loads(stream.readline(4096))
        if (info["model_bytes"] != pack.sources[0].size
                or info["layers"] != pack.metadata["muse-glimmer.block_count"]
                or info["vocab"] != pack.weights["output.weight"].shape[0]):
            raise ValueError("incompatible Muse reference")
        tokens = info["tokens"]
        if not isinstance(tokens, list) or not 1 <= len(tokens) <= 128:
            raise ValueError("invalid reference length")
        size = len(tokens)*info["vocab"]*4
        if size > 128 << 20:
            raise ValueError("oversized Muse reference")
        raw = stream.read(size+1)
        if len(raw) != size:
            raise ValueError("wrong reference size")
        rows = list(struct.iter_unpack(f"<{info['vocab']}f", raw))
        if any(not math.isfinite(x) for row in rows for x in row):
            raise ValueError("nonfinite reference logits")
        return tokens, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("reference", help="local output of scripts.muse_reference")
    parser.add_argument("--cases", type=int, default=1)
    parser.add_argument("--max-prefix", type=int,
                        help="limit prompt lengths while retaining the next reference row for decode")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--kv-dtype", choices=("f32", "f16"), default="f32")
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("expected a finite nonnegative tolerance")
    with open_pack(args.model) as pack, tempfile.TemporaryDirectory() as work:
        tokens, rows = load_reference(args.reference, pack)
        split_cases(len(tokens), args.cases, args.max_prefix)
        runner = build_muse_runner(work, compiler=None)
        with MetalMuse(pack, runner, len(tokens), batch_size=args.batch_size, kv_dtype=args.kv_dtype) as model:
            results = check(model, tokens, rows, args.cases, args.atol, args.max_prefix)
            print(json.dumps({"plan": model.plan.describe(), "counters": model.counters(),
                              "atol": args.atol, "cases": results}))


if __name__ == "__main__":
    main()

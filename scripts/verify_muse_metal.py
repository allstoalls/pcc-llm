"""Exercise real local Muse text metadata with synthetic transition weights."""

import argparse
import json
import tempfile
from pathlib import Path

from pcc_llm.muse_chat import MuseChat
from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.packs import open_pack
from scripts.pack_fixture import muse_chat_image


def verify(metadata):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "transitions.gguf"
        path.write_bytes(muse_chat_image(metadata))
        runner = build_muse_runner(work, compiler=None)
        with open_pack(path) as pack, MetalMuse(pack, runner, 512, batch_size=8, kv_dtype="f32") as model:
            chat = MuseChat(pack.metadata)
            messages = [{"role": "system", "content": "请简洁回答。"},
                        {"role": "user", "content": "你好，PCC！"}]
            options = {"current_date": "2026-12-28", "reasoning_effort": "low"}
            first = chat.complete(model, messages, 12, **options)
            turns = messages + [first["message"], {"role": "user", "content": "再来一次"}]
            second = chat.complete(model, turns, 12, **options)
            for reply in (first, second):
                if (reply["message"] != {"role": "assistant", "content": "好"}
                        or reply["finish_reason"] != "stop" or reply["usage"]["completion_tokens"] != 5):
                    raise AssertionError("unexpected transition or stop")
            if model.reused != first["usage"]["total_tokens"] - 1:
                raise AssertionError("retained prefix did not match replayed chat")
            return {"weights": "synthetic transitions", "turns": [first, second],
                    "reused": model.reused, "metal_launches": model.launches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    args = parser.parse_args()
    with open_pack(args.model) as source:
        print(json.dumps(verify(source.metadata), ensure_ascii=False))

"""Optional native check with the pinned tokenizer and a tiny synthetic transformer."""

import json
import os

import pytest

from scripts.coder_fixture import tiny_checkpoint


PROGRAM = """\
from pcc_llm import chat_engine
from pcc_llm.coder_engine import CoderEngine


def main() -> None:
    model = CoderEngine({config!r}, {path!r}, 64, tokenizer_dir={directory!r})
    try:
        opened = chat_engine.chat_open(model, "coder", {request!r})
        print("prompt", " ".join([str(t) for t in opened.tokens]))
        with open({output!r}, "wb") as out:
            chat_engine.chat_stream(model, opened, "id", 2, out.write)
    finally:
        model.close()


main()
"""


@pytest.mark.metal
@pytest.mark.bf16
@pytest.mark.coder_files
@pytest.mark.xdist_group(name="metal")
def test_native_coder_template_and_constrained_answer(tmp_path, run_on_metal):
    directory = os.path.abspath(os.environ["PCC_CODER_TOKENIZER"])
    config, path, _ = tiny_checkpoint(
        tmp_path, text_vocab=dict(vocab_size=32256, max_position_embeddings=64,
                                  bos_token_id=32013, eos_token_id=32021),
    )
    output = tmp_path / "events"
    request = json.dumps(dict(
        model="coder", messages=[dict(role="system", content="Write code."), dict(role="user", content="你好")],
        stream=True, max_tokens=5, stream_options=dict(include_usage=True),
        response_format=dict(type="json_schema", json_schema=dict(name="quote", schema={"enum": ["!"]})),
    )).encode()
    program = PROGRAM.format(config=config, path=path, directory=directory, request=request, output=str(output))
    # Prompt IDs from Transformers 4.57.3 with tokenizers 0.22.2.
    run_on_metal("coder_chat", program, "prompt 32013 9083 2974 13 13518 3649 3475 25 185 1367 1248 185 13518 21289 25 185")
    data = output.read_bytes().split(b"\n\n")
    assert data[-2:] == [b"data: [DONE]", b""]
    records = [json.loads(item[6:]) for item in data[:-2]]
    assert records[-2]["choices"][0]["finish_reason"] == "stop"
    assert records[-1]["usage"]["prompt_tokens"] == 16
    text = "".join(r["choices"][0]["delta"].get("content", "") for r in records[:-1])
    assert json.loads(text) == "!"

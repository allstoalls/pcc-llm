"""The compiled loopback server on a synthetic checkpoint, with a LANES oracle.

This test needs the optional gateway sources. The listener, scheduler, engine
and response iterator all run in the compiled process on one gateway carrier.
"""

import http.client
import json
from pathlib import Path
import socket
import struct
import subprocess
import time

import pytest

from pcc_llm import chat, llama2c, llama2c_oracle, llama2c_tokenizer, trace


def _post(client, budget, schema=None):
    body = dict(model="tiny", stream=True, messages=[dict(role="user", content="hi")],
                max_tokens=budget, stream_options={"include_usage": True})
    if schema is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "result", "schema": schema}}
    client.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    return client.getresponse()


def _connect(process, port):
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            client.connect()
            return client
        except ConnectionRefusedError:
            client.close()
            time.sleep(0.05)
    pytest.fail(f"engine did not start, exit status {process.poll()}")


def _exercise(process, port, identity, config, data, tokenizer):
    client = _connect(process, port)
    slow = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        client.request("GET", "/v1/models")
        models = client.getresponse()
        expected = chat.models_body("tiny", config.seq_len, config.seq_len - 1, identity, "pcc-inprocess")
        assert models.status == 200 and models.read() == expected
        overflow = _post(client, config.seq_len)
        prompt = tokenizer.encode("hi", True, False)
        assert overflow.status == 400
        assert overflow.read() == chat.error_body(chat.context_error(config.seq_len, len(prompt), config.seq_len))

        # Force a long answer on the byte vocabulary. Stop reading after the
        # initial event and request another stream on the existing connection.
        slow.connect()
        slow.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        held = _post(slow, 1000, {"enum": ["x" * 990]})
        assert held.status == 200 and held.readline().startswith(b"data: ")
        busy = _post(client, 4)
        assert busy.status == 503 and json.loads(busy.read())["error"]["code"] == "engine_busy"
        held.close()
        slow.close()

        deadline = time.monotonic() + 5
        while True:
            answer = _post(client, 4)
            wire = answer.read()
            if answer.status != 503:
                break
            assert json.loads(wire)["error"]["code"] == "engine_busy"
            assert time.monotonic() < deadline, "engine slot still held after disconnect"
            time.sleep(0.05)
        assert answer.status == 200 and answer.chunked
        first = json.loads(wire.split(b"\n", 1)[0][6:])
        stream = chat.ChatStream(first["id"], first["created"], "tiny", identity, True)
        oracle = llama2c_oracle.Oracle.from_bytes(data, llama2c_oracle.LANES)
        tokens, _ = oracle.generate(prompt, len(prompt) + 3)
        assert len(tokens) == 4 and llama2c.BOS not in tokens
        events = stream.start()
        for prev, token in zip(prompt[-1:] + tokens, tokens):
            events += stream.piece(tokenizer.decode(prev, token))
        assert wire == events + stream.finish("length", len(prompt), 4)
    finally:
        slow.close()
        client.close()


@pytest.mark.metal
@pytest.mark.gateway
@pytest.mark.xdist_group(name="metal")
def test_native_loopback_chat(tmp_path, build_on_metal):
    import pcc_gateway

    entry = Path(__file__).resolve().parents[2] / "examples" / "serve.py"
    gateway = Path(pcc_gateway.__file__).resolve().parents[1]
    binary, env = build_on_metal("serve", entry.read_text(), extra_sites=[gateway])
    pieces = [b"unk", b"bos", b"eos"] + [b"<0x%02X>" % byte for byte in range(256)] + [b" "]
    config = llama2c.Config(48, 128, 2, 6, 2, len(pieces), 1024, False)
    data = llama2c.synthetic_checkpoint(config, llama2c.SYNTHETIC_SEED)
    checkpoint = tmp_path / "tiny.bin"
    checkpoint.write_bytes(data)
    path = tmp_path / "tokenizer.bin"
    path.write_bytes(struct.pack("<i", 6) + b"".join(struct.pack("<fi", 0.0, len(p)) + p for p in pieces))
    tokenizer = llama2c_tokenizer.load_tokenizer(str(path), config.vocab_size)
    identity = trace.Identity(trace.file_sha256(str(checkpoint)), trace.file_sha256(str(path)), "pcc-llm-engine-1")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with subprocess.Popen([binary, "tiny", checkpoint, path, str(port)], env=env, cwd=tmp_path) as process:
        try:
            _exercise(process, port, identity, config, data, tokenizer)
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                pytest.fail("gateway did not drain on SIGTERM")
        assert process.returncode == 0

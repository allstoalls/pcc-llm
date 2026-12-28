"""Test the local Strata HTTP implementation with its scripted engine.

The ten names in Strata README 464a7bde are protocol fixtures only. Success
means that IDs, messages and responses round-trip, never pack qualification.
"""

from pathlib import Path
import sys

from pcc_llm.strata import StrataClient, StrataError

MODELS = [
    "DeepSeek-V4.1-Flash-1214", "Meta Muse-Glimmer 1.5 30B", "Mistral 5 NemoChonk Nano",
    "Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Tencent Hy4-Flash", "Ling 3.2 Air",
    "Qwen3.6-35B-A3B", "Ornith-1.5-35B-A3B", "Inkling 2 Mini",
]


def verify_templates(terminal: Path, server, template_class) -> None:
    """Exercise upstream family renderers. ByteTokenizer also recognizes its test control IDs."""
    profiles = [
        (MODELS[0], "deepseek41", "serve/fixtures/deepseek41", "dsv41"),
        (MODELS[2], "nemochonk", "tests/data/nemochonk", "nemochonk"),
        (MODELS[3], "qwen4", "tests/data/qwen4", ""),
        (MODELS[4], None, "serve", ""),
        (MODELS[5], "hy4", "tests/data/hy4", "hy4"),
        (MODELS[6], "ling32", "tests/data/ling32", "ling32"),
        (MODELS[9], "inkling2", "tests/data/inkling", "inkling"),
    ]
    for name, family, relative, flag in profiles:
        tok = server.ByteTokenizer()
        backend = server.MockEngine(tok, "unused", max_context=32768)
        if flag:
            setattr(backend, flag + "_engine", True)
        template = template_class(terminal / relative / "chat_template.jinja")
        service = server.Service(backend, tok, template, model_name=name)
        service.set_family(family)
        listener = server.serve(service, host="127.0.0.1", port=0)
        try:
            client = StrataClient(listener.server_address[1])
            messages = [dict(role="user", content="alpha-123"), dict(role="assistant", content="beta-456"),
                        dict(role="user", content="gamma-789")]
            result = client.tokenize(dict(model=name, messages=messages))
            rendered = client.detokenize(name, result["tokens"])
            assert rendered.index("alpha-123") < rendered.index("beta-456") < rendered.index("gamma-789")
            assert result["tokens"] == tok.encode(rendered, parse_special=True)
            print(f"Strata template with ByteTokenizer: {name} OK")
        finally:
            listener.shutdown()
            listener.server_close()


def verify(root: Path, legacy: bool = False) -> None:
    terminal = root.resolve() / "terminal"
    sys.path.insert(0, str(terminal))
    from serve import server
    from serve.frontend import ChatTemplate

    assert Path(server.__file__).resolve() == terminal / "serve" / "server.py"
    tok = server.ByteTokenizer()
    reply = "verified 本地"
    backend = server.MockEngine(tok, "</think>\n\n" + reply, max_context=4096)
    template = ChatTemplate(terminal / "serve" / "chat_template.jinja")
    service = server.Service(backend, tok, template, model_name="strata-scripted-test")
    service.aliases = MODELS[:]
    service.strict_model = True
    listener = server.serve(service, host="127.0.0.1", port=0)
    try:
        client = StrataClient(listener.server_address[1])
        models = {item["id"]: item for item in client.models()}
        assert all(models[name]["context_length"] == 4096 for name in MODELS)
        for name in MODELS:
            request = dict(model=name, messages=[dict(role="user", content="Test 你好")], max_tokens=64)
            answer = client.chat(request)
            assert answer["model"] == name
            assert answer["choices"][0]["message"]["content"] == reply, answer
            if not legacy:
                plain = client.tokenize(dict(model=name, prompt="code 测试"))
                assert plain["max_model_len"] == 4096
                assert client.detokenize(name, plain["tokens"]) == "code 测试"
                rendered = client.tokenize(request)
                assert rendered["count"] == answer["usage"]["prompt_tokens"]
            chunks = []
            client.chat(dict(request, stream=True), chunks.append)
            assert all(chunk["model"] == name for chunk in chunks)
            text = "".join(choice["delta"].get("content", "") for c in chunks for choice in c["choices"])
            assert text == reply, chunks
            assert any(c.get("usage", {}).get("total_tokens", 0) > 0 for c in chunks)
            print(f"MockEngine alias: {name} OK")
        if legacy:
            try:
                client.tokenize(dict(model=MODELS[0], prompt="legacy"))
            except StrataError as error:
                assert error.code == "unsupported" and error.status == 404
            else:
                raise AssertionError("unexpected legacy token API")
        print("Strata token API:", "legacy 404 verified" if legacy else "verified")
        try:
            client.chat(dict(request, model="not-advertised"))
        except StrataError as error:
            assert error.code == "model_not_found"
        else:
            raise AssertionError("model substitution")
    finally:
        listener.shutdown()
        listener.server_close()
    if not legacy:
        verify_templates(terminal, server, ChatTemplate)
    try:
        client.models()
    except StrataError as error:
        assert error.code == "model_unavailable"
    else:
        raise AssertionError("a stopped engine must be unavailable")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--legacy"):
        raise ValueError("expected the path to a Strata checkout and optional --legacy")
    verify(Path(sys.argv[1]), len(sys.argv) == 3)

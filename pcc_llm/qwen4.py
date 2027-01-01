"""Local Qwen4-35B-A3B GGUF discovery, byte BPE and text turns."""

import hashlib
import re
import unicodedata
from pathlib import Path

from .byte_bpe import ByteBPE, _alphabet, _whitespace


_SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
_CONTRACTION = re.compile(r"'(?:s|t|re|ve|m|ll|d)", re.IGNORECASE)
EFFORTS = ("off", "low", "high", "xhigh")
# Text subset of the Atomic Chat AD-Q6_K template. Never execute GGUF-supplied code.
TEMPLATE_SHA256 = "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f"


def model_parts(parts):
    """Expand the standard numbered GGUF convention without reading weights."""
    if len(parts) != 1:
        return parts
    first = Path(parts[0]).expanduser()
    if str(first) == "qwen4" and not first.exists():
        models = Path.home() / "Library/Application Support/Atomic Chat/data/llamacpp/models/AtomicChat"
        found = [p for p in models.glob("Qwen4-35B-A3B-Uncensored-*") if p.is_dir()]
        if len(found) != 1:
            raise ValueError("expected one Atomic Chat Qwen4 download, supply a model folder or first shard")
        first = found[0]
    if first.is_dir():
        choices = []
        for path in sorted(first.glob("*.gguf")):
            if path.name.lower().startswith("mmproj"):
                continue
            match = _SHARD.fullmatch(path.name)
            if not match or match[2] == "00001":
                choices.append(path)
        if len(choices) != 1:
            raise ValueError("expected one GGUF model in this folder, supply the first shard instead")
        first = choices[0]
    match = _SHARD.fullmatch(first.name)
    if not match:
        return (first,)
    stem, start, total = match.groups()
    if start != "00001" or not 1 <= int(total) <= 1024:
        raise ValueError("supply the first numbered GGUF shard")
    files = tuple(first.with_name(f"{stem}-{i:05}-of-{total}.gguf") for i in range(1, int(total)+1))
    for path in files:
        if not path.is_file():
            raise ValueError(f"missing GGUF shard {path.name}")
    return files


def describe_qwen4(pack):
    meta = pack.metadata
    layers = 40
    if (pack.architecture != "qwen4exp" or meta.get("qwen4exp.block_count") != 41
            or meta.get("qwen4exp.nextn_predict_layers") != 1
            or not isinstance(meta.get("tokenizer.ggml.tokens"), list)
            or meta.get("qwen4exp.embedding_length") != 2048
            or meta.get("qwen4exp.expert_count") != 256
            or meta.get("qwen4exp.expert_used_count") != 8
            or meta.get("tokenizer.ggml.pre") != "qwen4"):
        raise ValueError("expected the Qwen4-35B-A3B qwen4exp text model")
    ple = pack.weights.get("per_layer_token_embd.weight")
    if ple is None or len(ple.shape) != 2 or ple.shape[1] != 128:
        raise ValueError("missing or invalid Qwen4 PLE table")
    for layer in range(layers):
        for name, shape in (("gate", (256, 512, 2048)), ("up", (256, 512, 2048)),
                            ("down", (256, 2048, 512))):
            key = f"blk.{layer}.ffn_{name}_exps.weight"
            if key not in pack.weights or pack.weights[key].shape != shape:
                raise ValueError(f"missing or invalid Qwen4 tensor {key}")
    return dict(layers=layers, experts=256, experts_per_token=8, ple_bytes=ple.span.size,
                vocab=len(meta["tokenizer.ggml.tokens"]), shards=len(pack.sources))


def _split(text):
    # Qwen4 uses the Qwen3.5 pre-tokenizer. Marks may continue words, and
    # a number always occupies a single code point.
    kinds = [unicodedata.category(c)[0] for c in text]
    i, n = 0, len(text)
    while i < n:
        suffix = _CONTRACTION.match(text, i)
        if suffix:
            j = suffix.end()
        elif kinds[i] == "N":
            j = i+1
        elif kinds[i] in "LM" or (text[i] not in "\r\n" and i+1 < n and kinds[i+1] in "LM"):
            j = i+1
            while j < n and kinds[j] in "LM":
                j += 1
        else:
            j = i + int(text[i] == " ")
            start = j
            while j < n and not _whitespace(text[j]) and kinds[j] not in "LMN":
                j += 1
            if j > start:
                while j < n and text[j] in "\r\n":
                    j += 1
            else:
                j = newline = i
                while j < n and _whitespace(text[j]):
                    j += 1
                    if text[j-1] in "\r\n":
                        newline = j
                if newline > i:
                    j = newline
                elif j < n and j-i > 1:
                    j -= 1
        yield text[i:j]
        i = j


class Qwen4Tokenizer(ByteBPE):
    def __init__(self, meta):
        def get(name):
            return meta.get("tokenizer.ggml."+name)

        if get("pre") != "qwen4" or get("model") != "gpt2":
            raise ValueError("expected Qwen4 byte BPE")
        vocab, kinds, merges = get("tokens"), get("token_type"), get("merges")
        if not all(isinstance(v, list) for v in (vocab, kinds, merges)) or len(vocab) != len(kinds):
            raise ValueError("invalid Qwen4 vocabulary")
        self.template = meta.get("tokenizer.chat_template")
        self.controls, self.whole, ids = {}, {}, {}
        self.pieces = []
        self.byte_ids = [-1]*256
        alphabet = _alphabet()
        for i, (text, kind) in enumerate(zip(vocab, kinds)):
            if not isinstance(text, str) or not text or text in ids or text in self.controls:
                raise ValueError("duplicate or empty Qwen4 token")
            if kind in (3, 5):
                if kind == 3:
                    self.controls[text] = i
                self.pieces.append(text.encode())
                continue
            if kind != 1:
                raise ValueError("unsupported Qwen4 token type")
            try:
                data = bytes(alphabet[c] for c in text)
            except KeyError as exc:
                raise ValueError("invalid Qwen4 byte alphabet") from exc
            self.pieces.append(data)
            self.whole[data] = ids[text] = i
            if len(data) == 1:
                self.byte_ids[data[0]] = i
        if -1 in self.byte_ids:
            raise ValueError("incomplete Qwen4 byte alphabet")
        self.rules = {}
        for rank, merge in enumerate(merges):
            try:
                left, right = merge.split(" ")
                self.rules[ids[left], ids[right]] = rank, ids[left+right]
            except (KeyError, ValueError) as exc:
                raise ValueError("invalid Qwen4 merge") from exc
        if (not {"<|im_start|>", "<|im_end|>", "<think>", "</think>"} <= self.controls.keys()
                or get("eos_token_id") != self.controls["<|im_end|>"]):
            raise ValueError("invalid Qwen4 chat markers")

    def encode(self, text):
        result = []
        for part in _split(text):
            data = part.encode()
            if data in self.whole:
                result.append(self.whole[data])
            else:
                result.extend(self._merge(data))
        return result

    def chat(self, messages, effort="off"):
        if (not isinstance(self.template, str)
                or hashlib.sha256(self.template.encode()).hexdigest() != TEMPLATE_SHA256):
            raise ValueError("unsupported Qwen4 text template")
        if effort not in EFFORTS:
            raise ValueError("Qwen4 reasoning effort must be off, low, high or xhigh")
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected nonempty Qwen4 messages")
        ctrl = self.controls
        start, end = ctrl["<|im_start|>"], ctrl["<|im_end|>"]
        think, close = ctrl["<think>"], ctrl["</think>"]
        ids = [start, *self.encode(f"system\nReasoning effort is set to {effort}."), end, *self.encode("\n")]
        for message in messages:
            if not isinstance(message, dict) or message.keys() - {"role", "content", "reasoning_content"}:
                raise ValueError("expected a Qwen4 text message")
            role = message.get("role")
            content = message.get("content")
            reasoning = message.get("reasoning_content", "")
            if (role not in ("system", "developer", "user", "assistant") or not isinstance(content, str)
                    or not isinstance(reasoning, str) or (role != "assistant" and reasoning)):
                raise ValueError("invalid Qwen4 role or text content")
            role = "system" if role == "developer" else role
            ids.append(start)
            # Only the template may insert control IDs. Even literal role
            # delimiters in user text must be encoded as ordinary bytes.
            if role == "assistant":
                ids.extend(self.encode("assistant\n"))
                ids.extend([think, *self.encode(reasoning.strip()), close, *self.encode(content.strip())])
            else:
                ids.extend(self.encode(role+"\n"+content))
            ids.extend([end, *self.encode("\n")])
        ids.extend([start, *self.encode("assistant\n"), think])
        if effort == "off":
            ids.append(close)
        return ids

    def decode(self, ids):
        if any(type(i) is not int or not 0 <= i < len(self.pieces) for i in ids):
            raise ValueError("invalid Qwen4 token")
        return b"".join(self.pieces[i] for i in ids).decode(errors="replace")

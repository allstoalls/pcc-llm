"""Muse Glimmer 1.5 text chat. Treat embedded Jinja as data, never as code."""

import hashlib
import html
import json
import re
from datetime import date

from .muse_tokenizer import MuseTokenizer

TEMPLATE_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
_STRENGTH = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_TODAY = object()
_START, _MESSAGE, _EOM, _EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"


def _literal_output(template, macro):
    # Only the verified template reaches this function. Reuse the model's
    # own instructional prose, including whitespace, without evaluating Jinja.
    body = template.split("macro " + macro + "(")[1].split("endmacro")[0]
    lines = re.findall(r"\{\{- '((?:[^'\\]|\\.)*)' -\}\}", body)
    return [line.replace("\\n", "\n").replace("\\'", "'") for line in lines]


def _esc(text):
    return text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _header(text):
    return _esc(text).replace("\n", " ").replace("\r", " ")


def _attr(text):
    return html.escape(_header(text)).replace("&#x27;", "&#39;")


def _json(obj):
    return _esc(json.dumps(obj, ensure_ascii=False, allow_nan=False))


def _content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return _esc(content)
    if not isinstance(content, list):
        raise TypeError("expected text or text parts")
    result = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in ("text", "input_text", "output_text"):
            raise ValueError("Muse text inference accepts only text parts")
        result.append(_esc(part.get("text", "")))
    return "".join(result)


def _function_line(fn, name, deferred, names_only):
    desc = fn.get("description") or ""
    if deferred:
        desc = ("" if names_only else desc + " ") + "[deferred: use tool_search to load full schema]"
        return _json({"name": name, "description": desc, "defer_loading": True})
    schema = dict(fn.get("parameters") or {"type": "object", "properties": {}})
    schema.setdefault("additionalProperties", False)
    return _json({"name": name, "description": desc, "parameters": schema})


def _tool_sections(tools, names_only):
    metadata, functions, recipients = [], [], set()
    loose = False
    for tool in tools:
        if tool.get("type") != "namespace":
            fn = tool.get("function", tool)
            if not loose:
                metadata.append(_json({"name": "", "description": ""}))
                recipients.add(f"[func_name] (e.g., {fn['name']})")
                loose = True
            functions.append(_function_line(fn, fn["name"], fn.get("defer_loading"), names_only))
            continue
        name = tool["name"]
        recipients.add(name + ".*")
        desc = tool.get("description") or ""
        deferred = tool.get("defer_loading")
        info = {"name": name, "description": desc}
        if deferred:
            info["description"] = ("[deferred: use tool_search to load descriptions and schemas]"
                                   if names_only else (desc + " " if desc else "")
                                   + "[deferred: use tool_search to discover functions]")
            info["has_deferred_functions"] = True
        metadata.append(_json(info))
        members = [m.get("function", m) for m in tool.get("tools") or []]
        mixed = any(fn.get("defer_loading") is not False for fn in members)
        for fn in members:
            eager = mixed and fn.get("defer_loading") is False
            if not deferred or eager or names_only:
                flag = not eager if deferred else fn.get("defer_loading")
                functions.append(_function_line(fn, name + "." + fn["name"], flag, names_only))
    schema = ("// Tool metadata\n" + "\n".join(metadata) + "\n// Function schemas"
              + "".join("\n" + line for line in functions))
    return schema, sorted(recipients)


def _call(fn):
    args = fn.get("arguments")
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise TypeError("tool arguments must be a JSON object")
    parts = ["<atem:function_calls>", f'<atem:invoke name="{_attr(fn["name"])}">']
    for key, value in args.items():
        body = _esc(value) if isinstance(value, str) else _json(value)
        parts.append(f'<atem:parameter name="{_attr(key)}">{body}</atem:parameter>')
    return "\n".join([*parts, "</atem:invoke>", "</atem:function_calls>"])


def _message(role, body, end=_EOT):
    return _START + role + _MESSAGE + body + end


def _assistant(m, end):
    result = []
    reasoning = m.get("reasoning_content") or m.get("reasoning")
    if reasoning:
        result.append(_message("assistant to=self", _esc(reasoning), _EOM))
    body = _content(m.get("content"))
    calls = m.get("tool_calls")
    if calls:
        if body:
            result.append(_message("assistant to=commentary", body, _EOM))
        for i, call in enumerate(calls):
            fn = call["function"]
            result.append(_message("assistant to=" + _header(fn["name"]), _call(fn),
                                   end if i + 1 == len(calls) else _EOM))
    elif body or not reasoning:
        recipient = m.get("recipient") or "user"
        if recipient == "user":
            end = _EOT
        elif recipient in ("self", "commentary"):
            end = _EOM
        elif m.get("end_turn") is not None:
            end = _EOT if m["end_turn"] else _EOM
        result.append(_message("assistant to=" + _header(recipient), body, end))
    return "".join(result)


class MuseChat:
    def __init__(self, metadata):
        template = metadata.get("tokenizer.chat_template")
        if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != TEMPLATE_SHA256:
            raise ValueError("unsupported Muse Glimmer chat template")
        self.tokenizer = MuseTokenizer(metadata)
        parts = _literal_output(template, "render_tool_defs")
        self.tools_before, self.tools_after = "".join(parts[:5]), "".join(parts[5:])
        self.recipients = _literal_output(template, "render_valid_recipients")

    def render(self, messages, *, add_generation_prompt=True, reasoning_effort="xhigh",
               current_date=_TODAY, cutoff_date="2026-02-28", tools=None,
               deferred_render_mode="tool_name_and_description", response_format=None):
        if current_date is _TODAY:
            current_date = date.today().isoformat()
        if reasoning_effort not in _STRENGTH:
            raise ValueError("invalid reasoning_effort")
        if deferred_render_mode not in ("tool_name_and_description", "tool_name_only"):
            raise ValueError("invalid deferred rendering mode")
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected a nonempty list of messages")
        sections = ["You are an open source large language model trained by Meta Superintelligence Labs",
                    f"Knowledge cutoff: {_header(cutoff_date)}."]
        if current_date:
            sections.append(f"Current date: {_header(current_date)}.")
        instructions = ""
        rest = messages
        if messages[0]["role"] in ("system", "developer"):
            instructions = _content(messages[0]["content"])
            for a, b in (("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"),
                         ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")):
                instructions = instructions.replace(a, b)
            if instructions:
                sections.append(instructions)
            rest = messages[1:]
        names = []
        if tools:
            schema, names = _tool_sections(tools, deferred_render_mode == "tool_name_only")
            sections.append(self.tools_before + schema + self.tools_after)
        if response_format is not None:
            if response_format.get("type") != "json_schema":
                raise ValueError("expected json_schema")
            schema = response_format["json_schema"]["schema"]
            sections.append("In your final response to the user's latest message the output must adhere "
                            "to the following json schema: " + _json(schema))
        if "reasoning strength:" not in instructions.lower():
            sections.append(f"Reasoning strength: {_STRENGTH[reasoning_effort]}.")
        r = self.recipients
        recipients = ["self", "commentary", *names, "user"]
        labels = ", ".join('"' + _header(name) + '"' for name in recipients)
        sections.append("".join(r[:3]) + (r[3] if tools else "") + r[4] + "\n# Valid recipients: " + labels + ".")
        result = ["<|begin_of_text|>", _message("system", "\n\n".join(sections))]
        call_names = {tc["id"]: tc["function"]["name"] for m in messages
                      for tc in m.get("tool_calls") or [] if tc.get("id") is not None}
        for i, m in enumerate(rest):
            role = m["role"]
            if role == "assistant":
                end = _EOM if i+1 < len(rest) and rest[i+1]["role"] == role else _EOT
                result.append(_assistant(m, end))
            elif role == "tool":
                key = m.get("tool_call_id")
                name = m.get("name") or call_names.get(key, key)
                if not name:
                    raise ValueError("tool message requires a name or call ID")
                body = f'<tool_output name="{_attr(name)}">\n{_content(m["content"])}\n</tool_output>'
                result.append(_message("tool " + _header(name), body))
            elif role in ("system", "developer", "user"):
                body = _content(m["content"])
                if role == "user" and m.get("render_timestamp") and m.get("timestamp"):
                    ts = m["timestamp"]
                    stamp = _header(ts) if isinstance(ts, str) else ts.strftime("%a %Y-%m-%d %H:%M %Z").strip()
                    body = f"[{stamp}] " + body
                result.append(_message(role, body))
            else:
                raise ValueError("invalid Muse role")
        if add_generation_prompt:
            result.append(_START + "assistant")
        return "".join(result)

    def encode_chat(self, messages, **options):
        return self.tokenizer.encode(self.render(messages, **options), bos=False)

    def complete(self, model, messages, count, *, cancel=None, **options):
        if options.get("add_generation_prompt") is False:
            raise ValueError("completion requires an assistant prefix")
        prompt = self.encode_chat(messages, **options)
        return self.complete_prompt(model, prompt, count, cancel=cancel)

    def complete_prompt(self, model, prompt, count, *, cancel=None):
        if not prompt or prompt[0] != self.tokenizer.bos:
            raise ValueError("expected one rendered Muse chat prompt")
        ids = model.generate(prompt, count, cancel=cancel)
        reason = "stop" if ids[-1] in (self.tokenizer.eos, self.tokenizer.eot) else "length"
        message = self.response(ids)
        if reason == "stop" and message.get("tool_calls"):
            reason = "tool_calls"
        return {"message": message, "finish_reason": reason,
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(ids),
                          "total_tokens": len(prompt) + len(ids)}}

    def response(self, ids):
        """Expose only public messages, even when a token budget cuts a turn short."""
        text = self.tokenizer.decode_text(ids)
        result = {"role": "assistant", "content": ""}
        for block in re.split(r"<\|eom\|>|<\|eot\|>|<\|end_of_text\|>", text):
            head, sep, body = block.removeprefix(_START + "assistant").partition(_MESSAGE)
            if not sep or not head.strip().startswith("to="):
                continue
            target = head.strip().removeprefix("to=")
            if target == "user":
                result["content"] += body
            elif target == "commentary":
                result.setdefault("commentary", []).append(body)
            elif target != "self" and body.endswith("</atem:function_calls>"):
                args = {}
                for name, value in re.findall(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', body, re.DOTALL):
                    try:
                        args[html.unescape(name)] = json.loads(value)
                    except ValueError:
                        args[html.unescape(name)] = value
                if f'<atem:invoke name="{_attr(target)}">' not in body:
                    raise ValueError("invalid Muse tool recipient")
                result.setdefault("tool_calls", []).append(
                    {"type": "function", "function": {"name": target, "arguments": args}})
        return result

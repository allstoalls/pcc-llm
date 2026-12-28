"""JSON values of a schema as a byte automaton, and the tokens that keep to it.

``compile_schema(schema)`` turns a schema, given as the dictionaries and lists
``json.loads`` makes, into a deterministic automaton over bytes. The automaton
accepts exactly the JSON texts this module generates for the schema:

- ``{"type": "object", "properties": {...}, "required": [...]}``: every
  property is required, and the properties appear in the order of
  ``properties``. ``"additionalProperties": false`` may be given.
- ``{"type": "array", "items": schema}``: any number of items.
- ``{"type": "string"}``, with an optional ``maxLength``: any JSON string of
  at most that many characters. An escape is one character, and every
  character is valid UTF-8 that is not a surrogate.
- ``{"type": "integer"}``: ``-?(0|[1-9][0-9]*)``. With both ``minimum`` and
  ``maximum``, at most 4096 values apart, only the decimal spellings of the
  integers in that range.
- ``{"type": "boolean"}``: ``true`` or ``false``.
- ``{"enum": [...]}``, of strings: one of them, spelled as JSON with ``"``,
  ``\\`` and control characters escaped and every other character as UTF-8.

``title`` and ``description`` are ignored. Any other keyword, an optional
property, or a root that is an integer is refused with ``ValueError``. The
root must end itself: once the last byte of an object, array, string,
boolean or enum value arrives, no byte can follow.

Between the parts of an object or an array, and before the root value, one
space may appear. No other whitespace appears, and none follows the root.

``token_grammar(grammar, tokenizer)`` adds a llama2.c vocabulary. A token is
allowed at a state when ``decode(prev, token)``, its bytes after the previous
token, moves the automaton through live states only. Tokens 0, 1 and 2
(``<unk>``, BOS and EOS) and tokens with no bytes are never allowed. After BOS
a piece loses its leading space, as ``run.c``'s ``decode`` does, so the
allowed tokens depend on whether the previous token is BOS.

A ``Constraint`` follows one value through a sequence. ``constraint_allowed``
gives the allowed tokens in increasing order, ``constraint_advance`` takes the
token that was chosen, and ``constraint_complete`` says whether the value is
complete. A complete value allows no token. The engine's
``engine_decode_value`` drives this loop and ends the sequence when the value
is complete; its last token is then never run.
"""

from __future__ import annotations

from pcc_llm.llama2c_tokenizer import BOS, EOS, UNK, Tokenizer, decode_token

_DEAD = -1
_SPACE = 32
_QUOTE = 34
_BACKSLASH = 92
# The widest integer range spelled out as literals.
MAX_INTEGER_RANGE = 4096
_HEX = b"0123456789abcdefABCDEF"
_ESCAPED = b'"\\/bfnrt'
_IGNORED_KEYWORDS = ["title", "description"]


class Grammar:
    """A deterministic automaton over bytes: 256 transitions per state, of
    which ``-1`` is none, and the states where a complete value ends."""

    def __init__(self, max_states: int = 0) -> None:
        self.max_states = max_states
        self.table: list[int] = []
        self.accepting: list[bool] = []
        self.start = _DEAD


class TokenGrammar:
    """A grammar with the bytes of every token of a vocabulary, after BOS
    and after any other token, and the allowed tokens of each state seen."""

    def __init__(self, grammar: Grammar, plain: list[bytes], after_bos: list[bytes]) -> None:
        self.grammar = grammar
        self.plain = plain
        self.after_bos = after_bos
        self.plain_allowed: dict[int, list[int]] = {}
        self.bos_allowed: dict[int, list[int]] = {}


class Constraint:
    """One value being generated: the automaton state after the tokens
    taken so far, the previous token, and those tokens and their bytes."""

    def __init__(self, grammar: TokenGrammar, prev: int) -> None:
        self.grammar = grammar
        self.state = grammar.grammar.start
        self.prev = prev
        self.tokens: list[int] = []
        self.text = b""


def compile_schema(schema, max_states: int = 0) -> Grammar:
    """The automaton of the JSON values of ``schema``; ``ValueError`` for a
    schema outside the supported subset. A positive max_states limits the
    number of 256-entry rows allocated for the entire schema."""
    grammar = Grammar(max_states)
    final = _new_state(grammar)
    grammar.accepting[final] = True
    if not isinstance(schema, dict):
        raise ValueError("grammar: a schema is an object")
    if _schema_type(schema) == "integer" and "enum" not in schema:
        raise ValueError("grammar: the root must end itself; an integer root does not")
    value = _build(grammar, schema, final)
    grammar.start = _whitespace(grammar, value)
    for state in range(len(grammar.accepting)):
        if grammar.accepting[state] and _has_transition(grammar, state):
            raise ValueError("grammar: the root must end itself")
    return grammar


def grammar_step(grammar: Grammar, state: int, data: bytes) -> int:
    """The state after ``data`` from ``state``, or -1 when a byte has no
    transition."""
    table = grammar.table
    for byte in data:
        if state < 0:
            return _DEAD
        state = table[state * 256 + byte]
    return state


def grammar_accepts(grammar: Grammar, data: bytes) -> bool:
    """Whether ``data`` is a complete value."""
    state = grammar_step(grammar, grammar.start, data)
    return state >= 0 and grammar.accepting[state]


def token_grammar(grammar: Grammar, tokenizer: Tokenizer) -> TokenGrammar:
    """``grammar`` with the bytes of every token of ``tokenizer``."""
    plain: list[bytes] = []
    after_bos: list[bytes] = []
    for token in range(tokenizer.vocab_size):
        plain.append(decode_token(tokenizer, UNK, token))
        after_bos.append(decode_token(tokenizer, BOS, token))
    return TokenGrammar(grammar, plain, after_bos)


def allowed_tokens(grammar: TokenGrammar, state: int, prev: int) -> list[int]:
    """The tokens allowed at ``state`` after ``prev``, in increasing order."""
    if prev == BOS:
        cache = grammar.bos_allowed
        pieces = grammar.after_bos
    else:
        cache = grammar.plain_allowed
        pieces = grammar.plain
    if state in cache:
        return cache[state]
    table = grammar.grammar.table
    out: list[int] = []
    for token in range(EOS + 1, len(pieces)):
        data = pieces[token]
        if len(data) == 0:
            continue
        current = state
        for byte in data:
            current = table[current * 256 + byte]
            if current < 0:
                break
        if current >= 0:
            out.append(token)
    cache[state] = out
    return out


def constraint_start(grammar: TokenGrammar, prev: int) -> Constraint:
    """A value that starts after token ``prev``."""
    return Constraint(grammar, prev)


def constraint_allowed(constraint: Constraint) -> list[int]:
    """The tokens that may come next; none once the value is complete."""
    if constraint_complete(constraint):
        return []
    return allowed_tokens(constraint.grammar, constraint.state, constraint.prev)


def constraint_advance(constraint: Constraint, token: int) -> None:
    """Take ``token``; ``ValueError`` if it is not allowed."""
    grammar = constraint.grammar
    if token <= EOS or token >= len(grammar.plain) or constraint_complete(constraint):
        raise ValueError(f"grammar: token {token} is not allowed here")
    if constraint.prev == BOS:
        data = grammar.after_bos[token]
    else:
        data = grammar.plain[token]
    state = grammar_step(grammar.grammar, constraint.state, data)
    if len(data) == 0 or state < 0:
        raise ValueError(f"grammar: token {token} is not allowed here")
    constraint.state = state
    constraint.prev = token
    constraint.tokens.append(token)
    constraint.text = constraint.text + data


def constraint_complete(constraint: Constraint) -> bool:
    """Whether the tokens taken so far are a complete value."""
    return constraint.grammar.grammar.accepting[constraint.state]


def json_string(text: str) -> bytes:
    """``text`` as a JSON string: ``"`` and ``\\`` escaped, control characters
    as ``\\u00XX`` and every other character as its UTF-8 bytes."""
    out = b'"'
    for character in text:
        code = ord(character)
        if code == _QUOTE:
            out = out + b'\\"'
        elif code == _BACKSLASH:
            out = out + b"\\\\"
        elif code < 32:
            out = out + b"\\u00" + bytes([_HEX[code // 16], _HEX[code % 16]])
        elif 0xD800 <= code <= 0xDFFF:
            raise ValueError("grammar: a string contains a surrogate")
        else:
            out = out + character.encode("utf-8")
    return out + b'"'


def _new_state(grammar: Grammar) -> int:
    state = len(grammar.accepting)
    if grammar.max_states > 0 and state >= grammar.max_states:
        raise ValueError(f"grammar: more than {grammar.max_states} states")
    grammar.accepting.append(False)
    grammar.table.extend([_DEAD] * 256)
    return state


def _set(grammar: Grammar, state: int, byte: int, target: int) -> None:
    """Add a transition. A byte that already leads elsewhere makes the
    schema's texts ambiguous to this automaton."""
    at = state * 256 + byte
    present = grammar.table[at]
    if present != _DEAD and present != target:
        raise ValueError(f"grammar: two values may continue with byte {byte}")
    grammar.table[at] = target


def _merge(grammar: Grammar, state: int, source: int) -> None:
    """Give ``state`` every transition of ``source``, and its acceptance."""
    base = source * 256
    for byte in range(256):
        target = grammar.table[base + byte]
        if target != _DEAD:
            _set(grammar, state, byte, target)
    if grammar.accepting[source]:
        grammar.accepting[state] = True


def _has_transition(grammar: Grammar, state: int) -> bool:
    base = state * 256
    for byte in range(256):
        if grammar.table[base + byte] != _DEAD:
            return True
    return False


def _whitespace(grammar: Grammar, follow: int) -> int:
    """A state where one space may come before what ``follow`` reads."""
    state = _new_state(grammar)
    _merge(grammar, state, follow)
    _set(grammar, state, _SPACE, follow)
    return state


def _literal(grammar: Grammar, data: bytes, follow: int) -> int:
    """The state that reads exactly ``data`` and goes on to ``follow``."""
    if len(data) == 0:
        return follow
    entry = _new_state(grammar)
    current = entry
    for index in range(len(data) - 1):
        following = _new_state(grammar)
        _set(grammar, current, data[index], following)
        current = following
    _set(grammar, current, data[len(data) - 1], follow)
    return entry


def _alternatives(grammar: Grammar, literals: list[bytes], follow: int) -> int:
    """The state that reads one of ``literals`` and goes on to ``follow``. A
    literal may be the beginning of another if ``follow`` does not read the
    byte that continues it."""
    entry = _new_state(grammar)
    ends: list[int] = []
    for data in literals:
        node = entry
        for byte in data:
            following = grammar.table[node * 256 + byte]
            if following == _DEAD:
                following = _new_state(grammar)
                _set(grammar, node, byte, following)
            node = following
        ends.append(node)
    for node in ends:
        _merge(grammar, node, follow)
    return entry


def _string_characters(grammar: Grammar, source: int, target: int) -> None:
    """Every JSON string character, read from ``source`` to ``target``."""
    for byte in range(32, 128):
        if byte != _QUOTE and byte != _BACKSLASH:
            _set(grammar, source, byte, target)
    escape = _new_state(grammar)
    _set(grammar, source, _BACKSLASH, escape)
    for byte in _ESCAPED:
        _set(grammar, escape, byte, target)
    hex_target = target
    for count in range(4):
        digit = _new_state(grammar)
        for byte in _HEX:
            _set(grammar, digit, byte, hex_target)
        hex_target = digit
    _set(grammar, escape, 117, hex_target)
    # UTF-8: the continuation bytes a lead byte requires, with the narrower
    # second-byte ranges that exclude overlong forms, surrogates and values
    # above U+10FFFF.
    one = _new_state(grammar)
    _range(grammar, one, 0x80, 0xBF, target)
    two = _new_state(grammar)
    _range(grammar, two, 0x80, 0xBF, one)
    three = _new_state(grammar)
    _range(grammar, three, 0x80, 0xBF, two)
    after_e0 = _new_state(grammar)
    _range(grammar, after_e0, 0xA0, 0xBF, one)
    after_ed = _new_state(grammar)
    _range(grammar, after_ed, 0x80, 0x9F, one)
    after_f0 = _new_state(grammar)
    _range(grammar, after_f0, 0x90, 0xBF, two)
    after_f4 = _new_state(grammar)
    _range(grammar, after_f4, 0x80, 0x8F, two)
    _range(grammar, source, 0xC2, 0xDF, one)
    _set(grammar, source, 0xE0, after_e0)
    _range(grammar, source, 0xE1, 0xEC, two)
    _set(grammar, source, 0xED, after_ed)
    _range(grammar, source, 0xEE, 0xEF, two)
    _set(grammar, source, 0xF0, after_f0)
    _range(grammar, source, 0xF1, 0xF3, three)
    _set(grammar, source, 0xF4, after_f4)


def _range(grammar: Grammar, state: int, low: int, high: int, target: int) -> None:
    for byte in range(low, high + 1):
        _set(grammar, state, byte, target)


def _string(grammar: Grammar, max_length: int, follow: int) -> int:
    """A JSON string of at most ``max_length`` characters, or of any length
    when ``max_length`` is negative."""
    entry = _new_state(grammar)
    if max_length < 0:
        body = _new_state(grammar)
        _set(grammar, body, _QUOTE, follow)
        _string_characters(grammar, body, body)
    else:
        bodies: list[int] = []
        for remaining in range(max_length + 1):
            bodies.append(_new_state(grammar))
        for remaining in range(max_length + 1):
            _set(grammar, bodies[remaining], _QUOTE, follow)
            if remaining > 0:
                _string_characters(grammar, bodies[remaining], bodies[remaining - 1])
        body = bodies[max_length]
    _set(grammar, entry, _QUOTE, body)
    return entry


def _integer(grammar: Grammar, follow: int) -> int:
    """``-?(0|[1-9][0-9]*)``."""
    entry = _new_state(grammar)
    negative = _new_state(grammar)
    zero = _new_state(grammar)
    digits = _new_state(grammar)
    _set(grammar, entry, 45, negative)
    _set(grammar, entry, 48, zero)
    _set(grammar, negative, 48, zero)
    for byte in range(49, 58):
        _set(grammar, entry, byte, digits)
        _set(grammar, negative, byte, digits)
    for byte in range(48, 58):
        _set(grammar, digits, byte, digits)
    _merge(grammar, zero, follow)
    _merge(grammar, digits, follow)
    return entry


def _object(grammar: Grammar, names: list[str], values: list, follow: int) -> int:
    """``{`` the properties in order ``}``, with one optional space between
    the parts."""
    after = _whitespace(grammar, _literal(grammar, b"}", follow))
    index = len(names) - 1
    while index >= 0:
        value = _build(grammar, values[index], after)
        colon = _literal(grammar, b":", _whitespace(grammar, value))
        key = _literal(grammar, json_string(names[index]), _whitespace(grammar, colon))
        if index > 0:
            after = _whitespace(grammar, _literal(grammar, b",", _whitespace(grammar, key)))
        else:
            after = _whitespace(grammar, key)
        index = index - 1
    return _literal(grammar, b"{", after)


def _array(grammar: Grammar, items, follow: int) -> int:
    """``[`` any number of items, separated by commas, ``]``."""
    after_item = _new_state(grammar)
    _set(grammar, after_item, 93, follow)
    after_comma = _new_state(grammar)
    _set(grammar, after_item, 44, after_comma)
    item = _build(grammar, items, _whitespace(grammar, after_item))
    _merge(grammar, after_comma, item)
    _set(grammar, after_comma, _SPACE, item)
    first = _new_state(grammar)
    _merge(grammar, first, item)
    _set(grammar, first, 93, follow)
    return _literal(grammar, b"[", _whitespace(grammar, first))


def _schema_type(schema: dict) -> str:
    kind = schema.get("type", "")
    if not isinstance(kind, str):
        raise ValueError("grammar: a type is one string")
    return kind


def _check_keywords(schema: dict, allowed: list[str]) -> None:
    for keyword in schema:
        if keyword not in allowed and keyword not in _IGNORED_KEYWORDS:
            raise ValueError(f"grammar: the keyword {keyword!r} is not supported here")


def _whole_number(schema: dict, keyword: str) -> int:
    value = schema[keyword]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"grammar: {keyword} is an integer")
    return value


def _build(grammar: Grammar, schema, follow: int) -> int:
    """The entry state of the values of ``schema``, followed by ``follow``."""
    if not isinstance(schema, dict):
        raise ValueError("grammar: a schema is an object")
    kind = _schema_type(schema)
    if "enum" in schema:
        _check_keywords(schema, ["enum", "type"])
        if kind != "" and kind != "string":
            raise ValueError("grammar: an enum holds strings")
        options = schema["enum"]
        if not isinstance(options, list) or len(options) == 0:
            raise ValueError("grammar: an enum is a nonempty list")
        literals: list[bytes] = []
        for option in options:
            if not isinstance(option, str):
                raise ValueError("grammar: an enum holds strings")
            data = json_string(option)
            if data in literals:
                raise ValueError(f"grammar: the enum repeats {option!r}")
            literals.append(data)
        return _alternatives(grammar, literals, follow)
    if kind == "object":
        _check_keywords(schema, ["type", "properties", "required", "additionalProperties"])
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("grammar: properties is an object")
        required = schema.get("required", [])
        if not isinstance(required, list):
            raise ValueError("grammar: required is a list")
        if "additionalProperties" in schema and schema["additionalProperties"] is not False:
            raise ValueError("grammar: only additionalProperties false is supported")
        seen: dict[str, bool] = {}
        for name in required:
            if not isinstance(name, str):
                raise ValueError("grammar: required holds property names")
            if name in seen:
                raise ValueError(f"grammar: required repeats {name!r}")
            if name not in properties:
                raise ValueError(f"grammar: required property {name!r} has no schema")
            seen[name] = True
        names: list[str] = []
        values: list = []
        for name in properties:
            if name not in seen:
                raise ValueError(f"grammar: property {name!r} is optional; every property is required")
            names.append(name)
            values.append(properties[name])
        return _object(grammar, names, values, follow)
    if kind == "array":
        _check_keywords(schema, ["type", "items"])
        if "items" not in schema:
            raise ValueError("grammar: an array needs items")
        return _array(grammar, schema["items"], follow)
    if kind == "string":
        _check_keywords(schema, ["type", "maxLength"])
        max_length = -1
        if "maxLength" in schema:
            max_length = _whole_number(schema, "maxLength")
            if max_length < 0:
                raise ValueError("grammar: maxLength is not negative")
        return _string(grammar, max_length, follow)
    if kind == "integer":
        _check_keywords(schema, ["type", "minimum", "maximum"])
        bounded = ("minimum" in schema) + ("maximum" in schema)
        if bounded == 0:
            return _integer(grammar, follow)
        if bounded == 1:
            raise ValueError("grammar: an integer has both minimum and maximum, or neither")
        low = _whole_number(schema, "minimum")
        high = _whole_number(schema, "maximum")
        if low > high or high - low >= MAX_INTEGER_RANGE:
            raise ValueError(
                f"grammar: an integer range has 1 to {MAX_INTEGER_RANGE} values"
            )
        spellings: list[bytes] = []
        for value in range(low, high + 1):
            spellings.append(str(value).encode("ascii"))
        return _alternatives(grammar, spellings, follow)
    if kind == "boolean":
        _check_keywords(schema, ["type"])
        return _alternatives(grammar, [b"true", b"false"], follow)
    raise ValueError(f"grammar: the type {kind!r} is not supported")

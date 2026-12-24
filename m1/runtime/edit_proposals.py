"""Propose a textual substitution in a user-supplied code block.

This feeds the speculative match finder only. It never rewrites the prompt,
alters a file, overrides sampling, or appends an unverified output token.
"""

import re

_FENCE = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*$")
_QUOTE = re.compile(r"""(?<!\w)(?:`([^`\n]{0,128})`|"([^"\n]{0,128})"|'([^'\n]{0,128})')(?!\w)""")
_VERB = re.compile(
    r"\b(?:rename|substitute|change|replace|convert|update|switch|swap)\b[^.?!\n]{0,112}$", re.I
)
_LINKS = {"with", "by", "to", "into", "->", "→"}
_REMOVE = re.compile(
    r"\b(?:remove|delete|drop)\s+(?:(?:just|only)\s+)?(?:the\s+)?line\s+(?:containing|with)\s*$",
    re.I,
)
_INSERT = re.compile(r"\b(?:add|insert)\s+(?:exactly\s+)?$", re.I)
_LOCATION = re.compile(r"(?:on\s+(?:the\s+)?line\s+)?(?:immediately\s+)?(before|after)", re.I)


def _quoted(match):
    return next(x for x in match.groups() if x is not None)


def _line_edit(instruction, tokens, code):
    """Only guess a whole-line edit when the anchor line is unique."""
    if len(tokens) not in (1, 2):
        return None
    prefix = instruction[: tokens[0].start()]
    lines = code.split("\n")
    needle = _quoted(tokens[-1])
    if not needle.strip():
        return None
    if len(tokens) == 1 and _REMOVE.search(prefix):
        positions = [k for k, line in enumerate(lines) if needle in line]
        if len(positions) != 1:
            return None
        del lines[positions[0]]
    elif len(tokens) == 2 and _INSERT.search(prefix):
        link = instruction[tokens[0].end() : tokens[1].start()].strip()
        place = _LOCATION.fullmatch(link)
        positions = [k for k, line in enumerate(lines) if line.strip() == needle.strip()]
        if not place or len(positions) != 1:
            return None
        lines.insert(positions[0] + int(place[1].casefold() == "after"), _quoted(tokens[0]))
    else:
        return None
    return "\n".join(lines)


def candidate(text):
    """Use a single bounded, explicit edit instruction outside one code block."""
    if not isinstance(text, str) or len(text) > 98304 or "<|" in text:
        return None
    lines = list(_FENCE.finditer(text))
    if len(lines) != 2 or lines[0][1] != lines[1][1] or lines[1][0].strip() != lines[1][1]:
        return None
    start, end = lines
    instruction = text[: start.start()] + "\n" + text[end.end() :]
    if len(instruction) > 4096:
        return None
    tokens = list(_QUOTE.finditer(instruction))
    changes = []
    for a, b in zip(tokens, tokens[1:]):
        if instruction[a.end() : b.start()].strip().casefold() not in _LINKS:
            continue
        if not _VERB.search(instruction[max(0, a.start() - 128) : a.start()]):
            continue
        old, new = _quoted(a), _quoted(b)
        if old and old != new:
            changes.append((old, new))
    code = text[start.end() + 1 : end.start()].removesuffix("\n")
    if not changes:
        result = _line_edit(instruction, tokens, code)
        return result if result and len(result) <= 98304 and "<|" not in result else None
    if len(changes) != 1:
        return None
    old, new = changes[0]
    hits = code.count(old)
    if not hits or hits > 256 or len(code) + hits * max(0, len(new) - len(old)) > 98304:
        return None
    if old.isidentifier():
        result = re.sub(r"(?<!\w)" + re.escape(old) + r"(?!\w)", lambda m: new, code)
    else:
        result = code.replace(old, new)
    return result if result and result != code and "<|" not in result else None


def tokens(chat, tokenizer):
    if not chat.messages or chat.messages[-1].role != "user":
        return []
    alt = candidate(chat.messages[-1].content)
    if not alt:
        return []
    ids = tokenizer.encode(alt, add_special_tokens=False).ids
    return ids if 16 <= len(ids) <= 16384 else []


def search_source(prompt, alternative):
    # In a tie the longest-suffix matcher chooses the most recent source.
    # The separator is a valid end-of-turn ID. Every proposal is verified.
    return prompt + [200008] + alternative if alternative else prompt

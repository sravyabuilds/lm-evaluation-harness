"""Natural-continuation BPB prompt and target helpers for CoT BBH."""

import re


_OPTION_LINE = re.compile(r"^\(([A-Z])\)\s+(.+?)\s*$", re.MULTILINE)
_OPTION_BLOCK_START = re.compile(r"(?:\s+Options:\s*|\n)(?=\(A\)\s+)", re.MULTILINE)
_INLINE_OPTIONS_START = re.compile(r"\s+Options:\s*(?=\(A\)\s+)")
_OPTION_MARKER = re.compile(r"\(([A-Z])\)\s+")


def _short_answer(target: str) -> str:
    match = re.search(r"\banswer is\s+(.+?)(?:\.\s*)?$", target.strip(), re.IGNORECASE)
    return match.group(1).strip() if match else target.strip()


def _options(input_text: str) -> dict[str, str]:
    options = dict(_OPTION_LINE.findall(input_text))
    if options or not (start := _INLINE_OPTIONS_START.search(input_text)):
        return options

    option_block = input_text[start.end() :]
    markers = list(_OPTION_MARKER.finditer(option_block))
    return {
        marker.group(1): option_block[
            marker.end() : markers[index + 1].start()
            if index + 1 < len(markers)
            else len(option_block)
        ].strip()
        for index, marker in enumerate(markers)
    }


def bpb_text(doc: dict) -> str:
    """Return a direct Q/A context, excluding choices for letter-answer tasks."""
    question = _OPTION_BLOCK_START.split(doc["input"], maxsplit=1)[0].rstrip()
    return f"Q: {question}\nA:"


def bpb_target(doc: dict) -> str:
    """Return the natural short answer, expanding an answer label to its text."""
    answer = _short_answer(doc["target"])
    label_match = re.fullmatch(r"\(?([A-Z])\)?", answer)
    if label_match and (options := _options(doc["input"])):
        label = label_match.group(1)
        if label not in options:
            raise ValueError(f"BBH BPB answer label {label!r} has no matching option")
        return options[label]
    return answer

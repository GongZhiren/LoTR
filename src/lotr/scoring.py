"""Benchmark-native scoring and answer extraction.

Two parsers live here and serve different purposes:

* ``extract_answer`` / ``score_prediction`` form the **final scorer** behind every
  number in the paper. Categorical answers are read from the tail-most explicit
  commitment, open answers are scored with HotpotQA-style token F1, MATH answers
  with the Hendrycks equivalence check, and HumanEval by executing the official
  tests (Pass@1).
* ``generation_answer`` is the **generation-time parser** of the evaluation
  harness. Self-Consistency uses it to form majority-vote keys while decoding,
  and ``generation_correct`` reproduces the correctness labels the harness
  stored with each record (also used to label compilation trajectories).
  It is kept only for faithfulness; it never produces reported scores.
"""

from __future__ import annotations

import json
import re
import string
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

ChoiceParser = Literal["tail_first", "first_mention"]

CATEGORICAL_TASKS = frozenset({"binary_qa", "multiple_choice", "logical_label"})
TASK_TYPES = frozenset(
    {
        *CATEGORICAL_TASKS,
        "math_qa",
        "math_competition",
        "multihop_qa",
        "code_generation",
        "symbolic_sequence",
    }
)
_NUMBER = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


@dataclass(frozen=True)
class Score:
    """Per-item score: ``value`` is accuracy/Pass@1 in {0, 1} or token F1 in [0, 1]."""

    value: float
    correct: bool
    parsed: str


def _check_task_type(task_type: str) -> None:
    if task_type not in TASK_TYPES:
        raise ValueError(f"unsupported task_type {task_type!r}")


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return re.sub(r"\s+", " ", str(text or "").lower().strip())


def last_number(text: str) -> str:
    """Last numeric literal in ``text`` (thousands separators removed), or ``""``."""
    numbers = re.findall(_NUMBER, re.sub(r"(?<=\d),(?=\d)", "", str(text or "")))
    return numbers[-1] if numbers else ""


def code_block(text: str) -> str:
    """Content of the first fenced code block, else the stripped text."""
    match = re.search(r"```(?:python)?\s*([\s\S]*?)```", text)
    return match.group(1).strip() if match else text.strip()


def last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def _numbers_match(prediction: str, gold: str) -> bool:
    predicted, reference = last_number(prediction), last_number(gold)
    if predicted and reference:
        try:
            return abs(float(predicted) - float(reference)) < 1e-6
        except ValueError:
            return predicted.strip() == reference.strip()
    return normalize_text(prediction) == normalize_text(gold)


def whitespace_token_f1(prediction: str, reference: str) -> float:
    """Token F1 after lower-casing only (generation-time multihop criterion)."""
    predicted, gold = (
        normalize_text(prediction).split(),
        normalize_text(reference).split(),
    )
    if not gold:
        return 1.0 if not predicted else 0.0
    common = sum((Counter(predicted) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision, recall = common / max(len(predicted), 1), common / max(len(gold), 1)
    return 2.0 * precision * recall / (precision + recall + 1e-8)


# ---------------------------------------------------------------------------
# HotpotQA answer F1 (official normalisation)
# ---------------------------------------------------------------------------


def normalize_open_answer(text: str) -> str:
    """Official HotpotQA/SQuAD normalisation: lower, drop punctuation and articles."""
    value = "".join(
        char for char in str(text or "").lower() if char not in string.punctuation
    )
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def answer_f1(prediction: str, reference: str) -> float:
    """Token-level answer F1 as in the official HotpotQA evaluator."""
    predicted, gold = (
        normalize_open_answer(prediction),
        normalize_open_answer(reference),
    )
    special = {"yes", "no", "noanswer"}
    if (predicted in special or gold in special) and predicted != gold:
        return 0.0
    predicted_tokens, gold_tokens = predicted.split(), gold.split()
    if not predicted_tokens or not gold_tokens:
        return float(predicted_tokens == gold_tokens)
    overlap = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(predicted_tokens), overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Hendrycks-MATH extraction and equivalence (lm-evaluation-harness)
# ---------------------------------------------------------------------------


def last_boxed_only_string(text: str) -> str | None:
    index = text.rfind("\\boxed")
    if "\\boxed " in text:
        return "\\boxed " + text.split("\\boxed ")[-1].split("$")[0]
    if index < 0:
        index = text.rfind("\\fbox")
        if index < 0:
            return None
    depth = 0
    for position in range(index, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[index : position + 1]
    return None


def remove_boxed(text: str | None) -> str | None:
    if text is None:
        return None
    if "\\boxed " in text:
        return text[len("\\boxed ") :]
    if not text.startswith("\\boxed{") or not text.endswith("}"):
        return None
    return text[len("\\boxed{") : -1]


def _fix_fracs(text: str) -> str:
    pieces = text.split("\\frac")
    result = pieces[0]
    for piece in pieces[1:]:
        result += "\\frac"
        if not piece:
            return text
        if piece[0] == "{":
            result += piece
            continue
        if len(piece) < 2:
            return text
        numerator, denominator, rest = piece[0], piece[1], piece[2:]
        if denominator != "{":
            result += "{" + numerator + "}{" + denominator + "}" + rest
        else:
            result += "{" + numerator + "}" + denominator + rest
    return result


def _fix_a_slash_b(text: str) -> str:
    if len(text.split("/")) != 2:
        return text
    numerator, denominator = text.split("/")
    try:
        a, b = int(numerator), int(denominator)
    except ValueError:
        return text
    if text != f"{a}/{b}":
        return text
    return "\\frac{" + str(a) + "}{" + str(b) + "}"


def _remove_right_units(text: str) -> str:
    if "\\text{ " not in text:
        return text
    pieces = text.split("\\text{ ")
    return pieces[0] if len(pieces) == 2 else text


def _fix_sqrt(text: str) -> str:
    if "\\sqrt" not in text:
        return text
    pieces = text.split("\\sqrt")
    result = pieces[0]
    for piece in pieces[1:]:
        if not piece:
            return text
        if piece[0] != "{":
            result += "\\sqrt{" + piece[0] + "}" + piece[1:]
        else:
            result += "\\sqrt" + piece
    return result


def strip_math(text: str) -> str:
    text = text.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    text = text.replace("tfrac", "frac").replace("dfrac", "frac")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("^{\\circ}", "").replace("^\\circ", "")
    text = text.replace("\\$", "")
    text = _remove_right_units(text)
    text = text.replace("\\%", "")
    text = text.replace(" .", " 0.").replace("{.", "{0.")
    if not text:
        return text
    if text[0] == ".":
        text = "0" + text
    if len(text.split("=")) == 2 and len(text.split("=")[0]) <= 2:
        text = text.split("=")[1]
    text = _fix_sqrt(text).replace(" ", "")
    text = _fix_fracs(text)
    if text == "0.5":
        text = "\\frac{1}{2}"
    return _fix_a_slash_b(text)


def math_equivalent(first: str | None, second: str | None) -> bool:
    if first is None or second is None:
        return first is None and second is None
    try:
        return strip_math(first) == strip_math(second)
    except Exception:
        return first == second


# ---------------------------------------------------------------------------
# Final scorer
# ---------------------------------------------------------------------------

_LOGICAL = {"t": "True", "f": "False", "u": "Unknown"}


def _choice_letter(text: str) -> str:
    """Tail-most option letter / label commitment used by the final scorer."""
    explicit = re.findall(
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:)?\s*[`*_]*\s*"
        r"[\[\(\{]?\s*([A-E])\s*[\]\)\}]?",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    lines = [line.strip().strip("`*_ ") for line in text.splitlines() if line.strip()]
    if lines:
        match = re.fullmatch(
            r"(?:[\[\(\{]\s*)?([A-Ea-e])(?:\s*[\]\)\}])?[\.:]?", lines[-1]
        )
        if match:
            return match.group(1).upper()
    match = re.search(r"^\s*([a-e])\s*$", text)
    if match:
        return match.group(1).upper()
    contextual = re.findall(
        r"(?:answer|option|choice|final\s+answer)\s*(?:is|:)?\s*[`*_]*\s*"
        r"[\[\(\{]?\s*([a-e])\s*[\]\)\}]?",
        text,
        flags=re.IGNORECASE,
    )
    if contextual:
        return contextual[-1].upper()
    bracketed = re.findall(r"[\[\(\{]\s*([a-e])\s*[\]\)\}]", text, flags=re.IGNORECASE)
    if bracketed:
        return bracketed[-1].upper()
    standalone = re.findall(r"\b([A-E])\b", text)
    if standalone:
        # Several distinct labels without a commitment (e.g. an echoed option
        # list) do not count as an answer.
        return standalone[-1] if len(set(standalone)) == 1 else ""
    match = re.search(r"\b(true|false|unknown)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower().title()
    match = re.search(r"\b(yes|no)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return text.strip()


def _basic_answer(text: str, task_type: str) -> str:
    if task_type in ("math_qa", "math_competition"):
        return last_number(text) or text.strip()
    if task_type in CATEGORICAL_TASKS:
        return _choice_letter(text)
    if task_type == "code_generation":
        return code_block(text)
    if task_type == "symbolic_sequence":
        return last_line(text)
    return text.strip()


def _last_mention(mentions: list[tuple[int, str]]) -> str:
    return max(mentions, key=lambda item: item[0])[1] if mentions else ""


def _multiple_choice_mention(text: str) -> str:
    mentions = [
        (match.start(), match.group(1))
        for match in re.finditer(
            r"(?i:\b(?:correct\s+)?answer\s*(?:is|:)\s*(?:option\s*)?)([A-E])\b", text
        )
    ]
    mentions += [
        (match.start(), match.group(1))
        for match in re.finditer(r"(?i:\boption\s+)([A-E])\b", text)
    ]
    return _last_mention(mentions)


def _label_mention(text: str, task_type: str) -> str:
    allowed = "yes|no|true|false" + (
        "|uncertain" if task_type == "logical_label" else ""
    )
    mentions = []
    for pattern in (
        rf"(?i:\b(?:correct\s+)?answer\s*(?:is|:)\s*)({allowed})\b",
        rf"(?i:\b(?:statement|claim)\s+is\s+)({allowed})\b",
    ):
        mentions += [
            (m.start(), m.group(1).lower()) for m in re.finditer(pattern, text)
        ]
    return _last_mention(mentions)


def _logical_semantic_mention(text: str) -> str:
    mentions = [
        (m.start(), _LOGICAL[m.group(1).lower()])
        for m in re.finditer(r"(?i:\blabel\s*:\s*)([TFU])\b", text)
    ]
    for pattern, label in (
        (r"(?i:\bconclusion\s+is\s+entailed\b)", "True"),
        (r"(?i:\bconclusion\s+is\s+(?:false|contradicted)\b)", "False"),
        (r"(?i:\bconclusion\s+is\s+(?:unknown|uncertain)\b)", "Unknown"),
        (r"(?i:\b(?:cannot|can't)\s+(?:be\s+)?(?:determined|concluded)\b)", "Unknown"),
    ):
        mentions += [(m.start(), label) for m in re.finditer(pattern, text)]
    return _last_mention(mentions)


def _logical_marked_label(text: str) -> str:
    mentions = []
    for m in re.finditer(
        r"\b(?:final\s+answer|answer|label|choice)\s*(?:is\s*)?[:=]?\s*"
        r"(?:\*{1,2})?\s*(true|false|unknown|uncertain|[TFU])(?![A-Za-z])",
        text,
        flags=re.IGNORECASE,
    ):
        token = m.group(1).lower()
        mentions.append((m.start(), _LOGICAL.get(token, token.title())))
    for m in re.finditer(
        r"\bconclusion\b[^\n]{0,400}?\bis\s+(?:\*{1,2})?"
        r"(true|false|unknown|uncertain)(?![A-Za-z])",
        text,
        flags=re.IGNORECASE,
    ):
        token = m.group(1).lower()
        mentions.append(
            (m.start(), "Unknown" if token == "uncertain" else token.title())
        )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        terminal = re.fullmatch(
            r"(?:\*{1,2})?\s*(true|false|unknown|uncertain|[TFU])\s*(?:\*{1,2})?[.!]?",
            lines[-1],
            flags=re.IGNORECASE,
        )
        if terminal:
            token = terminal.group(1).lower()
            mentions.append((len(text), _LOGICAL.get(token, token.title())))
    return _last_mention(mentions)


def _explicit_categorical_label(text: str, task_type: str) -> str:
    allowed = "yes|no" if task_type == "binary_qa" else "true|false|unknown|uncertain"
    mentions = []
    for pattern in (
        rf"(?i:\b(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*[:：]?\s*)({allowed})\b",
        rf"(?i:\b(?:therefore|thus|so),?\s+(?:the\s+answer\s+is\s+)?)({allowed})\b",
    ):
        mentions += [
            (m.start(), m.group(1))
            for m in re.finditer(pattern, text, flags=re.IGNORECASE)
        ]
    return _last_mention(mentions)


def _binary_terminal_label(text: str) -> str:
    mentions = [
        (m.start(), m.group(1).lower())
        for m in re.finditer(
            r"(?i:\b(?:final\s+answer|answer)\b(?:\s+is)?[^A-Za-z0-9\n]{0,8})(yes|no)\b",
            text,
        )
    ]
    mentions += [
        (m.start(), m.group(1).lower())
        for m in re.finditer(r"(?i:\b(?:therefore|thus|so)\s*[:,]?\s*)(yes|no)\b", text)
    ]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        terminal = re.fullmatch(
            r"(?:[`*_]{0,2}\s*)?(yes|no)(?:\s*[`*_]{0,2})?[.!]?",
            lines[-1],
            flags=re.IGNORECASE,
        )
        if terminal:
            mentions.append((len(text), terminal.group(1).lower()))
    return _last_mention(mentions)


def _extended_choice(text: str, count: int) -> str:
    """Parse a single option for larger choice sets. Never infer from the gold."""
    if not 6 <= count <= 26:
        raise ValueError("invalid extended choice count")
    label = r"([A-Za-z])(?!\w)"
    left = r"[\s:*_\x60\[\(\{]*"
    right = r"[\s.*_\x60\]\)\}!]*"
    lines = text.strip().splitlines()
    last = re.fullmatch(left + label + right, lines[-1]) if lines else None
    if last:
        result = last.group(1)
    else:
        cues = (
            r"\b(?:final\s+answer|answer)\b(?:\s+is\b)?",
            r"\b(?:option|choice)\b(?:\s+is\b)?",
            r"\\boxed",
        )
        result = ""
        for cue in cues:
            found = re.findall(
                cue + left + r"(?:option\b" + left + ")?" + label, text, re.I
            )
            if found:
                result = found[-1]
                break
    return result.upper() if result and "A" <= result.upper() <= chr(64 + count) else ""


def _final_letter(text: str, count: int) -> str | None:
    """Return an explicit label. None retains the original parser, '' is invalid."""
    if not 2 <= count <= 26:
        raise ValueError("expected two to 26 choices")

    def valid(letter):
        return letter.upper() if "A" <= letter.upper() <= chr(64 + count) else ""

    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return None
    last = re.sub(r"[*_`$]", "", lines[-1]).strip()
    last = last.replace(r"\boxed", "")
    single = re.fullmatch(r"[({\[]?\s*([A-Za-z])\s*[)}\]]?[.!:]?", last)
    if single:
        return valid(single[1])
    # A direct response, or a labelled response immediately after an explicit answer cue.
    label = re.fullmatch(r"[(\[]?([A-Z])(?:[)\]]\.?|[.:])\s+\S.*", last)
    if label and (
        len(lines) == 1
        or re.search(r"(?i)\b(?:answer|choice)(?:\s+is)?\s*[:=]?[*_`]*$", lines[-2])
    ):
        return valid(label[1])
    # Explicit answer commitments take precedence over earlier option mentions.
    explicit = list(
        re.finditer(
            r"(?i:\b(?:final\s+answer|(?:correct\s+)?answer|final\s+choice)\b(?:\s+is\b|\s*[:=：]))"
            r"[\s*_`$:=：]*(?i:option\s+)?(?:\\boxed\s*)?[({\[]?\s*([A-Z])(?!\w|\s*[-–—/])"
            r"(?!\s+(?i:and|or)\s+[A-Z]\b)",
            text,
        )
    )
    if explicit:
        return valid(explicit[-1][1])
    return None


_REPEATED_FINAL = re.compile(
    r"^\s*[*_\x60]*\s*(?:the\s+)?final\s+answer\s*(?:is\b|[:：=])\s*[*_\x60]*\s*",
    re.IGNORECASE,
)


def extract_answer(
    text: str, task_type: str, *, choice_count: int = 0, legacy_open: bool = False
) -> str:
    """Extract the answer. legacy_open retains a nested label in open QA."""
    _check_task_type(task_type)
    text = str(text or "").strip()
    if task_type == "multiple_choice" and choice_count:
        explicit = _final_letter(text, choice_count)
        if explicit is not None:
            return explicit
        if choice_count > 5:
            return _extended_choice(text, choice_count)
    candidate = ""
    final_cue = False
    for index, pattern in enumerate(
        (
            r"(?is)(?:the\s+)?final\s+answer\s*(?:is|:)?\s*[:：]?\s*([^\n]+)",
            r"(?is)(?:^|\n)\s*answer\s*[:：]\s*([^\n]+)",
        )
    ):
        found = re.findall(pattern, text)
        if found:
            candidate = found[-1].strip()
            final_cue = index == 0
    if task_type == "multihop_qa" and final_cue and not legacy_open:
        # A completion can start its answer twice, e.g. "Final answer: The
        # final answer is 19." Keep the selected line and the entire payload.
        payload = _REPEATED_FINAL.sub("", candidate, count=1)
        if payload.strip():
            candidate = payload
    if not candidate and task_type == "multiple_choice":
        candidate = _multiple_choice_mention(text)
    if not candidate and task_type in ("binary_qa", "logical_label"):
        candidate = _label_mention(text, task_type)
    if not candidate and task_type == "logical_label":
        candidate = _logical_semantic_mention(text)
    if task_type == "logical_label":
        candidate = _logical_marked_label(text) or candidate
    if task_type in ("binary_qa", "logical_label"):
        candidate = _explicit_categorical_label(text, task_type) or candidate
    if task_type == "binary_qa":
        candidate = _binary_terminal_label(text) or candidate
    if candidate and task_type == "binary_qa":
        label = candidate.strip().lower().strip(".!,;:()[]{}")
        if label in ("yes", "no"):
            return label
    if candidate and task_type == "logical_label":
        label = candidate.strip().lower().strip(".!,;:()[]{}").strip("*")
        label = {"t": "true", "f": "false", "u": "unknown"}.get(label, label)
        if label in ("true", "false", "unknown", "uncertain"):
            return "Unknown" if label == "uncertain" else label.title()
    source = candidate or text
    if task_type == "math_competition":
        boxed = remove_boxed(last_boxed_only_string(source))
        if boxed is not None:
            return boxed
        dollars = [index for index, char in enumerate(source) if char == "$"]
        if len(dollars) >= 2:
            expression = source[dollars[0] + 1 : dollars[-1]].strip()
            if expression:
                return expression
        if candidate and re.search(r"\\(?:frac|sqrt)|[A-Za-z]\s*=", candidate):
            return candidate.strip().rstrip(".")
    return _basic_answer(source, task_type)


def answers_match(parsed: str, gold: str, task_type: str) -> bool:
    """Exact-match criterion of the final scorer for non-F1, non-code tasks."""
    if task_type == "symbolic_sequence":
        return normalize_text(parsed) == normalize_text(gold)
    if task_type in ("math_qa", "math_competition"):
        return _numbers_match(parsed, gold)
    reference = gold.strip().lower()
    reference = "unknown" if reference == "uncertain" else reference
    if reference in ("yes", "no", "a", "b", "c", "d", "e"):
        return _choice_letter(parsed).lower() == reference
    if reference in ("true", "false", "unknown"):
        return _choice_letter(parsed) == reference.title()
    return normalize_text(parsed) == normalize_text(gold)


def score_prediction(
    prediction: str,
    *,
    task_type: str,
    gold: str,
    choice_count: int = 0,
    tests: str | Sequence[str] | None = None,
    entry_point: str | None = None,
    legacy_open: bool = False,
) -> Score:
    """Score one raw prediction with the benchmark-native metric.

    ``multihop_qa`` items are scored by answer F1 (``correct`` means F1 >= 0.5);
    ``code_generation`` items require ``tests`` and are scored by execution.
    """
    _check_task_type(task_type)
    if task_type == "code_generation":
        code = code_block(str(prediction or ""))
        passed = passes_tests(code, tests, entry_point=entry_point)
        return Score(float(passed), passed, code)
    parsed = extract_answer(
        prediction, task_type, choice_count=choice_count, legacy_open=legacy_open
    )
    if task_type == "math_competition":
        correct = math_equivalent(parsed, remove_boxed(last_boxed_only_string(gold)))
        return Score(float(correct), correct, parsed)
    if task_type == "multihop_qa":
        value = answer_f1(parsed, gold)
        return Score(value, value >= 0.5, parsed)
    correct = answers_match(parsed, gold, task_type)
    return Score(float(correct), correct, parsed)


def dataset_macro(per_dataset: Mapping[str, float]) -> float:
    """Equal-weight macro average over datasets (each dataset's mean item score)."""
    if not per_dataset:
        raise ValueError("no datasets to average")
    return sum(per_dataset.values()) / len(per_dataset)


# ---------------------------------------------------------------------------
# HumanEval execution (Pass@1)
# ---------------------------------------------------------------------------

# ``exec`` inherits the driver's ``annotations`` future import, as it did in the
# original in-process harness: unresolved names in type hints do not fail a test.
_EXECUTION_DRIVER = r"""
from __future__ import annotations
import contextlib, io, json, re, sys
payload = json.loads(sys.stdin.read())
code, tests, entry_point = payload["code"], payload["tests"], payload["entry_point"]
if not entry_point:
    match = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", code)
    entry_point = match.group(1) if match else None
passed = False
if entry_point:
    namespace = {}
    try:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            exec(code, namespace)
            function = namespace.get(entry_point)
            if function is not None:
                exec(tests, namespace)
                check = namespace.get("check")
                if callable(check):
                    check(function)
                passed = True
    except Exception:
        passed = False
sys.stdout.write("LOTR_PASS" if passed else "LOTR_FAIL")
"""


def passes_tests(
    code: str,
    tests: str | Sequence[str] | None,
    *,
    entry_point: str | None = None,
    timeout_seconds: float = 60.0,
) -> bool:
    """Run ``code`` against official ``check(candidate)`` tests in a subprocess.

    Without an explicit ``entry_point``, the first ``def`` in ``code`` is the
    candidate. Empty code or tests, any exception and timeouts count as failure.
    """
    if isinstance(tests, (list, tuple)):
        tests = "\n".join(str(t).strip() for t in tests if str(t).strip())
    tests = str(tests or "").strip()
    code = str(code or "").strip()
    if not code or not tests:
        return False
    payload = json.dumps({"code": code, "tests": tests, "entry_point": entry_point})
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", _EXECUTION_DRIVER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return False
    return completed.stdout.endswith("LOTR_PASS")


# ---------------------------------------------------------------------------
# Generation-time parser (Self-Consistency votes; stored harness labels)
# ---------------------------------------------------------------------------

_HARNESS_LABEL = {
    "t": "True",
    "true": "True",
    "f": "False",
    "false": "False",
    "u": "Unknown",
    "unknown": "Unknown",
    "uncertain": "Unknown",
    "yes": "yes",
    "no": "no",
}


def _first_mention_choice(text: str, choices: Sequence[Any] | None = None) -> str:
    """The harness's original choice parser: first standalone option letter."""
    match = re.search(r"\b([A-E])\b", text)
    if match:
        return match.group(1)
    match = re.search(r"^\s*([a-e])\s*$", text)
    if match:
        return match.group(1).upper()
    match = re.search(
        r"(?:answer|option|choice|final)\s*(?:is|:)?\s*[\[\(\{]?\s*([a-e])\s*[\]\)\}]?",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()
    match = re.search(r"[\[\(\{]\s*([a-e])\s*[\]\)\}]", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"\b(true|false|unknown)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower().title()
    match = re.search(r"\b(yes|no)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()
    if choices:
        for index, choice in enumerate(choices):
            if str(choice).strip() and str(choice).strip() in text:
                return chr(ord("A") + index) if index < 26 else str(index)
    return text.strip()


def _tail_first_choice(text: str, choices: Sequence[Any] | None = None) -> str:
    """Evaluation-entrypoint choice parser: last explicit marker, else first mention."""
    if not choices:
        labels = list(
            re.finditer(
                r"(?:final\s+answer|answer|label|choice)\s*(?:is\s*)?[:=]?\s*"
                r"(?:\*{1,2})?\s*(true|false|unknown|uncertain|yes|no|[TFU])(?![A-Za-z])",
                text,
                flags=re.IGNORECASE,
            )
        )
        if labels:
            return _HARNESS_LABEL[labels[-1].group(1).lower()]
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            match = re.fullmatch(
                r"(?:\*{1,2})?\s*(true|false|unknown|uncertain|yes|no|[TFU])"
                r"\s*(?:\*{1,2})?[.!]?",
                lines[-1],
                flags=re.IGNORECASE,
            )
            if match:
                return _HARNESS_LABEL[match.group(1).lower()]
    explicit = list(
        re.finditer(
            r"(?:final\s+(?:numeric\s+)?answer|answer|option|choice)\s*"
            r"(?:is\s*)?[:=]?\s*[\[\(\{]?\s*([A-Ea-e]|[1-5])\s*[\]\)\}]?",
            text,
            flags=re.IGNORECASE,
        )
    )
    if explicit:
        token = explicit[-1].group(1).upper()
        if token.isdigit():
            index = int(token) - 1
            if index >= 0 and (choices is None or index < len(choices)):
                return chr(ord("A") + index)
        return token
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        match = re.fullmatch(r"[\[\(\{]?\s*([A-Ea-e])\s*[\]\)\}]?[.!]?", lines[-1])
        if match:
            return match.group(1).upper()
    return _first_mention_choice(text, choices)


_CHOICE_PARSERS = {
    "tail_first": _tail_first_choice,
    "first_mention": _first_mention_choice,
}


def _tail_fragment(
    text: str, choices: Sequence[Any] | None = None, question: str | None = None
) -> str:
    """Harness tail heuristic: ``Final answer:`` cues, closed labels, last line."""
    text = str(text or "").strip()
    if not text:
        return ""
    for pattern in (
        r"(?is)(?:^|\n)\s*\*{0,2}\s*final\s*answer\s*\*{0,2}\s*[:：][ \t]*([^\n\r]+)",
        r"(?is)(?:^|\n)\s*\*{0,2}\s*final\s*answer\s*\*{0,2}\s*[:：](?:[ \t]*\n)+\s*([^\n\r]+)",
        r"(?is)(?:^|\n)\s*the\s+final\s+answer\s+is\s*[:：]?[ \t]*([^\n\r]+)",
        r"(?is)(?:^|\n)\s*the\s+final\s+answer\s+is\s*[:：]?(?:[ \t]*\n)+\s*([^\n\r]+)",
        r"(?is)(?:^|\n)\s*answer\s*[:：][ \t]*([^\n\r]+)",
        r"(?is)(?:^|\n)\s*answer\s*[:：](?:[ \t]*\n)+\s*([^\n\r]+)",
    ):
        found = re.findall(pattern, text)
        if found:
            candidate = found[-1].strip().strip('"`*. \t')
            if candidate and not re.fullmatch(r"\[[A-Z][A-Z0-9_]*\]", candidate):
                return candidate
    labels = [str(c).strip() for c in choices or [] if str(c).strip()]
    if not labels and question:
        match = re.search(
            r"(?is)(?:exactly\s+one\s+label|one\s+label)\s*:\s*(.+)$", question
        )
        match = match or re.search(r"(?is)labels?\s*:\s*(.+)$", question)
        if match:
            tail = re.sub(
                r"\s+or\s+",
                ", ",
                match.group(1).strip().rstrip("."),
                flags=re.IGNORECASE,
            )
            labels = [part.strip() for part in tail.split(",") if part.strip()]
    if labels:
        lowered = text.lower()
        best, best_position = "", -1
        for label in labels:
            position = lowered.rfind(label.lower())
            if position > best_position:
                best, best_position = label, position
        if best:
            return best
    if len(text) <= 96 and "\n" not in text:
        return text
    return last_line(text)


def _strip_boxed_tail(candidate: str) -> str:
    text = (candidate or "").strip().strip("$\n\r\t ")
    match = re.search(r"\\?boxed\s*\{([^{}]*)\}", text, flags=re.IGNORECASE)
    if match and match.group(1).strip():
        return match.group(1).strip()
    return text


def generation_answer(
    text: str,
    task_type: str,
    *,
    choices: Sequence[Any] | None = None,
    question: str | None = None,
    choice_parser: ChoiceParser = "tail_first",
) -> str:
    """Answer extraction of the generation-time evaluation harness.

    ``tail_first`` is the choice parser active during the paper's evaluation runs
    (and hence inside Self-Consistency voting); ``first_mention`` is the
    harness's original parser, which labelled the compilation trajectories.
    """
    _check_task_type(task_type)
    text = str(text or "")
    choose = _CHOICE_PARSERS[choice_parser]
    if task_type == "multiple_choice" and choices and len(choices) > 5:
        return _extended_choice(text, len(choices))
    if task_type == "multihop_qa":
        return _strip_boxed_tail(_tail_fragment(text, choices, question))
    if task_type == "logical_label":
        fragment = _tail_fragment(text, choices, question)
        return choose(str(fragment or ""), choices).strip() or choose(text, choices)
    if task_type in ("math_qa", "math_competition"):
        return last_number(text) or text.strip()
    if task_type in ("binary_qa", "multiple_choice"):
        return choose(text, choices)
    if task_type == "code_generation":
        return code_block(text)
    return last_line(text)


def generation_correct(
    parsed: str,
    gold: str,
    task_type: str,
    *,
    choices: Sequence[Any] | None = None,
    tests: str | Sequence[str] | None = None,
    entry_point: str | None = None,
    choice_parser: ChoiceParser = "tail_first",
) -> bool:
    """Correctness label the generation-time harness stored for ``parsed``."""
    _check_task_type(task_type)
    choose = _CHOICE_PARSERS[choice_parser]
    if task_type == "code_generation":
        return passes_tests(parsed, tests, entry_point=entry_point)
    if task_type == "multihop_qa":
        return whitespace_token_f1(parsed, gold) >= 0.5
    if task_type == "symbolic_sequence":
        return normalize_text(parsed) == normalize_text(gold)
    if task_type in ("math_qa", "math_competition"):
        return _numbers_match(parsed, gold)
    reference = gold.strip().lower()
    reference = "unknown" if reference == "uncertain" else reference
    if reference in ("yes", "no"):
        return choose(parsed, None).lower() == reference
    if reference in ("a", "b", "c", "d", "e"):
        return choose(parsed, choices).lower() == reference
    if reference in ("true", "false", "unknown"):
        return choose(parsed, choices) == reference.title()
    return normalize_text(parsed) == normalize_text(gold)


def vote_key(
    text: str,
    task_type: str,
    choice_parser: ChoiceParser = "tail_first",
    *,
    choice_count: int = 0,
) -> str:
    """Self-Consistency vote key: last number of the parsed answer, else its text."""
    if task_type == "multiple_choice" and choice_count > 5:
        label = _extended_choice(text, choice_count)
        return "TXT::" + normalize_text(label or text)
    parsed = generation_answer(text, task_type, choice_parser=choice_parser)
    numbers = re.findall(_NUMBER, parsed)
    if numbers:
        return f"NUM::{numbers[-1]}"
    return f"TXT::{normalize_text(parsed)}"


__all__ = [
    "TASK_TYPES",
    "Score",
    "answer_f1",
    "dataset_macro",
    "extract_answer",
    "generation_answer",
    "generation_correct",
    "passes_tests",
    "score_prediction",
    "vote_key",
]

"""Document-to-question-bank extraction, tagging, objective checking, and adaptive practice helpers."""

from __future__ import annotations

import re

from src.model import MultiSkillElo

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Algebra": (
        "equation",
        "linear",
        "quadratic",
        "polynomial",
        "variable",
        "solve for",
        "factor",
        "inequality",
        "slope",
        "function",
        "matrix",
        "algebra",
    ),
    "Probability": (
        "probability",
        "mean",
        "median",
        "variance",
        "standard deviation",
        "distribution",
        "bayes",
        "random",
        "sample",
        "hypothesis",
        "p-value",
        "expected value",
    ),
    "Ratio & Proportions": (
        "ratio",
        "proportion",
        "percentage",
        "percent",
        "fraction",
        "scale factor",
        "direct variation",
        "inverse variation",
    ),
    "Time, Speed & Distance": (
        "speed",
        "distance",
        "time",
        "velocity",
        "rate",
        "average speed",
        "km/h",
        "mph",
        "train",
    ),
    "Algorithms & Complexity": (
        "algorithm",
        "big-o",
        "complexity",
        "time complexity",
        "space complexity",
        "dynamic programming",
        "greedy",
        "recursion",
        "sort",
        "dijkstra",
        "np-complete",
        "runtime",
    ),
    "Data Structures": (
        "array",
        "linked list",
        "stack",
        "queue",
        "tree",
        "binary search tree",
        "heap",
        "hash",
        "graph",
        "trie",
        "node",
        "traversal",
    ),
    "Calculus": (
        "derivative",
        "integral",
        "limit",
        "differentiate",
        "converge",
        "gradient",
        "series",
        "calculus",
    ),
    "Geometry": (
        "triangle",
        "circle",
        "angle",
        "polygon",
        "area",
        "perimeter",
        "volume",
        "theorem",
        "parallel",
    ),
    "Science": (
        "cell",
        "atom",
        "molecule",
        "force",
        "energy",
        "velocity",
        "reaction",
        "dna",
        "photosynthesis",
        "circuit",
    ),
}

_QUESTION_START_RE = re.compile(
    r"^(?:Q(?:uestion)?\s*\d+[\.\):\s]+|Problem\s*\d+[\.\):\s]+|\d{1,3}[\.\)]\s*)(.+)$",
    re.IGNORECASE,
)
_CHOICE_LINE_RE = re.compile(r"^\(?([A-Ea-e])\)?[\.\):\]]\s*(.+)$")
_INLINE_ANSWER_RE = re.compile(
    r"(?:^|\s)(?:correct\s+answer|answer|ans|key)\s*[:\-]\s*\(?([A-Ea-e]|true|false)\)?\b",
    re.IGNORECASE,
)
_ANSWER_KEY_HEADER_RE = re.compile(r"^(?:answer\s+key|answers|solutions?)\s*:?$", re.IGNORECASE)
_ANSWER_KEY_ENTRY_RE = re.compile(
    r"^(?:Q(?:uestion)?\s*)?(\d{1,3})[\.\):\s]+\(?([A-Ea-e]|true|false)\)?\b",
    re.IGNORECASE,
)

_HARD_VERBS = (
    "prove",
    "derive",
    "analyze",
    "analyse",
    "compare",
    "evaluate",
    "optimize",
    "design",
    "complexity",
    "except",
    "not true",
    "all of the above",
)
_EASY_VERBS = (
    "define",
    "what is",
    "which of the following",
    "identify",
    "name the",
    "true or false",
    "true/false",
)


_QUESTION_VERB_RE = re.compile(
    r"\b(?:solve|find|calculate|compute|what|which|why|how|explain|define|prove|derive|compare|evaluate|determine|true\s+or\s+false|true/false)\b",
    re.IGNORECASE,
)
_EXPLICIT_Q_PREFIX_RE = re.compile(r"^(?:Q(?:uestion)?\s*\d+|Problem\s*\d+)", re.IGNORECASE)
_INLINE_SPLIT_RE = re.compile(r"\s+(?=(?:\([A-Ea-e]\)|[A-Ea-e][\.\)\]])\s*\S)")
_FILLER_QUESTION_RE = re.compile(r"^(?:any\s+doubts?|questions?|any\s+questions?)\?*$", re.IGNORECASE)


def _expand_inline_choices(line: str) -> list[str]:
    """Split a line with >= 2 inline options (e.g., '1. Q? A. 1 B. 2') into separate lines."""
    parts = [p.strip() for p in _INLINE_SPLIT_RE.split(line) if p.strip()]
    choice_count = sum(1 for p in parts if _CHOICE_LINE_RE.match(p))
    if choice_count >= 2:
        return parts
    return [line]


def _infer_topic_and_difficulty(
    prompt: str,
    choices: list[str],
    q_type: str,
) -> tuple[str, float, str, str]:
    """Heuristically tag topic, estimated difficulty (logit), tier, and tag confidence."""
    combined = f"{prompt} {' '.join(choices)}".lower()

    best_topic = "General"
    best_hits = 0
    for topic, keywords in TOPIC_KEYWORDS.items():
        hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", combined))
        if hits > best_hits:
            best_hits = hits
            best_topic = topic

    beta = 0.0
    if q_type == "true_false":
        beta -= 0.55
    elif q_type == "open_ended":
        beta += 0.40

    hard_hits = sum(1 for kw in _HARD_VERBS if kw in combined)
    easy_hits = sum(1 for kw in _EASY_VERBS if kw in combined)
    beta += 0.35 * hard_hits - 0.30 * easy_hits

    word_count = len(prompt.split())
    if word_count >= 28:
        beta += 0.35
    elif word_count <= 10:
        beta -= 0.25

    if len(choices) >= 4:
        beta += 0.15

    beta = round(max(-2.0, min(2.0, beta)), 2)
    if beta <= -0.4:
        tier = "easy"
    elif beta <= 0.45:
        tier = "medium"
    else:
        tier = "hard"

    signal_count = best_hits + hard_hits + easy_hits + (1 if choices else 0)
    if best_hits >= 2 and signal_count >= 3:
        confidence = "High"
    elif best_hits >= 1 or signal_count >= 2:
        confidence = "Medium"
    else:
        confidence = "Low"

    return best_topic, beta, tier, confidence


def _normalize_answer_key(raw_key: str, choices: list[str], q_type: str) -> str:
    key = raw_key.strip()
    if not key:
        return ""
    if q_type == "true_false":
        low = key.lower()
        if low in {"t", "true"}:
            return "True"
        if low in {"f", "false"}:
            return "False"
    if len(key) == 1 and key.upper() in {"A", "B", "C", "D", "E"}:
        letter = key.upper()
        for ch in choices:
            if ch.upper().startswith(f"{letter}.") or ch.upper().startswith(f"{letter})"):
                return letter
        if choices and (ord(letter) - ord("A")) < len(choices):
            return letter
    return key


def detect_questions_from_units(units: list[tuple[str, str]]) -> list[dict[str, object]]:
    """Detect likely questions, choices, and explicit answer keys from (source_ref, text) units."""
    raw_questions: list[dict[str, object]] = []
    answer_key_map: dict[str, str] = {}
    in_answer_key_section = False
    current_q: dict[str, object] | None = None

    def _flush_current() -> None:
        nonlocal current_q
        if current_q is not None:
            prompt_text = str(current_q["prompt"]).strip()
            if prompt_text:
                raw_questions.append(current_q)
            current_q = None

    expanded_lines: list[tuple[str, str]] = []
    for source_ref, text in units:
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            for sub_line in _expand_inline_choices(stripped):
                expanded_lines.append((source_ref, sub_line))

    for idx_line, (source_ref, line) in enumerate(expanded_lines):
            if _ANSWER_KEY_HEADER_RE.match(line):
                _flush_current()
                in_answer_key_section = True
                continue

            if in_answer_key_section:
                key_match = _ANSWER_KEY_ENTRY_RE.match(line)
                if key_match:
                    q_num, ans_val = key_match.group(1), key_match.group(2)
                    answer_key_map[q_num] = ans_val
                    continue
                if not _QUESTION_START_RE.match(line):
                    continue
                in_answer_key_section = False

            inline_ans_match = _INLINE_ANSWER_RE.search(line)
            inline_ans = inline_ans_match.group(1) if inline_ans_match else ""
            cleaned_line = _INLINE_ANSWER_RE.sub("", line).strip() if inline_ans_match else line

            if inline_ans and not cleaned_line and current_q is not None:
                current_q["answer_key"] = inline_ans
                continue

            choice_match = _CHOICE_LINE_RE.match(cleaned_line)
            if choice_match and current_q is not None:
                letter = choice_match.group(1).upper()
                body = choice_match.group(2).strip()
                choices_list = current_q["choices"]
                if isinstance(choices_list, list):
                    choices_list.append(f"{letter}. {body}")
                if inline_ans:
                    current_q["answer_key"] = inline_ans
                continue

            q_start_match = _QUESTION_START_RE.match(cleaned_line)
            if q_start_match:
                next_line = expanded_lines[idx_line + 1][1] if idx_line + 1 < len(expanded_lines) else ""
                next_is_choice = bool(_CHOICE_LINE_RE.match(next_line))
                is_likely_q = (
                    cleaned_line.endswith("?")
                    or bool(_EXPLICIT_Q_PREFIX_RE.match(cleaned_line))
                    or bool(_QUESTION_VERB_RE.search(cleaned_line))
                    or bool(inline_ans)
                    or next_is_choice
                )
                if not is_likely_q:
                    _flush_current()
                    continue
                _flush_current()
                q_num_match = re.match(r"^(?:Q(?:uestion)?\s*|Problem\s*)?(\d{1,3})", cleaned_line, re.IGNORECASE)
                q_num = q_num_match.group(1) if q_num_match else ""
                current_q = {
                    "q_num": q_num,
                    "source_ref": source_ref,
                    "prompt": q_start_match.group(1).strip(),
                    "choices": [],
                    "answer_key": inline_ans,
                }
                continue

            if cleaned_line.endswith("?"):
                if _FILLER_QUESTION_RE.match(cleaned_line):
                    continue
                _flush_current()
                current_q = {
                    "q_num": "",
                    "source_ref": source_ref,
                    "prompt": cleaned_line,
                    "choices": [],
                    "answer_key": inline_ans,
                }
                continue

            if current_q is not None and isinstance(current_q["choices"], list) and len(current_q["choices"]) == 0:
                current_q["prompt"] = f"{current_q['prompt']} {cleaned_line}".strip()
                if inline_ans:
                    current_q["answer_key"] = inline_ans

    _flush_current()

    structured: list[dict[str, object]] = []
    for idx, item in enumerate(raw_questions, start=1):
        prompt = str(item["prompt"]).strip()
        choices = [str(c) for c in item["choices"]] if isinstance(item["choices"], list) else []
        q_num = str(item.get("q_num", ""))

        is_tf = (
            "true or false" in prompt.lower()
            or "true/false" in prompt.lower()
            or (len(choices) == 2 and {c.split(".", 1)[-1].strip().lower() for c in choices} == {"true", "false"})
        )
        if is_tf:
            q_type = "true_false"
            if not choices:
                choices = ["True", "False"]
        elif len(choices) >= 2:
            q_type = "multiple_choice"
        else:
            q_type = "open_ended"

        raw_key = str(item.get("answer_key", "")).strip()
        if not raw_key and q_num and q_num in answer_key_map:
            raw_key = answer_key_map[q_num]
        answer_key = _normalize_answer_key(raw_key, choices, q_type)

        topic, beta, tier, confidence = _infer_topic_and_difficulty(prompt, choices, q_type)
        structured.append(
            {
                "question_id": f"DOC_Q{idx:02d}",
                "source_ref": str(item["source_ref"]),
                "prompt": prompt,
                "question_type": q_type,
                "choices": " | ".join(choices),
                "answer_key": answer_key,
                "topic": topic,
                "estimated_difficulty": beta,
                "difficulty_tier": tier,
                "tag_confidence": confidence,
            }
        )

    return structured


def parse_choices(choices_str: str, q_type: str) -> list[str]:
    """Parse pipe-separated choices into a clean list."""
    parts = [p.strip() for p in str(choices_str).split("|") if p.strip()]
    if not parts and q_type == "true_false":
        return ["True", "False"]
    return parts


def has_checkable_answer_key(question: dict[str, object]) -> bool:
    """Return True only when a question is objective and has a usable answer key."""
    q_type = str(question.get("question_type", "open_ended"))
    answer_key = str(question.get("answer_key", "")).strip()
    if not answer_key:
        return False
    if q_type == "true_false":
        return answer_key.lower() in {"true", "false", "t", "f"}
    if q_type == "multiple_choice":
        choices = parse_choices(str(question.get("choices", "")), q_type)
        return len(choices) >= 2
    return False


def check_objective_answer(question: dict[str, object], selected_choice: str) -> tuple[int, str]:
    """Check an objective answer against an explicit answer key."""
    q_type = str(question.get("question_type", "open_ended"))
    answer_key = str(question.get("answer_key", "")).strip()
    sel = selected_choice.strip()

    if q_type == "true_false":
        norm_key = "True" if answer_key.lower() in {"t", "true"} else "False"
        is_correct = sel.lower() == norm_key.lower()
        msg = f"Correct! Answer key: {norm_key}." if is_correct else f"Incorrect. Expected: {norm_key}."
        return (1 if is_correct else 0), msg

    choices = parse_choices(str(question.get("choices", "")), q_type)
    sel_letter = sel[0].upper() if len(sel) >= 2 and sel[1] in {".", ")"} else sel.upper()
    key_upper = answer_key.upper()
    if len(key_upper) == 1 and key_upper in {"A", "B", "C", "D", "E"}:
        is_correct = sel_letter == key_upper
        expected_text = next(
            (c for c in choices if c.upper().startswith(f"{key_upper}.") or c.upper().startswith(f"{key_upper})")),
            key_upper,
        )
    else:
        is_correct = sel.lower() == answer_key.lower()
        expected_text = answer_key

    msg = f"Correct! Answer key: {expected_text}." if is_correct else f"Incorrect. Expected: {expected_text}."
    return (1 if is_correct else 0), msg


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what", "which", "when",
    "where", "how", "why", "explain", "define", "describe", "compare", "between",
    "into", "your", "are", "was", "were", "have", "has", "does", "not", "can",
    "about", "using", "give", "example", "examples", "write", "short", "note",
}


def build_theory_rubric(question: dict[str, object]) -> tuple[list[str], str]:
    """Derive transparent evaluation keywords and rubric text for a theory question."""
    ref_text = str(question.get("answer_key", "")).strip()
    prompt_text = str(question.get("prompt", "")).strip()
    source = ref_text if ref_text else prompt_text
    tokens = re.findall(r"[a-zA-Z0-9_+-]{3,}", source.lower())
    keywords: list[str] = []
    for tok in tokens:
        if tok not in _STOPWORDS and tok not in keywords:
            keywords.append(tok)
        if len(keywords) >= 6:
            break
    if ref_text:
        criteria = f"Rubric: Address reference concepts ({', '.join(keywords) or 'core terms'}) in a clear explanation (12+ words)."
    else:
        criteria = f"Rubric (heuristic, no key in document): Address prompt concepts ({', '.join(keywords) or 'core terms'}) with a clear explanation (12+ words)."
    return keywords, criteria


def evaluate_theory_response(question: dict[str, object], response_text: str) -> tuple[float, str, str]:
    """Immediately evaluate a written theory response against transparent rubric criteria."""
    keywords, criteria = build_theory_rubric(question)
    clean_resp = response_text.strip()
    words = re.findall(r"[a-zA-Z0-9_+-]+", clean_resp.lower())
    word_set = set(words)

    matched = [kw for kw in keywords if kw in word_set or kw in clean_resp.lower()]
    missed = [kw for kw in keywords if kw not in matched]
    coverage = (len(matched) / len(keywords)) if keywords else (1.0 if len(words) >= 12 else 0.0)
    has_depth = len(words) >= 12

    if coverage >= 0.5 and has_depth:
        score = 1.0
        fb = (
            f"Evaluated as Complete (1.0): Covered {', '.join(matched) if matched else 'key ideas'} "
            f"with sufficient detail ({len(words)} words)."
        )
    elif coverage > 0.0 or len(words) >= 8:
        score = 0.5
        missing_note = f" Missing/unmentioned terms: {', '.join(missed[:3])}." if missed else ""
        depth_note = " Add a bit more explanation (12+ words)." if not has_depth else ""
        fb = f"Evaluated as Partial (0.5):{missing_note}{depth_note}".strip()
    else:
        score = 0.0
        fb = (
            f"Evaluated as Incomplete (0.0): Response is too brief ({len(words)} words) "
            f"or missing expected concepts ({', '.join(keywords[:4])})."
        )
    return score, fb, criteria


def build_practice_model(questions: list[dict[str, object]]) -> MultiSkillElo:
    """Build a MultiSkillElo instance from reviewed document questions.

    Item difficulties are populated from the user-reviewed heuristic estimates
    and kept fixed (k_item=0.0) while learner topic estimates adapt.
    """
    model = MultiSkillElo(k_student=0.40, k_item=0.0)
    for q in questions:
        qid = str(q.get("question_id", "")).strip()
        topic = str(q.get("topic", "General")).strip() or "General"
        if not qid:
            continue
        try:
            beta = float(q.get("estimated_difficulty", 0.0))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            beta = 0.0
        beta = max(-4.0, min(4.0, beta))
        model.item_skills[qid] = topic
        if qid not in model.topic_items[topic]:
            model.topic_items[topic].append(qid)
        model.item_difficulties[qid] = beta
        model.topic_prior_theta.setdefault(topic, 0.0)
    return model

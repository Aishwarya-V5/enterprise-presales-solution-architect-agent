"""Deterministic intent and evidence signals. Expansion terms are never evidence."""
import re
from difflib import SequenceMatcher

RULES = {
    "prerequisites": r"prerequisites?|requirements? for|before (?:install|configur)\w*|what .*need",
    "troubleshooting": r"troubleshoot\w*|diagnos\w*|fail(?:s|ed|ure)?|error|fix",
    "comparison": r"compare|comparison|contrast|differ(?:s|ences?)?|vs|versus",
    "procedure": r"configur(?:e|ing)|set up|install|deploy|steps?|how (?:do i|to)|procedure",
    "sizing": r"sizing|calculate|size",
    "licensing": r"licens(?:e|ing|es)",
    "recommendation": r"recommend\w*|choose|best",
    "specification": r"specifications?|maximum|minimum|limit[s]?|capacity|parameters?",
    "architecture": r"architecture|design|topology",
    "definition": r"what (?:is|are)|define",
}
CUES = {
    "prerequisites": "prerequisites requirements required parameters worksheet before configuration",
    "procedure": "steps configure create initialize command verify procedure setup",
    "troubleshooting": "symptom cause resolution workaround error",
    "specification": "maximum minimum supported limits specifications",
    "sizing": "formula capacity calculation sizing",
    "architecture": "architecture topology components dependencies",
    "licensing": "license licensing edition entitlement",
    "recommendation": "recommended considerations limitations supported",
}


def intent(question):
    return next((name for name, pattern in RULES.items()
                 if re.search(rf"\b(?:{pattern})\b", question, re.I)), "explanation")


def subjects(words):
    generic = set("prerequisite prerequisites configuring configure configuration setup set up "
                  "requirements required steps install i we can should from differ differences "
                  "difference between vs versus need please give me list detailed".split())
    return [word for word in words if word not in generic][:8]


def evidence_bonus(kind, terms, content):
    tokens = set(re.findall(r"[^\W_]+", content.lower()))
    matches = tokens.intersection(terms)
    if not matches:
        return 0.0
    coverage = len(matches) / len(terms)
    if kind == "comparison":
        paired = any(
            len(matches) == len(terms) and matches <= set(re.findall(r"[^\W_]+", sentence))
            and re.search(r"\b(for|in|whereas|while|versus|unlike)\b", sentence)
            for sentence in re.split(r"[.!?;\n]", content.lower())
        )
        parallel = len(terms) == 2 and any(re.search(
            rf"\b(for|in) (?:a |an )?{first}\b[^.!?]{{1,100}}\b\1 (?:a |an )?{second}\b",
            content.lower()) for first, second in (terms, terms[::-1]))
        return 0.018 * coverage + (0.016 if paired else 0) + (0.027 if parallel else 0)
    if kind not in CUES:
        return 0.0
    cues = len(tokens.intersection(CUES[kind].split()))
    detail = 0
    if kind == "prerequisites":
        detail = min(4, len(re.findall(r"(?i)\bparameters for\b|\s-[a-z]\w+|•", content)))
    elif kind == "procedure":
        detail = min(4, len(re.findall(
            r"(?i)\bsteps\b|\b\d{1,2}[.)]\s+[a-z]|\s-[a-z]+\s+<", content)))
    if kind == "prerequisites" and re.search(r"parameters for|before you begin|prerequisites", content, re.I):
        detail += 3
    if kind == "procedure" and re.search(r"\b(?:create|configure|initialize|install)\b", content, re.I):
        detail += 2
    if kind == "prerequisites" and len(re.findall(r"(?i)\bparameters for\b|\bfield description\b", content)) >= 2:
        detail += 6
    if kind == "procedure" and re.search(r"(?i)\b(create|install|initialize|configure)\s+-\w+", content):
        detail += 4
        if re.search(rf"(?i)\b({'|'.join(terms)}) (create|configure|initialize|install)\b", content):
            detail += 4
        if re.search(r"(?i)\b(resync|resynchronize|convert|conversion|recreate|restore)\b", content) and not (
            tokens.intersection(terms) & {"resync", "resynchronize", "convert", "conversion", "recreate", "restore"}
        ):
            detail -= 6
    if kind == "procedure" and len(terms) >= 3:
        # Manuals often abbreviate the last multi-word concept after a product name.
        suffix = terms[-2:]
        if min(map(len, suffix)) >= 3:
            initials = "".join(w[0] for w in suffix)
            if re.search(rf"\b(?:{'|'.join(terms[:-2])}) (?:{initials}|{' '.join(suffix)})\b",
                         content.lower()):
                detail += 8
                coverage = max(coverage, 0.85)
    return coverage * (0.014 + 0.004 * min(4, cues) + 0.005 * detail)


def comparison_options(question: str) -> tuple[str, ...]:
    match = re.search(
        r"\b(?:compare|differences?\s+between|contrast)\s+"
        r"([a-z0-9][a-z0-9-]{1,29}(?:\s*,\s*[a-z0-9][a-z0-9-]{1,29}){0,3}),?"
        r"\s+(?:and|with|to|vs\.?|versus)\s+([a-z0-9][a-z0-9-]{1,29})\b",
        question, re.I | re.ASCII,
    )
    if not match:
        pair = re.search(
            r"\b([\w-]{1,40})\s+(?:differs? from|vs\.?|versus)\s+([\w-]{1,40})\b",
            question, re.I | re.ASCII,
        )
        return pair.groups() if pair else ()
    return tuple(dict.fromkeys([*re.split(r"\s*,\s*", match[1]), match[2]]))


def comparison_pattern(question: str, *, postgres: bool = True) -> str | None:
    """Identify simple two-term comparisons without passing user regex to SQL."""
    options = comparison_options(question)
    if len(options) != 2:
        return None
    a, b = options
    # Prefer nearby descriptions over bare lists such as "A and B".
    gap = r"[^.!?;()]{8,160}"
    start, end = (r"\m", r"\M") if postgres else (r"\b", r"\b")
    return rf"{start}{a}{end}{gap}{start}{b}{end}|{start}{b}{end}{gap}{start}{a}{end}"


_COUNTS = "one two three four five six seven eight nine ten".split()
_COUNTED = re.compile(
    r"\b([1-9]\d{0,2}|" + "|".join(_COUNTS) + r")\s+(?:(?:key|main|major|technical)\s+)*differences?\b",
    re.I,
)


def requested_differences(question):
    match = _COUNTED.search(question)
    if not match:
        return None
    count = match[1].lower()
    return int(count) if count.isdigit() else _COUNTS.index(count) + 1


def comparison_query(question):
    """Strip presentation instructions while retaining product numbers and qualifiers."""
    if not requested_differences(question):
        return question
    query = _COUNTED.sub("compare", question)
    return re.sub(r"\b(?:(?:list|show|give me|provide)\s+)?compare\s+between\b",
                  "compare", query, flags=re.I)


_DETAIL = re.compile(
    r"(?:please\s+)?(?:(?:explain|describe|elaborate on|expand on)"
    r"(?:\s+(?:it|this|that))?(?:\s+in (?:more )?detail(?:s)?)?|"
    r"tell me more(?: about (?:it|this|that))?|more details?|elaborate)"
    r"(?:\s+please)?[.!?]*", re.I,
)
DETAIL_SUFFIX = " Explain in detail."



_FOLLOW_UP = re.compile(
    r"^(?:"
    r"why(?:\s+is|\s+are|\s+does|\s+do|\s+was|\s+were)?|"
    r"what\s+about|"
    r"how\s+about|"
    r"how\s+(?:does|do|is|are|was|were)\s+"
    r"(?:it|they|this|that|these|those)|"
    r"where\s+(?:is|are|was|were)\s+"
    r"(?:it|they|this|that|these|those)|"
    r"when\s+(?:does|do|is|are|was|were)\s+"
    r"(?:it|they|this|that|these|those)|"
    r"which\s+(?:is|are)\s+"
    r"(?:it|they|this|that|these|those)|"
    r"can\s+it|does\s+it|is\s+it|"
    r"tell\s+me\s+more|explain\s+further"
    r")\b",
    re.I,
)

_PRONOUN_FOLLOW_UP = re.compile(
    r"\b(?:it|its|they|them|their|these|those|this|that)\b",
    re.I,
)

def _previous_subject(previous: str) -> str | None:
    """Extract a subject from a previous standalone question."""
    options = comparison_options(previous)

    if len(options) == 2:
        return " and ".join(options)

    patterns = (
        r"\bdefine\s+(.+?)(?:[?.!]|$)",
        r"\bwhat\s+is\s+(.+?)(?:[?.!]|$)",
        r"\bexplain\s+(.+?)(?:[?.!]|$)",
        r"\bhow\s+does\s+(.+?)\s+work(?:[?.!]|$)",
    )

    for pattern in patterns:
        match = re.search(pattern, previous, re.I)
        if match:
            subject = match.group(1).strip(" .?!")
            if subject:
                return subject

    return None


def resolve_question(question, previous=None):
    """Resolve simple conversational follow-ups without generating evidence."""
    question = question.strip()

    if _DETAIL.fullmatch(question):
        if not previous:
            return None
        return previous.removesuffix(DETAIL_SUFFIX) + DETAIL_SUFFIX

    # Preserve the existing comparison typo correction.
    pair = re.search(
        r"\b(diff[a-z]{4,10})\s+(bet[a-z]{2,7})\s+(?=.+\band\b)",
        question,
        re.I,
    )
    if (
        pair
        and not re.fullmatch(r"differences?\s+between\s+", pair[0], re.I)
        and SequenceMatcher(None, pair[1].lower(), "difference").ratio() >= .8
        and SequenceMatcher(None, pair[2].lower(), "between").ratio() >= .8
    ):
        question = (
            question[:pair.start()]
            + "difference between "
            + question[pair.end():]
        )

    if comparison_options(question) and not requested_differences(question):
        points = re.search(
            r"[,;.\s]+(?:mention|give|list|show|in)\s+([1-9]\d{0,2}|"
            + "|".join(_COUNTS)
            + r")\s+(?:key\s+)?points?[.?!]*$",
            question,
            re.I,
        )
        if points and re.search(r"\bdifferences?\s+between\b", question, re.I):
            question = re.sub(
                r"\bdifferences?\s+between\b",
                f"{points[1]} differences between",
                question[:points.start()],
                count=1,
                flags=re.I,
            )

    is_follow_up = (
        bool(_FOLLOW_UP.match(question))
        or bool(_PRONOUN_FOLLOW_UP.search(question))
        or question.lower() in {
            "why?",
            "how?",
            "what about it?",
            "and?",
        }
    )

    if not previous:
        return None if is_follow_up else question

    if not is_follow_up:
        return question

    subject = _previous_subject(previous)

    if not subject:
        return None

    # Replace only standalone pronouns. Do not alter technical product names.
    resolved = re.sub(
        r"\bits\b",
        subject,
        question,
        flags=re.I,
    )
    resolved = re.sub(
        r"\bit\b",
        subject,
        resolved,
        flags=re.I,
    )

    if resolved == question:
        resolved = f"Regarding {subject}, {question}"

    return resolved

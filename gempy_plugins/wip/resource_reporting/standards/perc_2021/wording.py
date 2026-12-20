"""Wording checks for resource disclosures (owner: B1).

Not a compliance tool. ``check_terms`` points at words a Competent Person may want to
reconsider when describing Mineral Resources; it never rewrites text and an empty
result does not mean the wording is acceptable.

Contract: ``check_terms`` flags terms that should not describe Mineral Resources (e.g.
"ore", "reserves") unless whitelisted as part of a commodity name ("iron ore");
it returns flags, never rewrites text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

#: Commodity names in common use that contain a flagged word. Passing ``whitelist`` to
#: ``check_terms`` replaces this tuple; extend it with ``DEFAULT_WHITELIST + (...)``.
DEFAULT_WHITELIST: Tuple[str, ...] = ('iron ore',)

_ORE_MESSAGE = ("'{term}' is usually kept out of Mineral Resource statements; "
                "describe the material as mineralisation or a Mineral Resource instead")
_RESERVE_MESSAGE = ("'{term}' refers to Mineral Reserves, a different category; "
                    "avoid it when stating Mineral Resources")

#: (pattern, message template) pairs, matched case-insensitively on whole words.
_FLAGGED_TERMS: Tuple[Tuple[str, str], ...] = (
    (r'ore[- ]?bod(?:y|ies)', _ORE_MESSAGE),   # before 'ores?' so 'ore body' is one flag
    (r'ores?', _ORE_MESSAGE),
    (r'reserves?', _RESERVE_MESSAGE),
)
_TERM_PATTERN = re.compile(r'\b(?:' + '|'.join(f'(?P<t{i}>{p})' for i, (p, _) in enumerate(_FLAGGED_TERMS)) + r')\b',
                           re.IGNORECASE)


@dataclass(frozen=True)
class TermFlag:
    term: str
    start: int
    end: int
    message: str


def _whitelist_spans(text: str, phrases: Iterable[str]) -> List[Tuple[int, int]]:
    spans = []
    for phrase in phrases:
        words = str(phrase).split()
        if not words:
            continue
        pattern = re.compile(r'\b' + r'\s+'.join(re.escape(w) for w in words) + r's?\b', re.IGNORECASE)
        spans.extend(match.span() for match in pattern.finditer(text))
    return spans


def check_terms(text: str, *, whitelist: Optional[Iterable[str]] = None) -> List[TermFlag]:
    """Flag 'ore' and 'reserve(s)' wording in ``text``.

    Matching is case-insensitive and on whole words: 'ore', 'ores', 'orebody',
    'ore body' and 'reserve(s)' are flagged; 'core', 'more' and 'preserve' are not. A
    match inside a whitelisted phrase (default ``DEFAULT_WHITELIST``: 'iron ore',
    also matched in the plural) is not flagged. ``whitelist`` replaces the default.

    Returns:
        ``TermFlag`` items in text order, with ``text[start:end] == term``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if isinstance(whitelist, str):
        raise TypeError("whitelist must be a sequence of phrases, not a single string")
    allowed = _whitelist_spans(text, DEFAULT_WHITELIST if whitelist is None else whitelist)
    flags = []
    for match in _TERM_PATTERN.finditer(text):
        start, end = match.span()
        if any(a <= start and end <= b for a, b in allowed):
            continue
        index = int(match.lastgroup[1:])
        flags.append(TermFlag(match.group(0), start, end, _FLAGGED_TERMS[index][1].format(term=match.group(0))))
    return flags

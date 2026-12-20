"""Wording checks for resource disclosures (Wave 0 stub; owner: B1).

Contract: ``check_terms`` flags terms that should not describe Mineral Resources (e.g.
"ore", "reserves") unless whitelisted as part of a commodity name ("iron ore");
it returns flags, never rewrites text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class TermFlag:
    term: str
    start: int
    end: int
    message: str


def check_terms(text: str, *, whitelist: Optional[Iterable[str]] = None) -> List[TermFlag]:
    raise NotImplementedError("Wave 1 (B1)")

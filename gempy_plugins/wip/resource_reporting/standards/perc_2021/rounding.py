"""Presentation rounding (Wave 0 stub; owner: B1).

Contract: rounding uses ``decimal.Decimal`` with ROUND_HALF_UP to significant figures
(never numpy's round-half-even). Contained metal is computed from UNROUNDED tonnes and
grades, then rounded. Rounded rows may not sum to the rounded total; ``SUM_NOTE``
says so. Example: 10,863,000 t at 8.23 % -> 11 Mt at 8.2 % with 2 significant figures.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Union

SUM_NOTE = "Totals may not add up because of rounding."


def round_sig(value: Union[float, Decimal, int], sf: int) -> Decimal:
    """Round ``value`` to ``sf`` significant figures, ROUND_HALF_UP."""
    raise NotImplementedError("Wave 1 (B1)")


def format_tonnes(tonnes: float, sf: int) -> str:
    """Rounded tonnes with a magnitude suffix, e.g. ``'11 Mt'``."""
    raise NotImplementedError("Wave 1 (B1)")


def format_grade(grade: float, unit: str, sf: int) -> str:
    """Rounded grade with its unit, e.g. ``'8.2 %'``."""
    raise NotImplementedError("Wave 1 (B1)")

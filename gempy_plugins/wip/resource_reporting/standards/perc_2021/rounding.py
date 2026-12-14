"""Presentation rounding for resource figures (owner: B1).

Not a compliance tool. These helpers format numbers for a disclosure; how many
significant figures to use, and how to qualify each category, remain the Competent
Person's decision, so every function takes ``sf`` explicitly (no default).

Contract: rounding uses ``decimal.Decimal`` with ROUND_HALF_UP to significant figures
(never numpy's round-half-even). Contained metal is computed from UNROUNDED tonnes and
grades, then rounded. Rounded rows may not sum to the rounded total; ``SUM_NOTE``
says so. Example: 10,863,000 t at 8.23 % -> 11 Mt at 8.2 % with 2 significant figures.

Floats are converted through their shortest ``repr`` before rounding, so ``2.675``
rounds to ``2.68`` as written, not as its binary approximation. Ties round away from
zero (``-0.125 -> -0.13`` at 2 sf).
"""
from __future__ import annotations

import math
import numbers
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Iterable, Optional, Union

SUM_NOTE = "Totals may not add up because of rounding."

#: Word placed before Inferred figures by ``qualify_inferred`` (our choice of word; the
#: CP may pass another qualifier).
INFERRED_QUALIFIER = "approximately"

_TONNE_UNITS = ((9, 'Gt'), (6, 'Mt'), (3, 'kt'), (0, 't'))

Number = Union[float, Decimal, int]


def _to_decimal(value: Number) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(f"expected a real number, got {type(value).__name__}")
    if isinstance(value, Decimal):
        decimal = value
    elif isinstance(value, numbers.Integral):
        decimal = Decimal(int(value))
    else:
        decimal = Decimal(repr(float(value)))
    if not decimal.is_finite():
        raise ValueError(f"cannot round a non-finite value ({value!r})")
    return decimal


def _check_sf(sf: int) -> int:
    if isinstance(sf, bool) or not isinstance(sf, numbers.Integral) or sf < 1:
        raise ValueError(f"sf must be a positive integer, got {sf!r}")
    return int(sf)


def round_sig(value: Union[float, Decimal, int], sf: int) -> Decimal:
    """Round ``value`` to ``sf`` significant figures, ROUND_HALF_UP.

    Returns a ``Decimal`` whose exponent keeps exactly ``sf`` significant digits, so
    ``round_sig(10_863_000, 2) == Decimal('1.1E+7')`` (equal to ``11000000``) and
    ``round_sig(1_000_000, 2)`` keeps the trailing zero (``1.0E+6``). Zero returns
    ``Decimal('0')``. Raises ``ValueError`` for NaN, infinity or ``sf < 1``.

    The result always carries ``sf`` digits, even when the input has fewer
    (``round_sig(1234, 6) == Decimal('1234.00')``). A float is read through
    ``repr(float(value))``, so a numpy ``float32`` is rounded from its float64 value,
    not from the digits it prints (``np.float32(2.675)`` is 2.67499995... and rounds
    to 2.67 at 3 sf); pass a ``Decimal`` or ``str``-exact value when ties matter.
    """
    sf = _check_sf(sf)
    decimal = _to_decimal(value)
    if decimal.is_zero():
        return Decimal(0)
    with localcontext() as context:
        context.prec = max(context.prec, len(decimal.as_tuple().digits) + sf + 2)
        exponent = decimal.adjusted() - sf + 1
        rounded = decimal.quantize(Decimal(1).scaleb(exponent), rounding=ROUND_HALF_UP)
        if rounded.adjusted() > decimal.adjusted():  # carried into a new digit, e.g. 9.96 -> 10.0
            rounded = rounded.quantize(Decimal(1).scaleb(exponent + 1), rounding=ROUND_HALF_UP)
    return rounded


def _plain(decimal: Decimal) -> str:
    """Fixed-point text of a Decimal (no exponent), keeping significant trailing zeros."""
    return format(decimal, 'f')


def format_tonnes(tonnes: float, sf: int) -> str:
    """Rounded tonnes with a magnitude suffix, e.g. ``'11 Mt'``.

    The suffix (``t``, ``kt``, ``Mt``, ``Gt``) is picked from the rounded value, so
    999,600 t at 3 sf gives ``'1.00 Mt'``. Negative or non-finite tonnes raise
    ``ValueError``.
    """
    rounded = round_sig(tonnes, sf)
    if rounded < 0:
        raise ValueError(f"tonnes must be non-negative, got {tonnes!r}")
    power, suffix = next(((p, s) for p, s in _TONNE_UNITS if not rounded.is_zero() and rounded.adjusted() >= p),
                         _TONNE_UNITS[-1])
    return f"{_plain(rounded.scaleb(-power))} {suffix}"


def format_grade(grade: float, unit: str, sf: int) -> str:
    """Rounded grade with its unit, e.g. ``'8.2 %'``. The unit string is required."""
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("a grade always carries a unit string, e.g. '%', 'g/t' or 'ppm'")
    return f"{_plain(round_sig(grade, sf))} {unit.strip()}"


def qualify_inferred(text: str, category, *, qualifier: str = INFERRED_QUALIFIER) -> str:
    """Prefix ``text`` with ``qualifier`` when ``category`` is Inferred; else return it unchanged.

    ``category`` is a ``contracts.Category`` or its value (``'inferred'``). Use it on
    already rounded figures: ``qualify_inferred(format_tonnes(t, 1), 'inferred')`` gives
    ``'approximately 10 Mt'``. The text is not qualified twice.
    """
    from ...contracts import Category

    if not isinstance(qualifier, str) or not qualifier.strip():
        raise ValueError("qualifier must be a non-empty string")
    if Category(category) is not Category.INFERRED:
        return text
    qualifier = qualifier.strip()
    if text.lower().startswith(qualifier.lower() + ' '):
        return text
    return f"{qualifier} {text}"


def sum_note(parts: Iterable[Number], sf: int, *, total: Optional[Number] = None) -> Optional[str]:
    """``SUM_NOTE`` if the rounded ``parts`` do not add up to the rounded total, else ``None``.

    ``parts`` are UNROUNDED values (row tonnes or contained content). ``total`` defaults
    to their exact unrounded sum (``math.fsum``); pass it when the total comes from
    elsewhere, e.g. ``contracts.rows_total``. Each part and the total are rounded to
    ``sf`` significant figures, as they would be displayed.
    """
    sf = _check_sf(sf)
    parts = list(parts)
    if total is None:
        total = math.fsum(float(p) for p in parts)
    rounded_parts = sum((round_sig(p, sf) for p in parts), Decimal(0))
    return None if rounded_parts == round_sig(total, sf) else SUM_NOTE

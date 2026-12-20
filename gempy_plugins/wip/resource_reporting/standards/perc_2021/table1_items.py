"""Table 1 item index with short paraphrases (Wave 0 stub; owner: B1).

Contract: ``TABLE1_ITEMS`` maps a namespaced ID (``T1-4.2(ii)``; clause items use
``C6.7``) to a ``Table1Item`` whose ``paraphrase`` is at most 8 words written for this
package (never the standard's wording). ``gempy_support`` names the functions/reports
whose evidence relates to the item; ``in_scope`` is False for items this package does
not address (CP certificate, QA/QC, ESG, Reserves, metal equivalents).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Tuple

if TYPE_CHECKING:
    from ...run_record import RunRecord


@dataclass(frozen=True)
class Table1Item:
    item_id: str
    section: str                 # bare Table 1 section number, e.g. '4.2' (no headings copied from the standard)
    paraphrase: str              # <= 8 words, own wording
    gempy_support: Tuple[str, ...] = ()
    in_scope: bool = True


#: Filled in Wave 1 (B1).
TABLE1_ITEMS: Dict[str, Table1Item] = {}


def evidence_index(run_record: 'RunRecord') -> Dict[str, list]:
    """Map every ``TABLE1_ITEMS`` ID to the evidence items recorded for it (empty list if none)."""
    raise NotImplementedError("Wave 1 (B1)")

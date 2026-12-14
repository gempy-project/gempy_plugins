"""Table 1 item index with short paraphrases (owner: B1).

Not a compliance tool. The index lists the items for which this package can record
evidence, and a few it deliberately leaves to others; it is not the full checklist,
and whether each item is addressed is the Competent Person's decision.

Contract: ``TABLE1_ITEMS`` maps a namespaced ID (``T1-4.2(ii)``; clause items use
``C6.7``) to a ``Table1Item`` whose ``paraphrase`` is at most 8 words written for this
package (never the standard's wording). ``gempy_support`` names the functions/reports
whose evidence relates to the item; ``in_scope`` is False for items this package does
not address (CP certificate, QA/QC, ESG, Reserves, metal equivalents).

``gempy_support`` always includes every ``contracts.REPORT_ITEM_IDS`` key that emits the
ID, so the two maps cannot drift apart. For clause items (``C...``), ``section`` is the
Table 1 section where the clause is usually addressed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Tuple

from ...contracts import REPORT_ITEM_IDS, is_clause_id, is_table1_id, validate_item_id

if TYPE_CHECKING:
    from ...run_record import RunRecord

#: Upper bound on paraphrase length, in words (DESIGN.md house rule).
MAX_PARAPHRASE_WORDS = 8


@dataclass(frozen=True)
class Table1Item:
    item_id: str
    section: str                 # bare Table 1 section number, e.g. '4.2' (no headings copied from the standard)
    paraphrase: str              # <= 8 words, own wording
    gempy_support: Tuple[str, ...] = ()
    in_scope: bool = True


# (item_id, section, paraphrase, extra support beyond REPORT_ITEM_IDS, in_scope)
_ITEMS: Tuple[Tuple[str, str, str, Tuple[str, ...], bool], ...] = (
    ('T1-3.1(vi)', '3.1', 'Drill spacing adequacy for continuity and categories',
     ('spacing.local_spacing', 'spacing.nominal_spacing'), True),
    ('T1-3.6', '3.6', 'QA/QC checks on sampling and assays', (), False),
    ('T1-3.7(i)', '3.7', 'How density was measured and sampled', ('BlockModel.set_density',), True),
    ('T1-3.7(iv)', '3.7', 'Density basis: moisture, voids, dry or wet', ('BlockModel.set_density',), True),
    ('T1-4.1(i)', '4.1', 'Geological model build and its assumptions', ('gempy.compute_model',), True),
    ('T1-4.1(v)', '4.1', 'Other geological interpretations and their impact', (), True),
    ('T1-4.2(ii)', '4.2', 'Estimation choices: capping, compositing, domains, extrapolation', (), True),
    ('T1-4.2(iii)', '4.2', 'Assumed relations between estimated variables', (), True),
    ('T1-4.2(iv)', '4.2', 'Software used, versions and run parameters', (), True),
    ('T1-4.2(v)', '4.2', 'Model checked against samples and production', (), True),
    ('T1-4.3', '4.3', 'Basis for eventual economic extraction prospects', (), True),
    ('T1-4.3(i)', '4.3', 'Geological inputs to the extraction test', (), True),
    ('T1-4.4(i)', '4.4', 'Grounds for assigning confidence categories', (), True),
    ('T1-4.5(v)', '4.5', 'Statement split by mining source', (), True),
    ('T1-4.5(vi)', '4.5', 'Change versus the previous estimate', (), True),
    ('T1-4.5(vii)', '4.5', 'Point at which tonnes are reported', (), True),
    ('T1-4.5(ix)', '4.5', 'Metal equivalent formula basis', (), False),
    ('T1-5.5', '5.5', 'Environmental, social and governance matters', (), False),
    ('T1-6.1', '6.1', 'Reserve estimate derived from the resource model', (), False),
    ('T1-9.1', '9.1', 'Competent Person details and sign-off', (), False),
    ('C6.7', '4.2', 'Inferred extrapolation: distance, share, basis, diagram', (), True),
    ('C6.19', '4.5', 'Words to avoid when stating resources', ('wording.check_terms',), True),
    ('C6.22', '4.5', 'Rounding and qualifying the reported estimates',
     ('rounding.round_sig', 'rounding.qualify_inferred', 'rounding.sum_note'), True),
    ('C6.15', '4.5', 'Combined categories shown beside individual figures', (), True),
    ('C6.16', '4.5', 'Contained content stated with tonnes and grades', (), True),
)


def _build_items() -> Dict[str, Table1Item]:
    emitters: Dict[str, list] = {}
    for producer, ids in REPORT_ITEM_IDS.items():
        for item_id in ids:
            emitters.setdefault(item_id, []).append(producer)
    items = {}
    for item_id, section, paraphrase, extra, in_scope in _ITEMS:
        if not (is_table1_id(validate_item_id(item_id)) or is_clause_id(item_id)):
            raise ValueError(f"{item_id!r} is not a Table 1 or clause ID")
        if len(paraphrase.split()) > MAX_PARAPHRASE_WORDS:
            raise ValueError(f"paraphrase of {item_id!r} exceeds {MAX_PARAPHRASE_WORDS} words")
        support = tuple(dict.fromkeys(emitters.get(item_id, []) + list(extra)))
        items[item_id] = Table1Item(item_id, section, paraphrase, support, in_scope)
    return items


TABLE1_ITEMS: Dict[str, Table1Item] = _build_items()


def evidence_index(run_record: 'RunRecord') -> Dict[str, list]:
    """Map every ``TABLE1_ITEMS`` ID to the evidence items recorded for it (empty list if none).

    Matching is on the exact ID: evidence under ``T1-4.3(i)`` is listed there, not
    under the section entry ``T1-4.3``. Keys follow ``TABLE1_ITEMS`` order. Items
    recorded under IDs outside ``TABLE1_ITEMS`` (such as ``X-`` IDs) are not listed;
    use ``RunRecord.by_item`` for those.
    """
    index: Dict[str, list] = {item_id: [] for item_id in TABLE1_ITEMS}
    for item in run_record.items:
        if item.item_id in index:
            index[item.item_id].append(item)
    return index

"""Run record: parameters, software versions and evidence (Wave 0 stub; owner: B1).

Contract C9: ``RunRecord.add(item_id, kind, payload, artefacts=(), summary=...)``
appends an ``contracts.EvidenceItem`` (IDs validated, C11); ``extend(report)`` appends
``report.to_evidence()`` for any ``contracts.Report``. Items keep insertion order.
``to_json`` is deterministic (sorted keys, numpy converted) apart from the recorded
timestamp; ``to_markdown`` groups items by ID. Not a compliance tool: the record lists
what the software did, the CP writes the disclosure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Union

from .contracts import EvidenceItem, EvidenceKind, Report


@dataclass
class RunRecord:
    title: str
    items: List[EvidenceItem] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def add(self, item_id: str, kind: Union[str, EvidenceKind], payload: Mapping[str, Any],
            artefacts: Sequence[str] = (), *, summary: str) -> EvidenceItem:
        raise NotImplementedError("Wave 1 (B1)")

    def extend(self, evidence: Union[Report, Iterable[EvidenceItem]]) -> None:
        raise NotImplementedError("Wave 1 (B1)")

    def software_versions(self, packages: Optional[Sequence[str]] = None) -> EvidenceItem:
        """Record installed versions (``importlib.metadata``) of ``packages`` (default: the
        gempy ecosystem plus numpy/scipy/torch/gstools) as a ``T1-4.2(iv)`` item
        (``contracts.REPORT_ITEM_IDS['RunRecord.software_versions']``), kind ``software``."""
        raise NotImplementedError("Wave 1 (B1)")

    def by_item(self, item_id: str) -> List[EvidenceItem]:
        raise NotImplementedError("Wave 1 (B1)")

    def to_json(self, path: Optional[str] = None) -> str:
        raise NotImplementedError("Wave 1 (B1)")

    def to_markdown(self, path: Optional[str] = None) -> str:
        raise NotImplementedError("Wave 1 (B1)")

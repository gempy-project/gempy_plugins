"""Run record: parameters, software versions and evidence (owner: B1).

Contract C9: ``RunRecord.add(item_id, kind, payload, artefacts=(), summary=...)``
appends an ``contracts.EvidenceItem`` (IDs validated, C11); ``extend(report)`` appends
``report.to_evidence()`` for any ``contracts.Report``. Items keep insertion order.
``to_json`` is deterministic (sorted keys, numpy converted) apart from the recorded
timestamp and run id; ``to_markdown`` groups items by ID. Not a compliance tool: the record lists
what the software did, the CP writes the disclosure.

The creation time is stored in ``metadata['created_utc']`` (ISO 8601) and a stable run
identifier in ``metadata['run_id']`` (a uuid4 hex string, Gate 2) when the record is
built, unless the caller supplies them; figure captions quote the run id, so a figure
and its record match unambiguously. ``RunRecord.from_json`` restores both, so ``from_json(r.to_json()).to_json()
== r.to_json()``. Serialising converts numpy values and maps NaN to ``null`` and
infinities to ``'inf'``/``'-inf'`` (``contracts.EvidenceItem.to_dict``), so those values
do not come back as floats.
"""
from __future__ import annotations

import datetime
import json
import platform
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from .contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind, Report, jsonable, validate_item_id

#: Packages recorded by ``software_versions()`` when ``packages`` is None (distribution
#: names for ``importlib.metadata``; packages that are not installed are recorded as None).
DEFAULT_PACKAGES = ('gempy', 'gempy_engine', 'gempy_plugins', 'gempy_viewer', 'gempy_probability',
                    'numpy', 'scipy', 'torch', 'gstools')

_DISCLAIMER = ("Not a compliance tool: this record lists what the software did. "
               "The Competent Person decides what is disclosed and how.")


@dataclass
class RunRecord:
    title: str
    items: List[EvidenceItem] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string")
        self.items = list(self.items)
        if not all(isinstance(item, EvidenceItem) for item in self.items):
            raise TypeError("items must be EvidenceItem instances")
        self.metadata = dict(self.metadata)
        self.metadata.setdefault(
            'created_utc', datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
        self.metadata.setdefault('run_id', uuid.uuid4().hex)

    # -- building -------------------------------------------------------------

    def add(self, item_id: str, kind: Union[str, EvidenceKind], payload: Mapping[str, Any],
            artefacts: Sequence[str] = (), *, summary: str) -> EvidenceItem:
        """Append one ``EvidenceItem`` (validated on construction) and return it."""
        item = EvidenceItem(item_id, kind, summary, dict(payload), tuple(artefacts))
        self.items.append(item)
        return item

    def extend(self, evidence: Union[Report, Iterable[EvidenceItem]]) -> None:
        """Append ``evidence.to_evidence()`` for a ``Report``, or every item of an iterable.

        Nothing is appended unless every element is an ``EvidenceItem``.
        """
        items = list(evidence.to_evidence() if isinstance(evidence, Report) else evidence)
        bad = [type(item).__name__ for item in items if not isinstance(item, EvidenceItem)]
        if bad:
            raise TypeError(f"extend() takes EvidenceItem instances or a Report; got {sorted(set(bad))}")
        self.items.extend(items)

    def software_versions(self, packages: Optional[Sequence[str]] = None) -> EvidenceItem:
        """Record installed versions (``importlib.metadata``) of ``packages`` (default: the
        gempy ecosystem plus numpy/scipy/torch/gstools) as a ``T1-4.2(iv)`` item
        (``contracts.REPORT_ITEM_IDS['RunRecord.software_versions']``), kind ``software``.

        Versions are read from package metadata, so nothing is imported. A package that is
        not installed is recorded with version ``None``. The Python version and platform
        are recorded too. The item is appended to the record and returned.

        Installed metadata can lag the code in use with editable installs, so for every
        name whose module is already imported (``sys.modules``; nothing new is imported)
        ``payload['imported']`` also records its ``__version__`` and source path, and
        ``payload['version_mismatch']`` lists the names whose imported version differs
        from the installed metadata (compared without the local ``+...`` label, which
        builds such as torch's ``+cu130`` add to ``__version__`` only); the summary
        names them. Modules not imported are recorded as ``None`` there. A package's
        ``__version__`` is recorded as the package sets it.
        """
        from importlib import metadata

        names = list(DEFAULT_PACKAGES if packages is None else packages)
        if isinstance(packages, str) or not all(isinstance(n, str) and n.strip() for n in names):
            raise TypeError("packages must be a sequence of distribution names")
        versions: Dict[str, Optional[str]] = {}
        for name in names:
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = None
        imported = {name: _imported_module(name) for name in names}
        mismatch = sorted(name for name, module in imported.items()
                          if module is not None and module['version'] is not None
                          and _public(module['version']) != _public(versions[name]))
        missing = sorted(n for n, v in versions.items() if v is None)
        summary = f"Installed versions of {len(versions) - len(missing)} of {len(versions)} packages recorded"
        summary += f" (not installed: {', '.join(missing)})." if missing else "."
        if mismatch:
            summary += (" Imported version differs from installed metadata for "
                        + ', '.join(f"{n} ({imported[n]['version']} imported, {versions[n] or 'no metadata'} "
                                    f"installed)" for n in mismatch) + '.')
        payload = dict(packages=versions, python=platform.python_version(), platform=platform.platform(),
                       implementation=sys.implementation.name, imported=imported, version_mismatch=mismatch)
        (item_id,) = REPORT_ITEM_IDS['RunRecord.software_versions']
        return self.add(item_id, EvidenceKind.SOFTWARE, payload, summary=summary)

    # -- reading --------------------------------------------------------------

    def by_item(self, item_id: str) -> List[EvidenceItem]:
        """Items recorded under exactly ``item_id``, in insertion order."""
        validate_item_id(item_id)
        return [item for item in self.items if item.item_id == item_id]

    def item_ids(self) -> List[str]:
        """Distinct item IDs in order of first appearance."""
        return list(dict.fromkeys(item.item_id for item in self.items))

    # -- serialising ----------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return dict(title=self.title, metadata=jsonable(self.metadata), items=[i.to_dict() for i in self.items])

    def to_json(self, path: Optional[str] = None) -> str:
        """Deterministic JSON text (sorted keys, indent 2); also written to ``path`` if given."""
        text = json.dumps(self.to_dict(), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        if path is not None:
            Path(path).write_text(text, encoding='utf-8')
        return text

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> 'RunRecord':
        """Rebuild a record from ``to_json`` output: JSON text, or the path of a JSON file.

        A ``Path``, or a string whose first non-blank character is not ``{``, is read as
        a file path; any other string is parsed as JSON text.
        """
        if isinstance(source, Path) or not str(source).lstrip().startswith('{'):
            source = Path(source).read_text(encoding='utf-8')
        data = json.loads(source)
        items = [EvidenceItem(d['item_id'], d['kind'], d['summary'], d.get('payload', {}), tuple(d.get('artefacts', ())))
                 for d in data.get('items', [])]
        return cls(title=data['title'], items=items, metadata=data.get('metadata', {}))

    def to_markdown(self, path: Optional[str] = None) -> str:
        """Markdown summary with one section per item ID (first-appearance order).

        Each item shows its kind and summary, its payload as JSON and its artefacts.
        Also written to ``path`` if given.
        """
        lines = [f"# {self.title}", "", f"_{_DISCLAIMER}_", ""]
        metadata = jsonable(self.metadata)
        if metadata:
            lines += ["| Key | Value |", "|---|---|"]
            lines += [f"| {key} | {_cell(value)} |" for key, value in sorted(metadata.items())]
            lines.append("")
        if not self.items:
            lines += ["No evidence recorded.", ""]
        for item_id in self.item_ids():
            lines += [f"## {item_id}", ""]
            for item in self.by_item(item_id):
                lines.append(f"- **{item.kind}**: {item.summary}")
                payload = item.to_dict()['payload']
                if payload:
                    body = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False)
                    lines += ["", "  ```json"] + [f"  {line}" for line in body.splitlines()] + ["  ```", ""]
                for artefact in item.artefacts:
                    lines.append(f"  - artefact: `{artefact}`")
            lines.append("")
        text = '\n'.join(lines).rstrip('\n') + '\n'
        if path is not None:
            Path(path).write_text(text, encoding='utf-8')
        return text


def _cell(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return text.replace('|', '\\|').replace('\n', ' ')


def _imported_module(name: str) -> Optional[Dict[str, Optional[str]]]:
    """``__version__`` and source directory of an already imported module, else ``None``.

    The distribution name is mapped to a module name by replacing ``-`` with ``_``; only
    ``sys.modules`` is read, so nothing is imported.
    """
    module = sys.modules.get(name.replace('-', '_'))
    if module is None:
        return None
    version = getattr(module, '__version__', None)
    source = getattr(module, '__file__', None)
    if source:
        path = str(Path(source).resolve().parent)
    else:                                            # namespace package
        locations = list(getattr(module, '__path__', None) or ())
        path = str(Path(locations[0]).resolve()) if locations else None
    return dict(version=None if version is None else str(version), path=path)


def _public(version: Optional[str]) -> Optional[str]:
    """Version string without its local label (``'2.11.0+cu130'`` -> ``'2.11.0'``)."""
    return None if version is None else version.split('+', 1)[0]

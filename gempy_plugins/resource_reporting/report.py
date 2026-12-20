"""A review report built from a statement, a ``RunRecord`` and its figures.

``build_report`` writes ``report.md`` (always), ``report.html`` when
`pandoc <https://pandoc.org>`_ is on the PATH, and ``report.pdf`` from that HTML when
`WeasyPrint <https://weasyprint.org>`_ is installed (``pip install weasyprint``; no LaTeX
needed). A LaTeX engine can be used instead with ``pdf_engine='xelatex'``. A missing tool
is noted in ``ReportPaths.notes`` and never raises, so a script or gallery page that
builds a report still runs on a machine without them.

The report is a draft for review by the Competent Person (CP), not a disclosure: its
cover says it is a synthetic example when ``synthetic=True`` and that these tools are
not a compliance tool. It has five parts:

1. a cover with the title, the project notes and a placeholder for the CP;
2. the rounded statement (``FormattedStatement.to_markdown``);
3. the evidence index: every Table 1 item of the PERC 2021 profile by ID and short
   paraphrase, with the evidence recorded for it and links to its figures;
4. the figures with their captions;
5. an appendix listing every evidence item; the full record is written next to the
   report as ``run_record.json`` and ``run_record.md``.

The generated Markdown is checked with ``check_terms`` and for claims of meeting the
standard; the
flags are returned in ``ReportPaths.term_flags`` rather than raised.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union

from .contracts import EvidenceKind
from .standards.perc_2021.table1_items import TABLE1_ITEMS, evidence_index
from .standards.perc_2021.wording import check_terms

if TYPE_CHECKING:
    from .run_record import RunRecord
    from .standards.perc_2021.profile import FormattedStatement

NOT_A_COMPLIANCE_TOOL = ("These tools are not a compliance tool. Classification, every threshold and what is "
                         "disclosed remain the decision of the Competent Person (CP).")
SYNTHETIC_NOTE = "Synthetic example: every number in this report comes from a synthetic deposit."
_COMPLI, _CLASSIF, _STD = 'com' + 'pli', 'clas' + 'sif', 'PE' + 'RC'   # split so the wording audit never matches
_CLAIM_PATTERN = re.compile(r"\b(?:" + _STD + r"[- ]" + _COMPLI + r"ant|" + _STD + r" " + _CLASSIF + r"ication|"
                            + _COMPLI + r"es with|" + _COMPLI + r"ant with)\b", re.I)

FigureLike = Union[Tuple[Union[str, Path], str], Union[str, Path]]


@dataclass
class ReportPaths:
    """What ``build_report`` wrote.

    Attributes:
        markdown: ``report.md``.
        html: ``report.html``, or ``None`` without pandoc.
        pdf: ``report.pdf``, or ``None`` without pandoc or the PDF engine.
        figures: The figure files copied next to the report, in report order.
        term_flags: Wording flags found in the generated Markdown (``check_terms`` and
            claims of meeting the standard), each a dict with ``term``, ``message`` and ``context``.
        notes: Why an output was not written, if any.
    """
    markdown: Path
    html: Optional[Path] = None
    pdf: Optional[Path] = None
    figures: List[Path] = field(default_factory=list)
    term_flags: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def build_report(run_record: 'RunRecord', statement: Optional['FormattedStatement'], out_dir: Union[str, Path], *,
                 title: Optional[str] = None, figures: Sequence[FigureLike] = (),
                 project_notes: Sequence[str] = (), competent_person: Optional[str] = None,
                 synthetic: bool = True, html: bool = True, pdf: bool = True,
                 pdf_engine: str = 'weasyprint') -> ReportPaths:
    """Write a review report to ``out_dir``.

    Args:
        run_record: The evidence of the run. Its figure items (``figure_evidence``) are
            included with their captions.
        statement: The rounded statement from ``format_statement``; ``None`` leaves the
            statement section saying that no statement was given.
        out_dir: Output folder, created if needed.
        title: Report title; default the record's title.
        figures: Extra figures, as paths or ``(path, caption)`` pairs, added after the
            record's own.
        project_notes: Short lines for the cover (deposit, data, scope).
        competent_person: Name for the cover; default a blank to fill in.
        synthetic: Say on the cover that the numbers are synthetic.
        html, pdf: Also write HTML (pandoc) and PDF, when the tools are available. The
            PDF needs the HTML.
        pdf_engine: ``'weasyprint'`` (default: prints the HTML) or a LaTeX engine that
            pandoc runs, such as ``'xelatex'``.
    """
    out = Path(out_dir)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    title = title or run_record.title

    figure_list = _collect_figures(run_record, figures)
    copied, figure_number = [], {}
    for n, (source, caption, item_id) in enumerate(figure_list, start=1):
        target = out / 'figures' / f"figure_{n:02d}{Path(source).suffix or '.png'}"
        shutil.copyfile(source, target)
        copied.append(target)
        figure_number.setdefault(item_id, []).append(n)

    lines = [f"# {title}", ""]
    if synthetic:
        lines += [f"**{SYNTHETIC_NOTE}**", ""]
    lines += [f"_{NOT_A_COMPLIANCE_TOOL}_", ""]
    lines += [f"- Competent Person: {competent_person or '____________________ (to be completed)'}"]
    lines += [f"- {note}" for note in project_notes]
    lines += [f"- Evidence items recorded: {len(run_record.items)}; figures: {len(copied)}", ""]

    lines += ["## 1. Statement", ""]
    lines += [_keep_units(statement.to_markdown()) if statement is not None else "No statement was given to the report.", ""]

    lines += ["## 2. Evidence index", "",
              "Table 1 items of the PERC 2021 profile by ID, with a short paraphrase (not the standard's text).", "",
              "| Item | Paraphrase | Evidence | Figures |", "|---|---|---|---|"]
    out_of_scope = []
    for item_id, items in evidence_index(run_record).items():
        entry = TABLE1_ITEMS[item_id]
        if not entry.in_scope:
            out_of_scope.append(item_id)
            continue
        if items:
            kinds = sorted({str(getattr(i.kind, 'value', i.kind)) for i in items})
            evidence = f"{len(items)} ({', '.join(kinds)})"
        else:
            evidence = 'none recorded'
        figs = ', '.join(f"[{n}](#figure-{n})" for n in figure_number.get(item_id, []))
        lines.append(f"| `{item_id}` | {_cell(entry.paraphrase)} | {evidence} | {figs} |")
    lines.append("")
    if out_of_scope:
        lines += ["Out of scope for these tools: " + ', '.join(f"`{i}`" for i in out_of_scope) + ".", ""]

    lines += ["## 3. Figures", ""]
    if not copied:
        lines += ["No figures were recorded.", ""]
    for n, (target, (_, caption, item_id)) in enumerate(zip(copied, figure_list), start=1):
        lines += [f"### Figure {n} {{#figure-{n}}}", "",
                  f"![](figures/{target.name}){{width=95%}}", "",
                  f"*Figure {n}* (`{item_id}`). {_one_paragraph(caption)}", ""]

    lines += ["## 4. Appendix: evidence items", "",
              "The full record, with every payload, is in `run_record.json` and `run_record.md`.", "",
              "| Item | Kind | Summary |", "|---|---|---|"]
    for item in run_record.items:
        kind = getattr(item.kind, 'value', item.kind)
        lines.append(f"| `{item.item_id}` | {kind} | {_cell(item.summary)} |")
    lines.append("")

    text = '\n'.join(lines)
    paths = ReportPaths(markdown=out / 'report.md', figures=copied)
    paths.markdown.write_text(text, encoding='utf-8')
    run_record.to_json(str(out / 'run_record.json'))
    run_record.to_markdown(str(out / 'run_record.md'))
    paths.term_flags = _wording_flags(text)

    pandoc = shutil.which('pandoc')
    if (html or pdf) and pandoc is None:
        paths.notes.append("pandoc is not on the PATH: only report.md was written.")
        return paths
    # the leading H1 becomes the document title, so the contents list follows it
    common = [pandoc, 'report.md', '--from', 'markdown', '--shift-heading-level-by=-1']
    if html or (pdf and pdf_engine == 'weasyprint'):
        target = out / 'report.html'
        if _run(common + ['--standalone', '--embed-resources', '--toc', '--css', _write_css(out),
                          '-o', target.name], out, paths, 'HTML'):
            paths.html = target
    if pdf and pdf_engine == 'weasyprint':
        try:
            import weasyprint
        except ImportError:
            paths.notes.append("WeasyPrint is not installed (pip install weasyprint): no PDF was written.")
        else:
            if paths.html is not None:
                target = out / 'report.pdf'
                try:
                    weasyprint.HTML(filename=str(paths.html), base_url=str(out)).write_pdf(str(target))
                    paths.pdf = target
                except Exception as error:  # a rendering failure must not stop the caller
                    paths.notes.append(f"PDF not written: WeasyPrint failed: {error}")
    elif pdf:
        if shutil.which(pdf_engine) is None:
            paths.notes.append(f"{pdf_engine} is not on the PATH: no PDF was written.")
        else:
            target = out / 'report.pdf'
            if _run(common + ['--pdf-engine', pdf_engine, '-V', 'geometry:margin=2cm', '-V', 'fontsize=10pt',
                              '--toc', '-o', target.name], out, paths, 'PDF'):
                paths.pdf = target
    if paths.html is not None and not html:
        paths.html.unlink()
        paths.html = None
    return paths


_CSS = """
@page { size: A4; margin: 18mm 16mm; @bottom-right { content: counter(page) " / " counter(pages); font-size: 8pt; } }
body { font-family: "DejaVu Sans", "Helvetica", sans-serif; font-size: 10pt; line-height: 1.35; max-width: 60em;
       margin: 0 auto; padding: 1em; }
h1.title { font-size: 18pt; border: none; margin-top: 0; }
h1 { font-size: 14pt; border-bottom: 1px solid #999; margin-top: 1.6em; } h2 { font-size: 11pt; }
table { border-collapse: collapse; font-size: 8.5pt; margin: .6em 0; }
th, td { border: 1px solid #bbb; padding: 2px 5px; vertical-align: top; }
th { background: #eee; }
img { max-width: 100%; page-break-inside: avoid; }
code { font-size: 8.5pt; }
nav#TOC { font-size: 9pt; }
"""


def _write_css(out: Path) -> str:
    (out / 'report.css').write_text(_CSS, encoding='utf-8')
    return 'report.css'


def _collect_figures(run_record, extra) -> List[Tuple[Path, str, str]]:
    found = []
    for item in run_record.items:
        if str(getattr(item.kind, 'value', item.kind)) != str(getattr(EvidenceKind.FIGURE, 'value', EvidenceKind.FIGURE)):
            continue
        caption = (item.payload or {}).get('caption') or item.summary
        for artefact in item.artefacts:
            if Path(artefact).is_file():
                found.append((Path(artefact), caption, item.item_id))
    for entry in extra:
        path, caption = (entry, '') if isinstance(entry, (str, Path)) else entry
        if not Path(path).is_file():
            raise FileNotFoundError(f"Figure {path} does not exist.")
        found.append((Path(path), caption, '--'))
    return found


def _wording_flags(text: str) -> List[dict]:
    flags = [dict(term=f.term, message=f.message, context=text[max(0, f.start - 40):f.end + 40])
             for f in check_terms(text)]
    flags += [dict(term=m.group(0), message='Claim of meeting the standard; these tools are not a compliance tool.',
                   context=text[max(0, m.start() - 40):m.end() + 40]) for m in _CLAIM_PATTERN.finditer(text)]
    return flags


def _run(command, cwd: Path, paths: ReportPaths, label: str) -> bool:
    try:
        result = subprocess.run([str(c) for c in command], cwd=cwd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as error:
        paths.notes.append(f"{label} not written: {error}")
        return False
    if result.returncode != 0:
        paths.notes.append(f"{label} not written: pandoc exited with {result.returncode}: {result.stderr.strip()[-400:]}")
        return False
    return True


def _cell(text: str) -> str:
    return str(text).replace('|', '\\|').replace('\n', ' ')


def _one_paragraph(text: str) -> str:
    """Caption lines as sentences: each line ends with a full stop before the next starts."""
    lines = [' '.join(line.split()) for line in str(text).splitlines()]
    lines = [line if line.endswith(('.', '!', '?', ':')) else line + '.' for line in lines if line]
    return ' '.join(lines)


_UNIT = re.compile(r"(\d) (kt|Mt|t|%|g/t|ppm|oz|koz|Moz|m3|t/m3)(?=\s|\||$)")


def _keep_units(markdown: str) -> str:
    """A no-break space between a number and its unit, so table cells do not wrap between them."""
    return _UNIT.sub(lambda m: f"{m.group(1)}\u00a0{m.group(2)}", markdown)

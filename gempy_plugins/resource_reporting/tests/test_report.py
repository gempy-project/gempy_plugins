"""``build_report``: Markdown structure, wording checks and the optional pandoc outputs."""
import shutil

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gempy_plugins.resource_reporting.contracts import EvidenceItem, EvidenceKind  # noqa: E402
from gempy_plugins.resource_reporting.report import NOT_A_COMPLIANCE_TOOL, SYNTHETIC_NOTE, build_report  # noqa: E402
from gempy_plugins.resource_reporting.run_record import RunRecord  # noqa: E402
from gempy_plugins.resource_reporting.standards.perc_2021.profile import format_statement  # noqa: E402
from gempy_plugins.resource_reporting.tests.test_profile import three_categories  # noqa: E402


def _record(tmp_path):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    path = tmp_path / 'swath.png'
    fig.savefig(path)
    plt.close(fig)
    record = RunRecord('Tiny project')
    record.add('T1-4.2(iii)', EvidenceKind.METHOD, {'domains': 2}, summary='Ordinary kriging in two domains.')
    record.items.append(EvidenceItem('T1-4.2(v)', EvidenceKind.FIGURE, 'Swath plot.',
                                     {'caption': 'Swath of estimate against composites.'}, (str(path),)))
    return record


def test_markdown_has_every_part(tmp_path):
    out = tmp_path / 'report'
    paths = build_report(_record(tmp_path), format_statement(three_categories(), sf=2), out,
                         project_notes=['Two fault blocks, 16 holes.'], html=False, pdf=False)
    text = paths.markdown.read_text()
    for needle in ('# Tiny project', SYNTHETIC_NOTE, NOT_A_COMPLIANCE_TOOL, '## 1. Statement', '## 2. Evidence index',
                   '## 3. Figures', '## 4. Appendix', '`T1-4.2(iii)`', 'Two fault blocks', '(to be completed)',
                   'Swath of estimate against composites.', '[1](#figure-1)'):
        assert needle in text
    assert [p.name for p in paths.figures] == ['figure_01.png']
    assert (out / 'run_record.json').is_file() and (out / 'run_record.md').is_file()
    assert paths.term_flags == []
    assert paths.html is None and paths.pdf is None


_CLAIM = 'PE' + 'RC-' + 'com' + 'pliant'   # split so the wording audit never matches this file


def test_wording_flags_are_reported(tmp_path):
    paths = build_report(_record(tmp_path), None, tmp_path / 'r', project_notes=['A ' + _CLAIM + ' ore body.'],
                         html=False, pdf=False)
    terms = sorted(flag['term'].lower() for flag in paths.term_flags)
    assert _CLAIM.lower() in terms and 'ore body' in terms


def test_without_pandoc_only_markdown(tmp_path, monkeypatch):
    real_which = shutil.which
    monkeypatch.setattr(shutil, 'which', lambda name, *a, **k: None if name == 'pandoc' else real_which(name, *a, **k))
    paths = build_report(_record(tmp_path), None, tmp_path / 'r')
    assert paths.markdown.is_file() and paths.html is None and paths.pdf is None
    assert any('pandoc' in note for note in paths.notes)


def _has_weasyprint():
    try:
        import weasyprint  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.skipif(shutil.which('pandoc') is None or not _has_weasyprint(), reason='needs pandoc and WeasyPrint')
def test_html_and_pdf_with_pandoc(tmp_path):
    paths = build_report(_record(tmp_path), format_statement(three_categories(), sf=2), tmp_path / 'r')
    assert paths.notes == []
    assert paths.html.is_file() and paths.html.stat().st_size > 1000
    assert paths.pdf.is_file() and paths.pdf.read_bytes()[:4] == b'%PDF'


def test_caption_lines_become_sentences_and_units_stay_with_numbers(tmp_path):
    from gempy_plugins.resource_reporting.report import _keep_units, _one_paragraph
    assert _one_paragraph('Swath of the estimate\nEvidence figure for review') == \
        'Swath of the estimate. Evidence figure for review.'
    assert _keep_units('| 39.9 kt | 1.07 % |') == '| 39.9 kt | 1.07 % |'

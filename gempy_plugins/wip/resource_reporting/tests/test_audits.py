"""Package-wide audits of the house rules in DESIGN.md (owner F5). Offline.

1. Wording: no label that presents output as meeting the standard, in any file of the
   package (code, docs, examples, rst, md), including negated and hyphenated forms.
   Only the explicit phrase "not a compliance tool" is allowed (no per-file allowlist).
   Claims of meeting, conforming or adhering to, or certification against a standard
   are flagged when they name it; "the standard" unnamed stays neutral wording.
2. No numeric defaults in the threshold-bearing modules (``THRESHOLD_MODULES`` of
   ``test_contracts``), extended to class/static methods, dataclass fields and numpy
   scalars, and required threshold arguments in the other modules.
3. Table 1 index: paraphrases of at most 8 words, every frozen report ID indexed.
4. No committed copy of the standard: no ``perc*.txt``/``perc*.pdf`` file tracked, no
   document files in the package, and no file carrying more than 50 KB of prose.
5. Import hygiene for package modules not yet listed in ``STUB_MODULES``.
6. Every ``*Report``/``*Result`` class (and every frozen report producer) has
   ``to_evidence``.

The forbidden labels are assembled from fragments so that this file does not match its
own audit; no text of the standard appears here.
"""
import dataclasses
import importlib
import inspect
import numbers
import pkgutil
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, is_extra_id
from gempy_plugins.wip.resource_reporting.standards.perc_2021.table1_items import TABLE1_ITEMS

from .test_contracts import REPO_ROOT, STUB_MODULES, THRESHOLD_MODULES

PACKAGE = 'gempy_plugins.wip.resource_reporting'
PACKAGE_DIR = Path(__file__).resolve().parents[1]
OPTIONAL = ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', 'gempy_probability', 'mmgpy')
#: property_estimation modules added for resource reporting (the new ones; see DESIGN.md ownership).
NEW_PROPERTY_ESTIMATION_MODULES = sorted(m for m in STUB_MODULES if m.startswith('gempy_plugins.property_estimation.'))

_SKIP_DIRS = {'__pycache__', '.pytest_cache', '.benchmarks', '.approval_tests_temp'}


def _git_ls_files(*paths) -> list:
    result = subprocess.run(['git', 'ls-files', '-z', '--', *paths], cwd=REPO_ROOT, capture_output=True, timeout=60)
    if result.returncode != 0:
        pytest.skip(f"git ls-files unavailable: {result.stderr.decode(errors='replace')[:200]}")
    return [REPO_ROOT / p for p in result.stdout.decode().split('\0') if p]


def _package_files() -> list:
    """Every file under the package directory (tracked or not) plus tracked files elsewhere
    whose path names the package (docs or gallery examples added outside it)."""
    files = {p for p in PACKAGE_DIR.rglob('*') if p.is_file() and not (_SKIP_DIRS & set(p.parts))
             and not p.name.endswith('.received.txt')}
    files |= {p for p in _git_ls_files() if 'resource_reporting' in p.as_posix() and p.is_file()}
    return sorted(files)


def _text(path: Path):
    try:
        return path.read_text(encoding='utf-8')
    except (UnicodeDecodeError, OSError):
        return None                                  # binary files (figures) carry no wording


def _package_modules() -> list:
    """Importable modules of the package, excluding tests and examples."""
    package = importlib.import_module(PACKAGE)
    names = [PACKAGE]
    for info in pkgutil.walk_packages(package.__path__, PACKAGE + '.'):
        parts = info.name.split('.')
        if 'tests' in parts or 'examples' in parts:
            continue
        names.append(info.name)
    return sorted(names)


# ---------------------------------------------------------------------------
# 1. wording
# ---------------------------------------------------------------------------

ALLOWED_PHRASE = 'not a compliance tool'
_SEP = r'[\s_\-]*'                 # whitespace, hyphen or underscore between the tokens of a label
_COMPLI = 'com' + 'pli'            # stem of the forbidden labels, split so this file never matches itself
_CLASSIF = 'clas' + 'sif'
_STD = 'pe' + 'rc'
FORBIDDEN_PATTERNS = {
    'standard name + stem label': _STD + _SEP + r'(?:2021' + _SEP + r')?' + _COMPLI,
    'standard name + category-scheme label': _STD + _SEP + r'(?:2021' + _SEP + r')?' + _CLASSIF,
    'stem word': r'\b' + _COMPLI + r'(?:ant|ance|antly)\b',
    'negated stem word': r'\bnon' + _SEP + _COMPLI,
    'claim to comply with a standard': r'\bcompl(?:y|ies|ied|ying)' + _SEP + 'with' + _SEP + r'(?:the' + _SEP
                                       + r')?(?:' + _STD + r'|standard|code|reporting)',
    'claim to meet the standard': r'\b(?:meets?|satisf(?:y|ies)|in accordance with)' + _SEP + r'(?:the' + _SEP
                                  + r')?' + _STD,
    'standard name + conformity label': _STD + _SEP + r'(?:2021' + _SEP + r')?(?:conform|certif|adher)',
    'claim to conform to the standard': r'\b(?:conform(?:s|ed|ing)?|adher(?:e|es|ed|ing)|certifi(?:ed|cation))'
                                        + _SEP + r'(?:to|with|under|against|by)' + _SEP + r'(?:the' + _SEP + r')?'
                                        + _STD,
}
_FORBIDDEN = {label: re.compile(pattern) for label, pattern in FORBIDDEN_PATTERNS.items()}
_COMMENT_PREFIX = re.compile(r'(?m)^[ \t]*#+:?[ \t]?')   # '# ' or '#: ' at the start of a comment line
_EMPHASIS = re.compile(r'[*`]')                         # rst/markdown emphasis and literal marks


def wording_violations(text: str) -> list:
    """``(label, matched text)`` for every forbidden label in ``text``.

    Line-leading comment markers (``#``, ``#:``) and emphasis marks (``*``, backticks)
    are removed and whitespace is collapsed first, because labels wrap across comment
    lines in sphinx-gallery examples and across lines in docstrings and markdown; then
    every occurrence of the allowed phrase is removed. There is no per-file allowlist.
    """
    normalised = _EMPHASIS.sub('', _COMMENT_PREFIX.sub('', text.lower()))
    normalised = re.sub(r'\s+', ' ', normalised).replace(ALLOWED_PHRASE, ' ')
    return [(label, match.group(0)) for label, pattern in _FORBIDDEN.items() for match in pattern.finditer(normalised)]


@pytest.mark.parametrize('text', [
    _STD.upper() + '-' + _COMPLI + 'ant statement',
    'This is not ' + _STD.upper() + ' ' + _COMPLI + 'ant.',
    'output is ' + _STD.upper() + '_' + _COMPLI + 'ant',
    _STD.upper() + ' 2021 ' + _COMPLI + 'ance check',
    'a ' + _STD.upper() + ' ' + _CLASSIF + 'ication of the cells',
    _STD + '-' + _CLASSIF + 'ied blocks',
    'Fully ' + _COMPLI + 'ant figures',
    'non-' + _COMPLI + 'ant rows',
    'Non ' + _COMPLI + 'ance with',
    'the statement ' + 'complies with the ' + _STD.upper() + ' code',
    'this table meets the ' + _STD.upper() + ' requirements',
    'not a\n    ' + _COMPLI + 'ance check',                       # close to the allowed phrase, still flagged
    '# the output is ' + _STD.upper() + '\n# ' + _COMPLI + 'ant',       # label wrapped across comment lines
    '#: **not a ' + _COMPLI + 'ance**\n#: check',                      # wrapped near-miss in a comment
    'figures that conform to the ' + _STD.upper() + ' standard',
    'an ' + _STD.upper() + '-conformant statement',
    _STD.upper() + ' certified blocks',
    'the workflow adheres to ' + _STD.upper(),
    'certified under ' + _STD + ' 2021',
])
def test_wording_audit_flags_forbidden_labels(text):
    assert wording_violations(text), text


@pytest.mark.parametrize('text', [
    'Not a compliance tool. Classification remains the CP decision.',
    'The package is **not a\n   ' + _COMPLI + 'ance tool**.',      # wrapped allowed phrase
    'a profile oriented to the ' + _STD.upper() + ' Reporting Standard 2021',
    'standards/' + _STD + '_2021/table1_items.py',
    "FORBIDDEN_FRAGMENTS = ('" + _COMPLI + "an', '" + _STD + "')",  # test fragment, not a label
    'classification criteria chosen by the CP',
    '# The package is **not a\n# ' + _COMPLI + 'ance\n# tool**.',     # allowed phrase wrapped across '# ' lines
    '    #: *not a ' + _COMPLI + 'ance*\n    #: tool',                 # indented '#:' comment, split emphasis
    'The package is ``not a ' + _COMPLI + 'ance tool``.',             # rst literal
    'no claim of meeting the standard',                             # 'the standard' unnamed is neutral
    'claims to meet the standard',
    'x = 1  # see issue #12 on ' + _STD + '_2021 paths',
])
def test_wording_audit_allows_neutral_text(text):
    assert wording_violations(text) == []


def test_no_forbidden_compliance_wording_in_the_package():
    files = _package_files()
    scanned = 0
    problems = []
    for path in files:
        text = _text(path)
        if text is None:
            continue
        scanned += 1
        problems += [f"{path.relative_to(REPO_ROOT)}: {label}: {match!r}"
                     for label, match in wording_violations(text)]
    names = {p.name for p in files}
    assert {'DESIGN.md', 'README.rst', '__init__.py', 'statement.py'} <= names and scanned > 40
    assert not problems, '\n'.join(problems)


# ---------------------------------------------------------------------------
# 2. no numeric defaults
# ---------------------------------------------------------------------------

def _is_numeric_default(value) -> bool:
    return (isinstance(value, numbers.Number) or isinstance(value, np.generic)) and not isinstance(value, (bool, np.bool_))


def _callables_of(obj):
    """Functions of a module-level object: plain functions, and for classes their methods
    including static/class methods and nested classes."""
    if inspect.isfunction(obj):
        yield obj
    elif inspect.isclass(obj):
        for member in vars(obj).values():
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if inspect.isfunction(member):
                yield member
            elif inspect.isclass(member) and member.__module__ == obj.__module__:
                yield from _callables_of(member)


def numeric_defaults(module_name: str) -> list:
    module = importlib.import_module(module_name)
    found = []
    for name, obj in vars(module).items():
        if name.startswith('_') or getattr(obj, '__module__', None) != module.__name__:
            if name.upper().startswith('DEFAULT') and _is_numeric_default(obj):
                found.append(f"{module_name}.{name} = {obj!r}")
            continue
        for function in _callables_of(obj):
            for parameter in inspect.signature(function).parameters.values():
                if _is_numeric_default(parameter.default):
                    found.append(f"{module_name}.{function.__qualname__}({parameter.name}={parameter.default!r})")
        if inspect.isclass(obj) and dataclasses.is_dataclass(obj):
            for field_ in dataclasses.fields(obj):
                if _is_numeric_default(field_.default):
                    found.append(f"{module_name}.{name}.{field_.name} = {field_.default!r}")
    return found


def test_threshold_module_list_covers_the_threshold_bearing_modules():
    rpeee = [m for m in _package_modules() if m == f'{PACKAGE}.rpeee' or m.startswith(f'{PACKAGE}.rpeee.')]
    assert len(rpeee) >= 5
    required = set(rpeee) | {f'{PACKAGE}.{m}' for m in ('contracts', 'extrapolation', 'spacing', 'classification')}
    assert required <= set(THRESHOLD_MODULES), sorted(required - set(THRESHOLD_MODULES))


@pytest.mark.parametrize('module_name', THRESHOLD_MODULES)
def test_threshold_modules_have_no_numeric_defaults_extended(module_name):
    assert numeric_defaults(module_name) == []


def test_numeric_default_audit_detects_static_methods_fields_and_numpy_scalars(tmp_path, monkeypatch):
    source = ("import dataclasses\nimport numpy as np\n"
              "DEFAULT_FACTOR = 1.5\n"
              "@dataclasses.dataclass\nclass Spec:\n    cut: float = 0.3\n"
              "    @staticmethod\n    def make(level=0.9):\n        pass\n"
              "    @classmethod\n    def build(cls, size=np.float64(2.)):\n        pass\n"
              "def ok(flag=True, name='x', value=None):\n    pass\n")
    (tmp_path / 'audit_probe_module.py').write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    found = numeric_defaults('audit_probe_module')
    sys.modules.pop('audit_probe_module', None)
    assert len(found) == 5, found        # constant, field, dataclass __init__ parameter, staticmethod, classmethod
    assert not any('ok(' in f for f in found)


def _required_arguments():
    from gempy_plugins.wip.resource_reporting import classification, indicators, panels, rpeee, statement
    from gempy_plugins.wip.resource_reporting.standards.perc_2021 import profile
    return [
        (panels.panel_intervals, ('level',)),
        (indicators.LocalSpacingOptions, ('n_holes', 'plane')),
        (statement.build_statement, ('reference_point', 'density_basis')),
        (profile.format_statement, ('sf',)),
        (classification.ClassificationCriteria, ('rules', 'rationale', 'convention_label', 'smoothing',
                                                 'fallback')),
        (rpeee.block_value, ('density', 'grade_factor')),
        (rpeee.compute_pit_shell, ('slopes',)),
        (rpeee.breakeven_cutoff, ('price', 'recovery', 'costs', 'selling_cost')),
        (rpeee.min_contiguous_volume, ('volume_m3', 'connectivity')),
        (rpeee.CutoffRule, ('variable', 'op', 'value', 'basis')),
        (rpeee.QualitySpec, ('limits', 'priority', 'basis')),
        (rpeee.EconomicParameters, ('price', 'recovery', 'mining_cost', 'processing_cost', 'selling_cost',
                                    'revenue_factor', 'slope_deg', 'basis')),
    ]


def test_threshold_arguments_are_required():
    problems = []
    for function, names in _required_arguments():
        parameters = inspect.signature(function).parameters
        missing = [n for n in names if n not in parameters]
        defaulted = [n for n in names if n in parameters and parameters[n].default is not inspect.Parameter.empty]
        if missing or defaulted:
            problems.append((function.__qualname__, missing, defaulted))
    assert not problems, problems


# ---------------------------------------------------------------------------
# 3. Table 1 index
# ---------------------------------------------------------------------------

def test_table1_paraphrases_are_at_most_eight_words():
    assert TABLE1_ITEMS
    long = {k: item.paraphrase for k, item in TABLE1_ITEMS.items() if len(item.paraphrase.split()) > 8}
    assert not long, long


def test_every_report_item_id_is_indexed_or_extra():
    for producer, ids in REPORT_ITEM_IDS.items():
        for item_id in ids:
            if is_extra_id(item_id):
                assert item_id.startswith('X-') and item_id not in TABLE1_ITEMS, (producer, item_id)
            else:
                assert item_id in TABLE1_ITEMS, (producer, item_id)


# ---------------------------------------------------------------------------
# 4. no committed copy of the standard
# ---------------------------------------------------------------------------

PROSE_LIMIT_BYTES = 50_000
PROSE_SUFFIXES = {'.md', '.rst', '.txt', '.html', '.htm', '.tex', ''}
DOCUMENT_SUFFIXES = {'.pdf', '.doc', '.docx', '.odt', '.epub', '.rtf'}
#: Named exemptions with their own ceiling. DESIGN.md (the frozen contracts) was already
#: about 56 KB at Gate 2; it is our own text, but it may not grow without bound.
PROSE_EXEMPTIONS = {'DESIGN.md': 80_000}


def prose_bytes(path: Path, text: str) -> int:
    """Bytes of prose: the whole file for text documents, strings and comments for Python."""
    if path.suffix == '.py':
        total = 0
        try:
            for token in tokenize.generate_tokens(iter(text.splitlines(keepends=True)).__next__):
                if token.type in (tokenize.STRING, tokenize.COMMENT):
                    total += len(token.string.encode('utf-8'))
        except (tokenize.TokenError, SyntaxError):
            return len(text.encode('utf-8'))
        return total
    if path.suffix.lower() in PROSE_SUFFIXES or path.suffix.lower() in ('.ipynb', '.json', '.yml', '.yaml'):
        return len(text.encode('utf-8'))
    return 0


def test_no_copy_of_the_standard_is_tracked():
    pattern = re.compile(r'^' + _STD + r'.*\.(?:txt|pdf)$', re.IGNORECASE)
    tracked = _git_ls_files()
    assert len(tracked) > 50
    offenders = [p.relative_to(REPO_ROOT).as_posix() for p in tracked if pattern.match(p.name)]
    assert not offenders, offenders


def test_no_document_files_in_the_package():
    offenders = [p.relative_to(REPO_ROOT).as_posix() for p in _package_files() if p.suffix.lower() in DOCUMENT_SUFFIXES]
    assert not offenders, offenders


def test_no_file_carries_more_than_50kb_of_prose():
    sizes = {}
    for path in _package_files():
        text = _text(path)
        if text is not None:
            sizes[path] = prose_bytes(path, text)
    assert len(sizes) > 40
    offenders = []
    for path, size in sizes.items():
        limit = PROSE_EXEMPTIONS.get(path.name, PROSE_LIMIT_BYTES) if path.parent == PACKAGE_DIR \
            else PROSE_LIMIT_BYTES
        if size > limit:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: {size} bytes of prose > {limit}")
    assert not offenders, '\n'.join(offenders)


def test_prose_measure_counts_python_strings_and_comments_only():
    code = 'x = 1  # note\ny = "abc"\n' + 'z = [' + '1, ' * 1000 + ']\n'
    assert prose_bytes(Path('m.py'), code) == len('# note') + len('"abc"')
    assert prose_bytes(Path('notes.md'), 'a' * 10) == 10
    assert prose_bytes(Path('figure.png'), 'a' * 10) == 0


# ---------------------------------------------------------------------------
# 5. import hygiene for modules not yet listed in STUB_MODULES
# ---------------------------------------------------------------------------

def test_every_package_module_imports_without_optional_dependencies():
    modules = _package_modules()
    assert f'{PACKAGE}.statement' in modules and f'{PACKAGE}.rpeee.pit_shell' in modules
    extra = [m for m in modules if m not in STUB_MODULES]   # STUB_MODULES are checked in test_contracts
    if not extra:
        return
    code = ("import sys, importlib\n"
            f"for name in {extra!r}:\n"
            "    importlib.import_module(name)\n"
            f"print(sorted(m for m in {OPTIONAL!r} if m in sys.modules))\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]', (extra, result.stdout[-500:])


# ---------------------------------------------------------------------------
# 6. every report has to_evidence
# ---------------------------------------------------------------------------

#: Producers registered under a bare REPORT_ITEM_IDS key (module -> classes).
BARE_KEY_PRODUCERS = {
    f'{PACKAGE}.indicators': ('ConfidenceIndicators',),
    f'{PACKAGE}.panels': ('PanelIntervals',),
    f'{PACKAGE}.statement': ('ResourceStatement', 'StatementDiff'),
    f'{PACKAGE}.standards.perc_2021.profile': ('FormattedStatement',),
    f'{PACKAGE}.rpeee.cutoff': ('BreakevenCutoff',),
    f'{PACKAGE}.evaluation.metrics': ('MetricsReport',),
    'gempy_plugins.property_estimation.multivariate': ('PropertyFieldSet', 'DerivedAggregate', 'CorrelationReport'),
}
_KEY_MODULES = {
    'capping': 'gempy_plugins.property_estimation.capping',
    'compositing': 'gempy_plugins.property_estimation.compositing',
    'tonnage': 'gempy_plugins.property_estimation.tonnage',
    'validation': 'gempy_plugins.property_estimation.validation',
    'spacing': f'{PACKAGE}.spacing',
    'extrapolation': f'{PACKAGE}.extrapolation',
    'geological_uncertainty': f'{PACKAGE}.geological_uncertainty',
    'contracts': f'{PACKAGE}.contracts',
}


def _has_to_evidence(cls) -> bool:
    return callable(getattr(cls, 'to_evidence', None))


def test_every_report_and_result_class_has_to_evidence():
    checked, missing = [], []
    for module_name in _package_modules() + NEW_PROPERTY_ESTIMATION_MODULES:
        module = importlib.import_module(module_name)
        for name, obj in vars(module).items():
            if not inspect.isclass(obj) or obj.__module__ != module_name or name.startswith('_') or name == 'Report':
                continue
            if name.endswith(('Report', 'Result')):
                checked.append(f"{module_name}.{name}")
                if not _has_to_evidence(obj):
                    missing.append(f"{module_name}.{name}")
    assert len(checked) >= 10, checked
    assert not missing, missing


def test_every_frozen_report_producer_has_to_evidence():
    checked = []
    for key in REPORT_ITEM_IDS:
        module_key, _, class_name = key.partition('.')
        if module_key in _KEY_MODULES and class_name and class_name[0].isupper():
            cls = getattr(importlib.import_module(_KEY_MODULES[module_key]), class_name)
            assert _has_to_evidence(cls), key
            checked.append(key)
    for module_name, names in BARE_KEY_PRODUCERS.items():
        module = importlib.import_module(module_name)
        for name in names:
            assert _has_to_evidence(getattr(module, name)), f"{module_name}.{name}"
            checked.append(name)
    assert len(checked) >= 20, checked

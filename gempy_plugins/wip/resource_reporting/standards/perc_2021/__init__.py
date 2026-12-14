"""Helpers oriented to the PERC Reporting Standard 2021 (owner: B1).

Not a compliance tool. These helpers format numbers, index evidence by Table 1 item
and flag wording; whether a report meets the standard is the Competent Person's
decision. No text of the standard is reproduced here: Table 1 items carry namespaced
IDs (``T1-4.2(ii)``) and short paraphrases written for this package.
"""
from .profile import FormattedStatement, format_statement
from .rounding import SUM_NOTE, format_grade, format_tonnes, qualify_inferred, round_sig, sum_note
from .table1_items import TABLE1_ITEMS, Table1Item, evidence_index
from .wording import TermFlag, check_terms

__all__ = ['FormattedStatement', 'format_statement', 'SUM_NOTE', 'TABLE1_ITEMS', 'Table1Item', 'TermFlag', 'check_terms', 'evidence_index', 'format_grade',
           'format_tonnes', 'qualify_inferred', 'round_sig', 'sum_note']

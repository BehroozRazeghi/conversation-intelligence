# SPDX-License-Identifier: Apache-2.0
"""Text normalisation for scoring, and small helpers shared by extraction and evidence checks."""
from __future__ import annotations

import re

_ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
_TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']
_ORDINAL = {'one': 'first', 'two': 'second', 'three': 'third', 'five': 'fifth', 'eight': 'eighth', 'nine': 'ninth', 'twelve': 'twelfth'}
FILLERS = frozenset('um uh uhm erm er eh hmm hm mm mmm mhm mmhm huh ah oh'.split())
_SPELLING = {'okay': 'ok', "'kay": 'ok', 'kay': 'ok', 'alright': 'all right', 'yeah': 'yeah', 'yep': 'yeah', 'yup': 'yeah',
             'gonna': 'going to', 'wanna': 'want to', 'gotta': 'got to', 'kinda': 'kind of', 'sorta': 'sort of',
             "'cause": 'because', 'cause': 'because', 'cuz': 'because', 'dunno': "don't know", 'mister': 'mr', 'doctor': 'dr'}
# British spellings (AMI transcripts) folded to the American forms most recognizers write.
_BRITISH = {'colour': 'color', 'colours': 'colors', 'coloured': 'colored', 'grey': 'gray', 'centre': 'center', 'centres': 'centers',
            'favourite': 'favorite', 'favourites': 'favorites', 'behaviour': 'behavior', 'programme': 'program', 'programmes': 'programs',
            'labour': 'labor', 'neighbour': 'neighbor', 'flavour': 'flavor', 'honour': 'honor', 'humour': 'humor', 'metre': 'meter',
            'metres': 'meters', 'theatre': 'theater', 'licence': 'license', 'defence': 'defense', 'judgement': 'judgment',
            'catalogue': 'catalog', 'cancelled': 'canceled', 'travelling': 'traveling', 'travelled': 'traveled', 'modelling': 'modeling',
            'labelled': 'labeled', 'labelling': 'labeling', 'analyse': 'analyze', 'analysed': 'analyzed', 'analysing': 'analyzing'}
_ISE = re.compile(r'^(recogn|organ|real|character|summar|optim|custom|standard|minim|maxim|priorit|categor|apolog|emphas|final|general|'
                  r'special|visual|util|normal|memor|author|critic|synchron|personal|familiar)is(e|ed|es|ing|er|ers|ation|ations)$')
_NONSPEECH = re.compile(r'\[[^\]]*\]|\([^)]*\)|<[^>]*>')
_NUMBER = re.compile(r'(?<![\w.])(\$|£|€)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(st|nd|rd|th|%|s)?(?![\w])')
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def number_to_words(n: int) -> str:
    """Cardinal number in English words, 0 to 999,999,999."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ('' if n % 10 == 0 else ' ' + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + ' hundred' + ('' if n % 100 == 0 else ' ' + number_to_words(n % 100))
    for value, name in ((1_000_000, 'million'), (1000, 'thousand')):
        if n >= value:
            return number_to_words(n // value) + ' ' + name + ('' if n % value == 0 else ' ' + number_to_words(n % value))
    raise ValueError(n)


def _ordinal(words: str) -> str:
    head, _, last = words.rpartition(' ')
    last = _ORDINAL.get(last) or (last[:-1] + 'ieth' if last.endswith('y') else last + 'th')
    return f'{head} {last}'.strip()


def _spell_number(match: re.Match) -> str:
    currency, integer, fraction, suffix = match.groups()
    n = int(integer.replace(',', ''))
    if n > 999_999_999:
        return match.group(0)
    if suffix in ('st', 'nd', 'rd', 'th'):
        return ' ' + _ordinal(number_to_words(n)) + ' '
    if suffix == 's' and not fraction and 1000 <= n <= 2099 and n % 10 == 0:      # "1990s"
        words = number_to_words(n // 100) + ' ' + (number_to_words(n % 100) if n % 100 else 'hundred')
        return ' ' + (words[:-1] + 'ies' if words.endswith('y') else words + 's') + ' '
    if not fraction and not currency and not suffix and 1100 <= n <= 2099 and ',' not in integer:   # years: "nineteen ninety"
        words = number_to_words(n // 100) + ' ' + ('hundred' if n % 100 == 0 else ('oh ' if n % 100 < 10 else '') + number_to_words(n % 100)) \
            if not 2000 <= n <= 2009 else number_to_words(n)
    else:
        words = number_to_words(n)
    if fraction:
        words += ' point ' + ' '.join(_ONES[int(d)] for d in fraction)
    if currency:
        words += {'$': ' dollars', '£': ' pounds', '€': ' euros'}[currency]
    if suffix == '%':
        words += ' percent'
    return ' ' + words + ' '


def normalize(text: str, remove_fillers: bool = True) -> list[str]:
    """Words for scoring: lower case, no punctuation, digits spelled out, common spelling variants unified,
    non-speech tags and (by default) hesitations removed. The same function is applied to reference and
    hypothesis, so a choice here can only remove differences that are not recognition errors."""
    text = text.lower().replace('’', "'").replace('‘', "'").replace('&', ' and ')
    text = _NONSPEECH.sub(' ', text)
    text = _NUMBER.sub(_spell_number, text)
    text = text.replace('-', ' ').replace('_', ' ')
    out: list[str] = []
    for token in _TOKEN.findall(text.replace(" '", ' ').replace("' ", ' ')):
        if remove_fillers and token in FILLERS:
            continue
        token = _BRITISH.get(token) or _ISE.sub(r'\1iz\2', token)
        out.extend(_SPELLING.get(token, token).split())
    return out


def fold(text: str) -> tuple[str, list[int]]:
    """Case-, punctuation- and whitespace-insensitive form of ``text`` and, per folded char, its source offset."""
    out, index, space = [], [], False
    for i, ch in enumerate(text.lower().replace('’', "'")):
        if ch.isalnum() or ch == "'":
            if space and out:
                out.append(' ')
                index.append(i)
            out.append(ch)
            index.append(i)
            space = False
        else:
            space = True
    return ''.join(out), index


def contains_quote(quote: str, source: str, min_chars: int = 8) -> bool:
    """True if ``quote`` occurs in ``source`` ignoring case, punctuation and spacing."""
    needle = fold(quote)[0]
    return len(needle) >= min_chars and needle in fold(source)[0]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

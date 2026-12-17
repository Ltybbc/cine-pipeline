"""Target-language validation, Russian number/abbreviation verbalization, and transliteration."""

from __future__ import annotations

import re

_CYR_CHARS_RE = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")
_LAT_CHARS_RE = re.compile(r"[A-Za-z]")
_MIXED_SCRIPT_RE = re.compile(
    r"(?:[А-Яа-яЁёІіЇїЄєҐґ]+[A-Za-z]+|[A-Za-z]+[А-Яа-яЁёІіЇїЄєҐґ]+)"
)
_LATIN_PHRASE_RE = re.compile(r"\b[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+\b")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
_ANY_ALPHA_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_CJK_CHARS_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_TARGET_LANGS: frozenset[str] = frozenset({"zh", "ja", "ko"})

_UNITS_M = (
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_UNITS_F = (
    "ноль",
    "одна",
    "две",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_TEENS = (
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
)
_TENS = (
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
)
_HUNDREDS = (
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
)
_ORDINAL_UNITS_PREP = {
    1: "первом",
    2: "втором",
    3: "третьем",
    4: "четвёртом",
    5: "пятом",
    6: "шестом",
    7: "седьмом",
    8: "восьмом",
    9: "девятом",
}
_ORDINAL_TEENS_PREP = {
    10: "десятом",
    11: "одиннадцатом",
    12: "двенадцатом",
    13: "тринадцатом",
    14: "четырнадцатом",
    15: "пятнадцатом",
    16: "шестнадцатом",
    17: "семнадцатом",
    18: "восемнадцатом",
    19: "девятнадцатом",
}
_ORDINAL_TENS_PREP = {
    2: "двадцатом",
    3: "тридцатом",
    4: "сороковом",
    5: "пятидесятом",
    6: "шестидесятом",
    7: "семидесятом",
    8: "восьмидесятом",
    9: "девяностом",
}
_ORDINAL_UNITS_NOM = {
    1: "первый",
    2: "второй",
    3: "третий",
    4: "четвёртый",
    5: "пятый",
    6: "шестой",
    7: "седьмой",
    8: "восьмой",
    9: "девятый",
}
_ORDINAL_TEENS_NOM = {
    10: "десятый",
    11: "одиннадцатый",
    12: "двенадцатый",
    13: "тринадцатый",
    14: "четырнадцатый",
    15: "пятнадцатый",
    16: "шестнадцатый",
    17: "семнадцатый",
    18: "восемнадцатый",
    19: "девятнадцатый",
}
_ORDINAL_TENS_NOM = {
    2: "двадцатый",
    3: "тридцатый",
    4: "сороковой",
    5: "пятидесятый",
    6: "шестидесятый",
    7: "семидесятый",
    8: "восьмидесятый",
    9: "девяностый",
}

_ABBREV_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bт\.\s*е\.", re.IGNORECASE), "то есть"),
    (re.compile(r"\bт\.\s*д\.", re.IGNORECASE), "так далее"),
    (re.compile(r"\bт\.\s*п\.", re.IGNORECASE), "тому подобное"),
    (re.compile(r"\bи\s+др\.", re.IGNORECASE), "и другие"),
    (re.compile(r"\bмлрд\.?(?=\s|$|[,.!?])", re.IGNORECASE), "миллиардов"),
    (re.compile(r"\bмлн\.?(?=\s|$|[,.!?])", re.IGNORECASE), "миллионов"),
    (re.compile(r"\bтыс\.", re.IGNORECASE), "тысяч"),
    (re.compile(r"\bСША\b"), "эс шэ а"),
    (re.compile(r"\bФБР\b"), "эф бэ эр"),
    (re.compile(r"\bЦРУ\b"), "цэ эр у"),
    (re.compile(r"\bДНК\b"), "дэ эн ка"),
    (re.compile(r"\bИИ\b"), "и и"),
    (re.compile(r"\bVIP\b", re.IGNORECASE), "вип"),
    (re.compile(r"\bOK\b", re.IGNORECASE), "окей"),
    (re.compile(r"\bОК\b"), "окей"),
)

_UNIT_FORMS: dict[str, tuple[str, str, str]] = {
    "км": ("километр", "километра", "километров"),
    "кг": ("килограмм", "килограмма", "килограммов"),
    "мм": ("миллиметр", "миллиметра", "миллиметров"),
    "см": ("сантиметр", "сантиметра", "сантиметров"),
    "м": ("метр", "метра", "метров"),
    "г": ("грамм", "грамма", "граммов"),
    "л": ("литр", "литра", "литров"),
    "$": ("доллар", "доллара", "долларов"),
    "€": ("евро", "евро", "евро"),
    "₽": ("рубль", "рубля", "рублей"),
}

_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_DECIMAL_RE = re.compile(r"(?<![\w.])(-?\d+)[.,](\d+)(?![\w.])")
_YEAR_PREP_RE = re.compile(r"\b(в|о|при)\s+(1[0-9]{3}|20[0-9]{2})\s+году\b", re.IGNORECASE)
_YEAR_NOM_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\s*г\.", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(-?\d+)\s*%")
_DOLLAR_PREFIX_RE = re.compile(r"\$\s*(-?\d+)\b")
_NUM_UNIT_RE = re.compile(r"\b(-?\d+)\s*(км|кг|мм|см|м|г|л)(?=\s|$|[,.!?])", re.IGNORECASE)
_NUM_CURRENCY_RE = re.compile(r"\b(-?\d+)\s*([$€₽])")
_INT_RE = re.compile(r"(?<![\w])(-?\d+)(?![\w])")


def _ru_plural(n: int, form1: str, form2: str, form5: str) -> str:
    val = abs(n) % 100
    if 11 <= val <= 19:
        return form5
    last = val % 10
    if last == 1:
        return form1
    if 2 <= last <= 4:
        return form2
    return form5


def _triplet_to_ru_words(n: int, *, feminine: bool = False) -> list[str]:
    if n <= 0:
        return []
    parts: list[str] = []
    h = n // 100
    rem = n % 100
    if h > 0:
        parts.append(_HUNDREDS[h])
    if 10 <= rem <= 19:
        parts.append(_TEENS[rem - 10])
    else:
        t = rem // 10
        u = rem % 10
        if t > 0:
            parts.append(_TENS[t])
        if u > 0:
            parts.append(_UNITS_F[u] if feminine else _UNITS_M[u])
    return parts


def int_to_ru_words(n: int, *, feminine: bool = False) -> str:
    """Convert an integer to spoken Russian words."""
    if n == 0:
        return "ноль"
    parts: list[str] = []
    if n < 0:
        parts.append("минус")
        n = abs(n)

    if n >= 1_000_000_000_000:
        return " ".join([*parts, *(_UNITS_M[int(ch)] for ch in str(n))])

    scales: tuple[tuple[int, bool, tuple[str, str, str] | None], ...] = (
        (1_000_000_000, False, ("миллиард", "миллиарда", "миллиардов")),
        (1_000_000, False, ("миллион", "миллиона", "миллионов")),
        (1_000, True, ("тысяча", "тысячи", "тысяч")),
        (1, feminine, None),
    )
    rem = n
    for divisor, is_fem, forms in scales:
        chunk = rem // divisor
        rem %= divisor
        if chunk == 0:
            continue
        parts.extend(_triplet_to_ru_words(chunk, feminine=is_fem))
        if forms is not None:
            parts.append(_ru_plural(chunk, *forms))
    return " ".join(parts)


def _year_to_ru_ordinal(year: int, *, prepositional: bool) -> str:
    prefix_val = (year // 100) * 100
    tail = year % 100
    if tail == 0:
        if year == 2000:
            return "двухтысячном" if prepositional else "двухтысячный"
        hundreds = year // 100
        base = int_to_ru_words(hundreds * 100)
        return base

    words = int_to_ru_words(prefix_val).split()
    if 1 <= tail <= 9:
        ord_word = (_ORDINAL_UNITS_PREP if prepositional else _ORDINAL_UNITS_NOM)[tail]
        words.append(ord_word)
    elif 10 <= tail <= 19:
        ord_word = (_ORDINAL_TEENS_PREP if prepositional else _ORDINAL_TEENS_NOM)[tail]
        words.append(ord_word)
    else:
        t = tail // 10
        u = tail % 10
        if u == 0:
            words.append((_ORDINAL_TENS_PREP if prepositional else _ORDINAL_TENS_NOM)[t])
        else:
            words.append(_TENS[t])
            words.append((_ORDINAL_UNITS_PREP if prepositional else _ORDINAL_UNITS_NOM)[u])
    return " ".join(words)


def _replace_decimal(match: re.Match[str]) -> str:
    int_str, frac_str = match.group(1), match.group(2)
    int_val = int(int_str)
    prefix = "минус " if int_str.startswith("-") and int_val == 0 else ""
    whole_words = int_to_ru_words(int_val, feminine=True)
    whole_unit = _ru_plural(abs(int_val), "целая", "целых", "целых")

    if len(frac_str) <= 3:
        frac_val = int(frac_str)
        frac_words = int_to_ru_words(frac_val, feminine=True)
        if len(frac_str) == 1:
            frac_unit = _ru_plural(frac_val, "десятая", "десятых", "десятых")
        elif len(frac_str) == 2:
            frac_unit = _ru_plural(frac_val, "сотая", "сотых", "сотых")
        else:
            frac_unit = _ru_plural(frac_val, "тысячная", "тысячных", "тысячных")
        return f"{prefix}{whole_words} {whole_unit} {frac_words} {frac_unit}"

    digits_words = " ".join(_UNITS_M[int(ch)] for ch in frac_str)
    return f"{prefix}{whole_words} {whole_unit} {digits_words}"


def verbalize_numbers_and_abbreviations(text: str, *, target_language: str = "ru") -> str:
    """Convert numbers, years, decimals, percentages, and abbreviations to spoken words."""
    if not text or not text.strip():
        return text
    norm_lang = (target_language or "ru").strip().lower().split("-", 1)[0]
    if norm_lang != "ru":
        return text

    out = text
    for pattern, repl in _ABBREV_REPLACEMENTS:
        out = pattern.sub(repl, out)

    def _replace_time(m: re.Match[str]) -> str:
        hh = int_to_ru_words(int(m.group(1)))
        mm_raw = m.group(2)
        if mm_raw == "00":
            mm = "ноль ноль"
        elif mm_raw.startswith("0"):
            mm = "ноль " + int_to_ru_words(int(mm_raw))
        else:
            mm = int_to_ru_words(int(mm_raw))
        return f"{hh} {mm}"

    out = _TIME_RE.sub(_replace_time, out)
    out = _DECIMAL_RE.sub(_replace_decimal, out)
    out = _YEAR_PREP_RE.sub(
        lambda m: f"{m.group(1)} {_year_to_ru_ordinal(int(m.group(2)), prepositional=True)} году",
        out,
    )
    out = _YEAR_NOM_RE.sub(
        lambda m: f"{_year_to_ru_ordinal(int(m.group(1)), prepositional=False)} год",
        out,
    )
    out = _PERCENT_RE.sub(
        lambda m: f"{int_to_ru_words(int(m.group(1)))} "
        f"{_ru_plural(int(m.group(1)), 'процент', 'процента', 'процентов')}",
        out,
    )
    out = _DOLLAR_PREFIX_RE.sub(
        lambda m: f"{int_to_ru_words(int(m.group(1)))} "
        f"{_ru_plural(int(m.group(1)), *_UNIT_FORMS['$'])}",
        out,
    )
    out = _NUM_UNIT_RE.sub(
        lambda m: f"{int_to_ru_words(int(m.group(1)))} "
        f"{_ru_plural(int(m.group(1)), *_UNIT_FORMS[m.group(2).lower()])}",
        out,
    )
    out = _NUM_CURRENCY_RE.sub(
        lambda m: f"{int_to_ru_words(int(m.group(1)))} "
        f"{_ru_plural(int(m.group(1)), *_UNIT_FORMS[m.group(2)])}",
        out,
    )
    out = _INT_RE.sub(lambda m: int_to_ru_words(int(m.group(1))), out)
    return re.sub(r"\s+", " ", out).strip()


def validate_target_language_line(
    text: str,
    *,
    target_language: str = "ru",
    source_language: str = "en",
) -> tuple[bool, str]:
    """Validate that *text* matches *target_language* script with no untranslated/hybrid leaks."""
    plain = re.sub(r"\+", "", text or "").strip()
    if not plain:
        return (False, "empty")
    if not _ANY_ALPHA_RE.search(plain):
        return (True, "no_letters_ok")

    norm_target = (target_language or "ru").strip().lower().split("-", 1)[0]
    norm_source = (source_language or "en").strip().lower().split("-", 1)[0]

    if norm_target not in _CJK_TARGET_LANGS and _CJK_CHARS_RE.search(plain):
        return (False, "unexpected_cjk_chars")

    if _MIXED_SCRIPT_RE.search(plain):
        return (False, "mixed_script_word")

    if norm_target in ("ru", "uk"):
        cyr_cnt = len(_CYR_CHARS_RE.findall(plain))
        lat_cnt = len(_LAT_CHARS_RE.findall(plain))
        if cyr_cnt == 0:
            return (False, "missing_cyrillic")
        if _LATIN_PHRASE_RE.search(plain):
            return (False, "untranslated_latin_phrase")
        if _LATIN_WORD_RE.search(plain) or (
            (cyr_cnt + lat_cnt) > 0 and (lat_cnt / float(cyr_cnt + lat_cnt)) > 0.10
        ):
            return (False, "untranslated_latin_word")
        return (True, "ok")

    if norm_target in ("en", "de", "fr", "es", "it", "pt", "pl") and norm_source != norm_target:
        cyr_cnt = len(_CYR_CHARS_RE.findall(plain))
        lat_cnt = len(_LAT_CHARS_RE.findall(plain))
        if (cyr_cnt + lat_cnt) > 0 and cyr_cnt > lat_cnt:
            return (False, "unexpected_cyrillic")
    return (True, "ok")


_DIGRAPHS_TO_RU: tuple[tuple[str, str], ...] = (
    ("shch", "щ"),
    ("sch", "ш"),
    ("tion", "шн"),
    ("sion", "жн"),
    ("ph", "ф"),
    ("th", "т"),
    ("ch", "ч"),
    ("sh", "ш"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
    ("qu", "кв"),
    ("ck", "к"),
    ("oo", "у"),
    ("ee", "и"),
    ("ea", "и"),
    ("ai", "эй"),
    ("ay", "эй"),
    ("ey", "эй"),
    ("ou", "ау"),
    ("ow", "оу"),
    ("wh", "в"),
    ("wr", "р"),
    ("kn", "н"),
)
_CHAR_TO_RU: dict[str, str] = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "y": "й",
    "z": "з",
}


def _transliterate_word_to_ru(word: str) -> str:
    low = word.lower()
    out: list[str] = []
    idx = 0
    while idx < len(low):
        matched = False
        for dig, rep in _DIGRAPHS_TO_RU:
            if low.startswith(dig, idx):
                out.append(rep)
                idx += len(dig)
                matched = True
                break
        if not matched:
            ch = low[idx]
            out.append(_CHAR_TO_RU.get(ch, ch))
            idx += 1
    res = "".join(out)
    if word and word[0].isupper() and res:
        return res[0].upper() + res[1:]
    return res


def transliterate_latin_to_ru_fallback(text: str) -> str:
    """Last-resort deterministic phonetic transliteration of Latin tokens to Cyrillic."""
    if not text or not text.strip():
        return text
    return re.sub(r"[A-Za-z]+", lambda m: _transliterate_word_to_ru(m.group(0)), text)

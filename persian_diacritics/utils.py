"""Utility functions and optional SQLite dictionary access."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Iterable


DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
PERSIAN_WORD_RE = re.compile(
    r"^[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06FA-\u06FC"
    r"\u067E\u0686\u0698\u06A9\u06AF\u06BE\u06CC"
    r"\u200C\u064B-\u0652\u0670]+$"
)


def normalize_persian_characters(text: str) -> str:
    """Normalize Arabic character variants without changing word spelling."""
    value = unicodedata.normalize("NFC", str(text))
    return value.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "هٔ")


def strip_diacritics(text: str) -> str:
    """Remove Arabic short-vowel marks and tatweel for dictionary lookup."""
    return DIACRITICS_RE.sub("", normalize_persian_characters(text))


def normalize_lookup_key(text: str) -> str:
    """Build a stable lookup key for a Persian word."""
    value = strip_diacritics(text).replace("\u200c", "")
    return re.sub(r"\s+", " ", value).strip()


PERSIAN_DIGIT_TRANSLATION = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
LEADING_DIACRITICS = "ًٌٍَُِّْٰ\u0640"

_ONES_ERAAB = (
    "", "یِک", "دو", "سِه", "چَهار", "پَنج", "شِش", "هَفت", "هَشت", "نُه",
)
_TEENS_ERAAB = (
    "دَه", "یازدَه", "دَوازدَه", "سیزدَه", "چَهارده", "پانزدَه",
    "شانزدَه", "هِفدَه", "هِجدَه", "نوزدَه",
)
_TENS_ERAAB = (
    "", "", "بیست", "سی", "چِهِل", "پَنجاه", "شَصت", "هَفتاد", "هَشتاد", "نَوَد",
)
_HUNDREDS_ERAAB = (
    "", "صَد", "دِویست", "سیصَد", "چَهارصَد", "پانصَد",
    "شِشصَد", "هَفتصَد", "هَشتصَد", "نُهصَد",
)
_SCALES_ERAAB = ("", "هِزار", "میلیون", "میلیارد", "تریلیون")


def strip_leading_diacritics(text: str) -> str:
    """Remove stray diacritics that appear at the start of a token."""
    return text.lstrip(LEADING_DIACRITICS)


def normalize_digits(text: str) -> str:
    """Convert Persian and Arabic-Indic digits to ASCII digits."""
    return text.translate(PERSIAN_DIGIT_TRANSLATION)


def valid_word(word: str) -> bool:
    """Return whether a token contains at least one Persian letter and only Persian characters."""
    if not isinstance(word, str) or not word:
        return False
    if not PERSIAN_WORD_RE.fullmatch(word):
        return False
    # Reject tokens that consist solely of diacritics or ZWNJ characters.
    return bool(strip_diacritics(word).replace("\u200c", ""))


def _three_digits_to_eraab(number: int) -> str:
    """Convert an integer between 0 and 999 into diacritized Persian words."""
    parts: list[str] = []
    hundreds, remainder = divmod(number, 100)
    if hundreds:
        parts.append(_HUNDREDS_ERAAB[hundreds])
    if 10 <= remainder < 20:
        parts.append(_TEENS_ERAAB[remainder - 10])
    else:
        tens, ones = divmod(remainder, 10)
        if tens:
            parts.append(_TENS_ERAAB[tens])
        if ones:
            parts.append(_ONES_ERAAB[ones])
    return " و ".join(parts)


def _int_to_persian_eraab(number: int) -> str:
    """Convert a non-negative integer into diacritized Persian words."""
    if number == 0:
        return "صِفر"

    groups: list[str] = []
    scale_index = 0
    remaining = number

    while remaining > 0 and scale_index < len(_SCALES_ERAAB):
        remaining, chunk = divmod(remaining, 1000)
        if chunk:
            scale = _SCALES_ERAAB[scale_index]
            if scale_index == 1 and chunk == 1:
                groups.append(scale)
            else:
                chunk_text = _three_digits_to_eraab(chunk)
                groups.append(f"{chunk_text} {scale}".strip())
        scale_index += 1

    if remaining > 0:
        # Fall back to digit-by-digit reading for numbers larger than trillions.
        return " ".join(_ONES_ERAAB[int(d)] if d != "0" else "صِفر" for d in str(number))

    return " و ".join(reversed(groups))


def number_to_persian_eraab(token: str) -> str | None:
    """Convert numeric and percentage tokens into diacritized Persian for TTS."""
    raw = normalize_digits(token.strip())
    if not raw:
        return None

    has_percent = raw.endswith(("%", "٪"))
    if has_percent:
        raw = raw[:-1]

    if not raw:
        return None

    # Treat commas as thousands separators when formatted in standard 3-digit groups.
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw):
        raw = raw.replace(",", "")

    if re.fullmatch(r"\d+", raw):
        spoken = _int_to_persian_eraab(int(raw))
    elif re.fullmatch(r"\d+[.,]\d+", raw):
        int_part, frac_part = re.split(r"[.,]", raw, maxsplit=1)
        int_spoken = _int_to_persian_eraab(int(int_part))
        leading_zeros = len(frac_part) - len(frac_part.lstrip("0"))
        frac_parts = ["صِفر"] * leading_zeros
        stripped_frac = frac_part.lstrip("0")
        if stripped_frac:
            frac_parts.append(_int_to_persian_eraab(int(stripped_frac)))
        elif not frac_parts:
            frac_parts.append("صِفر")
        spoken = f"{int_spoken} مُمَیِّزِ {' '.join(frac_parts)}"
    else:
        return None

    return f"{spoken} دَرصَد" if has_percent else spoken


class Database:
    """Read pronunciations from a compatible SQLite dictionary database.

    The expected table is ``dictionary`` and the expected row layout is the
    original project layout: id, word, eraab, pos, ipa, meaning.
    """

    def __init__(self, db_file: str | Path | None = None):
        self.path = Path(db_file).expanduser() if db_file else None
        self.conn: sqlite3.Connection | None = None
        self.cursor: sqlite3.Cursor | None = None
        self.available = False
        self.error: str | None = None

        if self.path is None or not self.path.is_file():
            return

        try:
            self.conn = sqlite3.connect(str(self.path))
            self.cursor = self.conn.cursor()
            self.cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='dictionary'"
            )
            self.available = self.cursor.fetchone() is not None
            if not self.available:
                self.error = "The database does not contain a 'dictionary' table."
        except sqlite3.Error as exc:
            self.error = str(exc)
            self.close()

    def lookup_word(self, word: str) -> list[tuple[Any, ...]]:
        """Return all dictionary rows matching a word exactly."""
        if not self.available or self.cursor is None:
            return []
        try:
            self.cursor.execute(
                "SELECT * FROM dictionary WHERE word = ?",
                (word,),
            )
            return list(self.cursor.fetchall())
        except sqlite3.Error as exc:
            self.error = str(exc)
            return []

    def close(self) -> None:
        """Close the SQLite connection if it is open."""
        if self.conn is not None:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass
        self.conn = None
        self.cursor = None
        self.available = False

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self):
        self.close()

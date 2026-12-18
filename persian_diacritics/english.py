"""English-to-Persian diacritized transliteration for TTS preprocessing."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from .utils import strip_leading_diacritics


LOGGER = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"

ENGLISH_WORD_RE = re.compile(r"[A-Za-z]+(?:[’'\-][A-Za-z]+)*")
CAMEL_CASE_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+")
VOWELS = frozenset("aeiouy")
DIACRITICS = frozenset("ًٌٍَُِّْٰ")
ZWNJ = "\u200c"

# English letter pronunciations in diacritized Persian for acronyms.
LETTER_NAMES_FA: dict[str, str] = {
    "a": "اِی",
    "b": "بی",
    "c": "سی",
    "d": "دی",
    "e": "ای",
    "f": "اِف",
    "g": "جی",
    "h": "اِیچ",
    "i": "آی",
    "j": "جِی",
    "k": "کِی",
    "l": "اِل",
    "m": "اِم",
    "n": "اِن",
    "o": "اُ",
    "p": "پی",
    "q": "کیو",
    "r": "آر",
    "s": "اِس",
    "t": "تی",
    "u": "یو",
    "v": "وی",
    "w": "دَبِلیو",
    "x": "ایکس",
    "y": "وای",
    "z": "زِد",
}

# Acronyms that should always be spelled letter-by-letter regardless of letter case.
KNOWN_ACRONYMS: frozenset[str] = frozenset({
    "ai", "api", "cdn", "cms", "cpu", "crm", "css", "cta", "dns", "erp",
    "faq", "ftp", "gpu", "hdd", "html", "http", "https", "ip", "isp",
    "jpg", "json", "lsi", "mp3", "mp4", "pdf", "php", "png", "rgb",
    "roi", "sdk", "sms", "sql", "ssd", "ssh", "ssl", "svg", "tts",
    "ui", "url", "usb", "ux", "vpn", "www", "xml",
})

# Built-in overrides for brands, irregular tech terms, and high-frequency words.
BUILTIN_ENGLISH_LEXICON: dict[str, str] = {
    "ahrefs": "اِی اِچ رِفس",
    "alt": "آلت",
    "chatgpt": "چَت جی پی تی",
    "ios": "آی اُ اِس",
    "keyword": "کیورد",
    "keywords": "کیوردز",
    "macos": "مَک اُ اِس",
    "openai": "اُپِن اِی آی",
    "pdf": "پی دی اِف",
    "wordpress": "وردپِرِس",
}

_ARPABET_CONSONANTS: dict[str, str] = {
    "B": "ب",
    "CH": "چ",
    "D": "د",
    "DH": "د",
    "F": "ف",
    "G": "گ",
    "HH": "ه",
    "JH": "ج",
    "K": "ک",
    "L": "ل",
    "M": "م",
    "N": "ن",
    "NG": "نگ",
    "P": "پ",
    "R": "ر",
    "S": "س",
    "SH": "ش",
    "T": "ت",
    "TH": "ت",
    "V": "و",
    "W": "و",
    "Y": "ی",
    "Z": "ز",
    "ZH": "ژ",
}

_ARPABET_VOWELS: frozenset[str] = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
})

_NON_CLUSTER_DIGRAPHS: frozenset[str] = frozenset({
    "ch", "sh", "ph", "th", "wh", "kn", "wr", "ps", "qu", "gh", "rh",
})


class EnglishTransliterator:
    """Convert English words to diacritized Persian for TTS pronunciation.

    Resolution order:
    1. Custom JSON lexicon and built-in brand/tech lexicon
    2. Known or detected acronyms (spelled letter-by-letter)
    3. Optional CMUdict (``pronouncing``) or ``g2p_en`` ARPAbet conversion
    4. Hyphenated / CamelCase subword splitting
    5. Zero-dependency rule-based English-to-Persian G2P fallback
    """

    def __init__(
        self,
        lexicon_path: str | Path | None = None,
        use_g2p: bool = True,
        acronym_separator: str = " ",
    ):
        self.acronym_separator = acronym_separator
        self.lexicon: dict[str, str] = dict(BUILTIN_ENGLISH_LEXICON)
        self.lexicon_path = Path(lexicon_path) if lexicon_path else DATA_DIR / "english_lexicon.json"
        if lexicon_path is not None and not self.lexicon_path.is_file():
            raise FileNotFoundError(f"English lexicon file not found: {self.lexicon_path}")
        if self.lexicon_path.is_file():
            self.load_lexicon(self.lexicon_path)

        self._pronouncing = None
        self._g2p = None
        if use_g2p:
            self._init_optional_g2p()

    def _init_optional_g2p(self) -> None:
        """Load optional offline English G2P backends when installed."""
        try:
            import pronouncing  # type: ignore
            self._pronouncing = pronouncing
        except Exception:
            self._pronouncing = None

        try:
            from g2p_en import G2p  # type: ignore
            self._g2p = G2p()
        except Exception:
            self._g2p = None

    def load_lexicon(self, path: str | Path) -> dict[str, str]:
        """Load custom English-to-Persian pronunciations from a JSON file.

        Supported JSON shapes:
        - Object mapping: ``{"Google": "گوگِل", "Hi": "های"}``
        - Array of records: ``[{"word": "Google", "pronunciation": "گوگِل"}]``
        """
        source = Path(path)
        raw_content = source.read_text(encoding="utf-8-sig").strip()
        if not raw_content:
            LOGGER.info("English lexicon file is empty; using built-in lexicon only: %s", source)
            return self.lexicon

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in English lexicon file '{source}': {exc}") from exc

        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(key, str) and isinstance(value, str) and value.strip():
                    self.lexicon[key.strip().lower()] = value.strip()
        elif isinstance(payload, list):
            for entry in payload:
                if not isinstance(entry, dict):
                    continue
                raw_word = entry.get("word") or entry.get("en") or entry.get("text")
                pron = (
                    entry.get("pronunciation")
                    or entry.get("eraab")
                    or entry.get("fa")
                    or entry.get("transliteration")
                )
                if isinstance(raw_word, str) and isinstance(pron, str) and pron.strip():
                    self.lexicon[raw_word.strip().lower()] = pron.strip()
        else:
            raise ValueError("English lexicon JSON must contain a list or object.")

        return self.lexicon

    def transliterate_text(self, text: str) -> tuple[str, list[tuple[int, int]]]:
        """Replace English tokens with diacritized Persian and return their character spans."""
        if not text:
            return text, []

        output_parts: list[str] = []
        spans: list[tuple[int, int]] = []
        last_end = 0
        current_len = 0

        for match in ENGLISH_WORD_RE.finditer(text):
            prefix = text[last_end:match.start()]
            if prefix:
                output_parts.append(prefix)
                current_len += len(prefix)

            transliterated = self.transliterate_word(match.group(0))
            span_start = current_len
            output_parts.append(transliterated)
            current_len += len(transliterated)
            spans.append((span_start, current_len))
            last_end = match.end()

        if last_end == 0:
            return text, []

        tail = text[last_end:]
        if tail:
            output_parts.append(tail)

        return "".join(output_parts), spans

    def transliterate_word(self, word: str) -> str:
        """Transliterate a single English token into diacritized Persian."""
        cleaned = word.strip()
        if not cleaned:
            return word

        lower = cleaned.lower().replace("’", "'")

        # 1. Exact custom or built-in lexicon match.
        if lower in self.lexicon:
            return self.lexicon[lower]

        # 2. Known acronyms (case-insensitive) or ALL-CAPS short acronyms.
        if lower in KNOWN_ACRONYMS:
            return self._spell_acronym(lower)

        # 3. Hyphenated words (e.g., e-commerce, Eco-Mode).
        if "-" in cleaned:
            parts = [self.transliterate_word(part) for part in cleaned.split("-") if part]
            return " ".join(parts)

        # 4. ALL-CAPS heuristic acronym detection (e.g., LSI, IBM, API).
        if self._looks_like_acronym(cleaned):
            return self._spell_acronym(lower)

        # 5. Optional CMUdict / g2p_en ARPAbet lookup.
        arpabet = self._lookup_arpabet(lower)
        if arpabet:
            return self._arpabet_to_persian(arpabet, source_word=lower)

        # 6. CamelCase splitting (e.g., WordPress, JavaScript) when full word is unknown.
        camel_parts = CAMEL_CASE_RE.findall(cleaned)
        if len(camel_parts) > 1 and "".join(camel_parts) == cleaned:
            return " ".join(self.transliterate_word(part) for part in camel_parts)

        # 7. Zero-dependency rule-based fallback.
        return self._rule_based_transliterate(lower)

    def _spell_acronym(self, letters: str) -> str:
        """Spell an acronym letter-by-letter in diacritized Persian."""
        spelled = [LETTER_NAMES_FA[ch] for ch in letters.lower() if ch in LETTER_NAMES_FA]
        return self.acronym_separator.join(spelled) if spelled else letters

    def _looks_like_acronym(self, word: str) -> bool:
        """Detect short all-uppercase tokens that should be spelled letter-by-letter."""
        if not word.isalpha() or not word.isupper():
            return False
        if not (2 <= len(word) <= 5):
            return False

        lower = word.lower()
        # No vowels almost always indicates an acronym (e.g., PDF, SQL, PHP, RGB).
        if not any(ch in VOWELS for ch in lower):
            return True

        # If CMUdict recognizes the word as a normal lowercase word, do not spell it out.
        if self._pronouncing is not None:
            try:
                if self._pronouncing.phones_for_word(lower):
                    return False
            except Exception:
                pass

        return len(word) <= 4

    def _lookup_arpabet(self, word: str) -> list[str] | None:
        """Look up ARPAbet phonemes using optional local G2P backends."""
        if self._pronouncing is not None:
            try:
                phones_list = self._pronouncing.phones_for_word(word)
                if phones_list:
                    return phones_list[0].split()
            except Exception:
                pass

        if self._g2p is not None:
            try:
                phones = [p for p in self._g2p(word) if p.strip() and p[0].isalpha()]
                if phones:
                    return phones
            except Exception:
                pass

        return None

    def _arpabet_to_persian(self, phonemes: list[str], source_word: str = "") -> str:
        """Convert an ARPAbet phoneme sequence to natural diacritized Persian."""
        out: list[str] = []
        total = len(phonemes)
        ends_with_al = source_word.endswith("al")

        for idx, raw_phone in enumerate(phonemes):
            base = raw_phone.rstrip("012")
            stress = raw_phone[len(base):]
            is_first = idx == 0
            is_last = idx == total - 1
            next_base = phonemes[idx + 1].rstrip("012") if idx + 1 < total else ""

            if base in _ARPABET_CONSONANTS:
                # Handle English initial consonant clusters (e.g., 'start' -> 'اِستارت', 'plan' -> 'پِلَن').
                if is_first and next_base in _ARPABET_CONSONANTS:
                    if base == "S":
                        out.append("اِس")
                        continue
                    out.append(_ARPABET_CONSONANTS[base] + "ِ")
                    continue

                # Handle medial S + C + R clusters (e.g., 'script' -> 'اِسکِریپت').
                if idx == 1 and phonemes[0].rstrip("012") == "S" and next_base in _ARPABET_CONSONANTS:
                    out.append(_ARPABET_CONSONANTS[base] + "ِ")
                    continue

                out.append(_ARPABET_CONSONANTS[base])
                continue

            # Map ARPAbet vowels based on word position and Persian loanword conventions.
            piece = self._map_arpabet_vowel(
                base=base,
                stress=stress,
                is_first=is_first,
                is_last=is_last,
                next_base=next_base,
                is_final_al=(ends_with_al and idx == total - 2 and next_base == "L"),
            )
            self._append_piece(out, piece)

        return self._cleanup_persian("".join(out))

    @staticmethod
    def _map_arpabet_vowel(
        base: str,
        stress: str,
        is_first: bool,
        is_last: bool,
        next_base: str,
        is_final_al: bool,
    ) -> str:
        if base == "AA":
            return "آ" if is_first else "ا"
        if base == "AE":
            if is_first:
                return "اَ"
            return "ِه" if is_last else "َ"
        if base == "AH":
            if is_final_al:
                return "ا"
            if is_first:
                return "اَ" if stress == "0" else "آ"
            if is_last:
                return "ا"
            return "ِ" if stress == "0" else "ا"
        if base == "AO":
            if next_base == "R":
                return "او" if is_first else "و"
            return "آ" if is_first else "ا"
        if base == "AW":
            return "آو" if is_first else "او"
        if base == "AY":
            return "آی" if is_first else "ای"
        if base == "EH":
            if is_first:
                return "اِ"
            return "ِه" if is_last else "ِ"
        if base == "ER":
            return "اِر" if is_first else "ِر"
        if base == "EY":
            return "اِی" if is_first else "ِی"
        if base in {"IH", "IY"}:
            return "ای" if is_first else "ی"
        if base == "OW":
            if is_first:
                return "او" if is_last else "اُ"
            return "و"
        if base == "OY":
            return "اُی" if is_first else "ُی"
        if base in {"UH", "UW"}:
            return "او" if is_first else "و"
        return ""

    def _rule_based_transliterate(self, word: str) -> str:
        """Fallback orthographic English-to-Persian transliterator with no external dependencies."""
        w = word.replace("'", "")
        if not w:
            return word

        out: list[str] = []
        i = 0
        n = len(w)

        while i < n:
            rest = w[i:]

            # 1. Word-final productive suffixes.
            if rest == "tional":
                self._append_piece(out, "شِنال")
                break
            if rest == "sional":
                self._append_piece(out, "ژِنال")
                break
            if rest == "tion":
                self._append_piece(out, "شِن")
                break
            if rest == "sion":
                prev_is_vowel = i > 0 and w[i - 1] in VOWELS
                self._append_piece(out, "ژِن" if prev_is_vowel else "شِن")
                break
            if rest in {"cious", "tious"}:
                self._append_piece(out, "شِس")
                break
            if rest == "ture" and i > 0:
                self._append_piece(out, "چِر")
                break
            if rest == "able" and i > 1:
                self._append_piece(out, "ِیبِل")
                break
            if rest == "ible" and i > 1:
                self._append_piece(out, "یبِل")
                break
            if rest == "ment" and i > 1:
                self._append_piece(out, "مِنت")
                break
            if rest == "ing" and i > 1:
                self._append_piece(out, "ینگ")
                break
            if rest == "ight":
                self._append_piece(out, "آیت" if i == 0 else "ایت")
                break
            if rest == "igh":
                self._append_piece(out, "آی" if i == 0 else "ای")
                break
            if rest == "er" and i > 1:
                self._append_piece(out, "ِر")
                break
            if rest == "or" and i > 1:
                self._append_piece(out, "ُر")
                break
            if rest == "al" and i > 2:
                self._append_piece(out, "ال")
                break
            if rest == "le" and i >= 2 and w[i - 1] not in VOWELS:
                self._append_piece(out, "ِل")
                break
            if rest == "ce" and i >= 2:
                self._append_piece(out, "س")
                break
            if rest == "ge" and i >= 2:
                self._append_piece(out, "ج")
                break
            if rest == "ify" and i > 1:
                self._append_piece(out, "یفای")
                break
            
            # 2. Initial consonant cluster epenthesis for Persian phonology.
            if i == 0 and n >= 3 and w[0] not in VOWELS and w[1] not in VOWELS:
                pair = w[:2]
                if pair[0] == "s" and pair not in {"sh", "sc"}:
                    out.append("اِس")
                    i += 1
                    continue
                if pair not in _NON_CLUSTER_DIGRAPHS and pair[0] != pair[1]:
                    mapped_first = self._map_single_consonant(w, 0)
                    out.append(mapped_first + "ِ")
                    i += 1
                    continue

            # 3. Trigraphs and digraphs.
            if rest.startswith("tch"):
                out.append("چ")
                i += 3
                continue
            if rest.startswith("dge"):
                out.append("ج")
                i += 3
                continue
            if rest.startswith("igh"):
                self._append_piece(out, "آی" if i == 0 else "ای")
                i += 3
                continue

            if i + 2 <= n:
                digraph = w[i:i + 2]
                if digraph == "ch":
                    out.append("چ")
                    i += 2
                    continue
                if digraph == "sh":
                    out.append("ش")
                    i += 2
                    continue
                if digraph == "ph":
                    out.append("ف")
                    i += 2
                    continue
                if digraph == "th":
                    out.append("ت")
                    i += 2
                    continue
                if digraph == "wh":
                    out.append("و")
                    i += 2
                    continue
                if digraph == "ck":
                    out.append("ک")
                    i += 2
                    continue
                if digraph == "ng":
                    out.append("نگ")
                    i += 2
                    continue
                if digraph == "qu":
                    out.append("کو")
                    i += 2
                    continue
                if i == 0 and digraph == "kn":
                    out.append("ن")
                    i += 2
                    continue
                if i == 0 and digraph == "wr":
                    out.append("ر")
                    i += 2
                    continue
                if i == 0 and digraph == "ps":
                    out.append("س")
                    i += 2
                    continue
                if digraph in {"ee", "ea", "ie"}:
                    self._append_piece(out, "ای" if i == 0 else "ی")
                    i += 2
                    continue
                if digraph in {"oo", "ue", "ui", "ew", "oa"}:
                    self._append_piece(out, "او" if i == 0 else "و")
                    i += 2
                    continue
                if digraph in {"ai", "ay", "ey", "ei"}:
                    self._append_piece(out, "اِی" if i == 0 else "ِی")
                    i += 2
                    continue
                if digraph in {"oi", "oy"}:
                    self._append_piece(out, "اُی" if i == 0 else "ُی")
                    i += 2
                    continue
                if digraph in {"au", "aw"}:
                    self._append_piece(out, "آ" if i == 0 else "ا")
                    i += 2
                    continue
                if digraph in {"ou", "ow"}:
                    if i == 0:
                        self._append_piece(out, "آو")
                    elif i + 2 == n:
                        self._append_piece(out, "و")
                    else:
                        self._append_piece(out, "او")
                    i += 2
                    continue
                if digraph == "ar":
                    self._append_piece(out, "آر" if i == 0 else "ار")
                    i += 2
                    continue
                if digraph == "or":
                    self._append_piece(out, "اُر" if i == 0 else "ور")
                    i += 2
                    continue
                if digraph in {"er", "ir", "ur"}:
                    self._append_piece(out, "اِر" if i == 0 else "ِر")
                    i += 2
                    continue
                # Collapse double consonants (e.g., 'nn' in 'planner', 'll' in 'hello').
                if digraph[0] == digraph[1] and digraph[0] not in VOWELS:
                    out.append(self._map_single_consonant(w, i))
                    i += 2
                    continue

            # 4. Single vowels and consonants.
            ch = w[i]
            if ch == "a":
                if self._has_magic_e(w, i) or self._before_ci_vowel(w, i):
                    self._append_piece(out, "اِی" if i == 0 else "ِی")
                elif i == 0:
                    # Words like 'alt', 'all', 'ask' take long 'آ'.
                    next_two = w[i + 1:i + 3]
                    self._append_piece(out, "آ" if next_two.startswith("l") and len(next_two) == 2 and next_two[1] not in VOWELS else "اَ")
                elif i == n - 1:
                    self._append_piece(out, "ا")
                else:
                    self._append_piece(out, "َ")
            elif ch == "e":
                if (
                    (i == n - 1 and i > 1 and any(c in VOWELS for c in w[:i]))
                    or (i == n - 2 and w.endswith("es") and i > 2 and w[i - 1] not in {"s", "x", "z", "c", "g", "h"})
                ):
                    pass  # Silent 'e' in final '-e' or '-es' (e.g., 'name', 'james', 'files').
                elif i == 0:
                    self._append_piece(out, "اِ")
                elif i == n - 1:
                    self._append_piece(out, "ی")
                else:
                    self._append_piece(out, "ِ")
            elif ch == "i":
                if (i == n - 1 and n <= 3) or self._has_magic_e(w, i):
                    self._append_piece(out, "آی" if i == 0 else "ای")
                elif i == 0:
                    self._append_piece(out, "ای")
                else:
                    self._append_piece(out, "ی")
            elif ch == "o":
                if i == 0:
                    self._append_piece(out, "اُ")
                elif i == n - 1 or self._has_magic_e(w, i):
                    self._append_piece(out, "و")
                else:
                    self._append_piece(out, "ُ")
            elif ch == "u":
                if i == 0:
                    self._append_piece(out, "یو" if (n >= 3 and w[1] not in VOWELS and w[2] in VOWELS) else "آ")
                elif self._has_magic_e(w, i):
                    self._append_piece(out, "و")
                else:
                    self._append_piece(out, "ا")
            elif ch == "y":
                if i == n - 1 and not any(c in "aeiou" for c in w[:i]):
                    self._append_piece(out, "ای")
                else:
                    out.append("ی")
            else:
                out.append(self._map_single_consonant(w, i))

            i += 1

        return self._cleanup_persian("".join(out))

    @staticmethod
    def _has_magic_e(word: str, index: int) -> bool:
        """Check whether a vowel is followed by a single consonant and final 'e' or 'es'."""
        if index + 2 == len(word) - 1 and word[-1] == "e" and word[index + 1] not in VOWELS:
            return True
        if index + 3 == len(word) - 1 and word.endswith("es") and word[index + 1] not in VOWELS:
            return True
        return False

    @staticmethod
    def _before_ci_vowel(word: str, index: int) -> bool:
        """Check for patterns like '-ation' where 'a' before C + 'i' + vowel is /eɪ/."""
        return (
            index + 3 < len(word)
            and word[index + 1] not in VOWELS
            and word[index + 2] == "i"
            and word[index + 3] in VOWELS
        )

    @staticmethod
    def _map_single_consonant(word: str, index: int) -> str:
        ch = word[index]
        next_ch = word[index + 1] if index + 1 < len(word) else ""

        if ch == "c":
            return "س" if next_ch in {"e", "i", "y"} else "ک"
        if ch == "g":
            return "ج" if next_ch in {"e", "i", "y"} else "گ"
        if ch == "x":
            return "ز" if index == 0 else "کس"

        mapping = {
            "b": "ب", "d": "د", "f": "ف", "h": "ه", "j": "ج",
            "k": "ک", "l": "ل", "m": "م", "n": "ن", "p": "پ",
            "q": "ک", "r": "ر", "s": "س", "t": "ت", "v": "و",
            "w": "و", "z": "ز",
        }
        return mapping.get(ch, ch)

    @staticmethod
    def _append_piece(out: list[str], piece: str) -> None:
        """Append a Persian phoneme chunk while avoiding stacked diacritics."""
        if not piece:
            return
        if out and out[-1] and out[-1][-1] in DIACRITICS and piece[0] in DIACRITICS:
            piece = piece[1:]
            if not piece:
                return
        out.append(piece)

    @staticmethod
    def _cleanup_persian(text: str) -> str:
        """Normalize final dangling short vowels, redundant damma on 'و', and stray diacritics."""
        cleaned = strip_leading_diacritics(text).replace("وُ", "و")
        if not cleaned:
            return cleaned
        if cleaned.endswith("َ"):
            cleaned = cleaned[:-1] + "ا"
        elif cleaned.endswith("ِ"):
            cleaned = cleaned + "ه"
        elif cleaned.endswith("ُ"):
            cleaned = cleaned[:-1] + "و"
        return cleaned
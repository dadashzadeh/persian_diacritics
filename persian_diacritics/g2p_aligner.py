"""Align Repr. 1 phoneme output from persian-g2p-0.6b back onto Persian text."""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Callable, Sequence

from .utils import normalize_lookup_key, strip_diacritics


# Allowed Repr. 1 phoneme chunks for each Persian character: (phoneme, cost).
_CHAR_TO_REPR1: dict[str, tuple[tuple[str, float], ...]] = {
    "آ": (("?A", 0.0), ("A", 0.2)),
    "ا": (("A", 0.0), ("?A", 0.05), ("?", 0.1), ("?a", 0.25), ("", 0.35)),
    "أ": (("?", 0.0), ("", 0.4)),
    "إ": (("?", 0.0), ("", 0.4)),
    "ؤ": (("?", 0.0), ("o", 0.25), ("", 0.4)),
    "ئ": (("?", 0.0), ("y", 0.1), ("i", 0.2), ("", 0.4)),
    "ء": (("?", 0.0), ("", 0.35)),
    "ب": (("b", 0.0),),
    "پ": (("p", 0.0),),
    "ت": (("t", 0.0),),
    "ث": (("s", 0.0),),
    "ج": (("j", 0.0),),
    "چ": (("C", 0.0),),
    "ح": (("h", 0.0),),
    "خ": (("x", 0.0),),
    "د": (("d", 0.0),),
    "ذ": (("z", 0.0),),
    "ر": (("r", 0.0),),
    "ز": (("z", 0.0),),
    "ژ": (("Z", 0.0), (";", 0.05), ("ʒ", 0.05), ("zh", 0.1), ("j", 0.15)),
    "س": (("s", 0.0),),
    "ش": (("S", 0.0),),
    "ص": (("s", 0.0),),
    "ض": (("z", 0.0),),
    "ط": (("t", 0.0),),
    "ظ": (("z", 0.0),),
    "ع": (("?", 0.0), ("", 0.4)),
    "غ": (("q", 0.0),),
    "ف": (("f", 0.0),),
    "ق": (("q", 0.0),),
    "ک": (("k", 0.0),),
    "گ": (("g", 0.0),),
    "ل": (("l", 0.0),),
    "م": (("m", 0.0),),
    "ن": (("n", 0.0), ("m", 0.2)),
    "و": (("v", 0.0), ("u", 0.0), ("ou", 0.05), ("o", 0.1), ("", 0.45)),
    "ه": (("h", 0.0), ("e", 0.05), ("", 0.4)),
    "ی": (("i", 0.0), ("y", 0.0), ("iyy", 0.05), ("iy", 0.1), ("yi", 0.2), ("A", 0.3)),
    "ً": (("an", 0.0), ("", 0.5)),
    "\u200c": (("", 0.0),),
}

_SHORT_VOWEL_DIACRITIC: dict[str, str] = {
    "a": "َ",
    "e": "ِ",
    "o": "ُ",
}

_CONSONANT_PHONEMES: frozenset[str] = frozenset("pbtdkgq?fvszSZ;ʒxhCjmnlry")
_GEMINABLE_PHONEMES: frozenset[str] = _CONSONANT_PHONEMES - {"?"}
_CLAUSE_SPLIT_RE = re.compile(r"([.,،؛:;!؟?()\[\]{}\n]+)")

_INTERNAL_MARKS_RE = re.compile(r"[ٌٍَُِّْٰ\u0640]")
_ARABIC_TRIGGER_MARKS_RE = re.compile(r"[ّْ\u0640]")

# Words where neural TTS genuinely needs light internal short vowels
# (homographs + tricky medial-ayn/consonant-cluster words like 'فرعی').
TTS_DISAMBIGUATE_WORDS: frozenset[str] = frozenset({
    # True Persian homographs
    "تست", "گل", "مرد", "ملک", "کرم", "دور", "شش", "بعد", "قدر",
    "شیر", "سیر", "مهر", "سحر", "خلق", "درهم", "عرض", "بر", "پر",
    "در", "سر", "کشت", "شکر", "سقط", "نرخ", "ورق", "جرم", "حرم",
    "عمل", "حمل", "قصر", "عصر", "کفر", "شعر", "نشر",
    # Medial-ayn / cluster words frequently misread by neural TTS when unmarked
    "فرعی", "فعلی", "قطعی", "شرعی", "وضعی", "جمعی", "سمعی",
    "نحوی", "سطحی", "لفظی", "معنی", "بعضی",
})


def _strip_internal_diacritics(word: str) -> str:
    """Remove short vowels, shadda, and sukun while preserving tanvin ('ً') and ZWNJ."""
    return _INTERNAL_MARKS_RE.sub("", word)


def _clean_tts_marks(word: str) -> str:
    """Remove diacritics that trigger Arabic prosody or unnatural stretching in neural TTS."""
    # Removing shadda from 'یَّ' without removing its fatha turns '/iyya/' into '/ya/' (e.g., 'نیَت').
    cleaned = re.sub(r"یّ[َُِ]?", "ی", word)
    cleaned = _ARABIC_TRIGGER_MARKS_RE.sub("", cleaned)
    # Remove redundant damma on 'و' (e.g., 'وُ' -> 'و') since TTS reads 'و' naturally.
    cleaned = cleaned.replace("وُ", "و")
    return cleaned


def _split_ezafe(repr1_word: str) -> tuple[str, str]:
    """Separate trailing -e / -ye ezafe markers from a Repr. 1 token."""
    token = repr1_word.strip()
    if token.endswith("-ye"):
        return token[:-3], "-ye"
    if token.endswith("-e"):
        return token[:-2], "-e"
    return token, ""


def _apply_ezafe_from_repr1(word: str, ezafe_tag: str) -> str:
    """Attach Persian ezafe orthography using the explicit -e / -ye signal."""
    if not ezafe_tag or not word:
        return word
    if word.endswith(("ِ", "‌ی", "یِ", "هٔ")):
        return word

    bare = strip_diacritics(word)
    if ezafe_tag == "-ye":
        if bare.endswith("ه"):
            return word + "‌ی"
        if bare.endswith(("ا", "و")):
            return word + "یِ"
        return word + "ِ"

    # Explicit '-e' handles both regular consonants and spoken final 'ه' (e.g., 'تَوَجُّهِ').
    return word + "ِ"


def _overlaps_spans(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any protected character span."""
    return any(span_start < end and start < span_end for span_start, span_end in spans)


def _format_for_diacritic_level(
    original_word: str,
    aligned_word: str,
    ezafe_tag: str,
    diacritic_level: str,
    tts_override: str | None = None,
    lexicon_override: str | None = None,
) -> str:
    """Adjust diacritic density while always honoring explicit overrides from data/."""
    # 1. Explicit runtime TTS overrides take highest priority.
    if tts_override is not None:
        return _apply_ezafe_from_repr1(tts_override, ezafe_tag) if ezafe_tag else tts_override

    # 2. Entries from data/eraab_lexicon.json are ALWAYS applied verbatim in every mode.
    if lexicon_override is not None:
        return _apply_ezafe_from_repr1(lexicon_override, ezafe_tag) if ezafe_tag else lexicon_override

    if diacritic_level == "full":
        return aligned_word

    key = normalize_lookup_key(original_word)

    # Never diacritize standalone 'و' in neural TTS modes.
    if key == "و":
        return "و"

    # Keep light internal vowels for homographs and tricky TTS words.
    if diacritic_level == "tts" and key in TTS_DISAMBIGUATE_WORDS:
        return _clean_tts_marks(aligned_word)

    # For all other words, keep only syntactic ezafe so neural TTS stays in Persian prosody.
    clean_base = _strip_internal_diacritics(original_word)
    if ezafe_tag:
        if diacritic_level == "tts" and clean_base.endswith("های"):
            return clean_base
        return _apply_ezafe_from_repr1(clean_base, ezafe_tag)
    return clean_base


def _align_core(persian_word: str, phonemes: str) -> tuple[float, str]:
    """Run DP alignment between a Persian word and a Repr. 1 phoneme sequence."""
    # Preserve tanvin ('ً') while stripping other input marks for clean alignment.
    chars = [ch for ch in persian_word if ch not in "ٌٍَُِّْٰ\u0640"]
    n_chars = len(chars)
    n_phones = len(phonemes)
    inf = float("inf")

    @lru_cache(maxsize=None)
    def solve(ci: int, pi: int) -> tuple[float, str]:
        if ci == n_chars and pi == n_phones:
            return 0.0, ""
        if ci == n_chars:
            return inf, ""

        ch = chars[ci]
        options = _CHAR_TO_REPR1.get(ch)
        if options is None:
            return inf, ""

        is_word_initial = ci == 0 or chars[ci - 1] == "\u200c"
        best_cost = inf
        best_text = ""

        for phone_chunk, base_cost in options:
            chunk_len = len(phone_chunk)
            if chunk_len and not phonemes.startswith(phone_chunk, pi):
                continue

            next_pi = pi + chunk_len
            emitted_char = "یّ" if (ch == "ی" and phone_chunk == "iyy") else ch

            if ch == "ا":
                # Only word-initial or post-ZWNJ alef may carry a short-vowel diacritic.
                can_take_vowel = is_word_initial and phone_chunk in {"", "?"}
            else:
                can_take_vowel = bool(phone_chunk) and phone_chunk[-1] in _CONSONANT_PHONEMES

            # 1. Plain match without following short vowel.
            sub_cost, sub_text = solve(ci + 1, next_pi)
            total = base_cost + sub_cost
            if total < best_cost:
                best_cost = total
                best_text = emitted_char + sub_text

            # 2. Match consonant + following short vowel (a/e/o -> َ/ِ/ُ).
            if can_take_vowel and next_pi < n_phones:
                next_ph = phonemes[next_pi]
                diacritic = _SHORT_VOWEL_DIACRITIC.get(next_ph)
                if diacritic is not None:
                    # Skip redundant damma on 'و' (e.g., 'وُ' -> 'و').
                    emitted_diacritic = "" if (ch == "و" and diacritic == "ُ") else diacritic
                    sub_cost, sub_text = solve(ci + 1, next_pi + 1)
                    total = base_cost + sub_cost
                    if total < best_cost:
                        best_cost = total
                        best_text = emitted_char + emitted_diacritic + sub_text

            # 3. Gemination / shadda (e.g., 'jj' in 'tavajjoh' -> 'جّ').
            if (
                chunk_len == 1
                and phone_chunk in _GEMINABLE_PHONEMES
                and phonemes.startswith(phone_chunk + phone_chunk, pi)
            ):
                gem_pi = pi + 2
                sub_cost, sub_text = solve(ci + 1, gem_pi)
                total = base_cost + 0.05 + sub_cost
                if total < best_cost:
                    best_cost = total
                    best_text = ch + "ّ" + sub_text

                if gem_pi < n_phones:
                    next_ph = phonemes[gem_pi]
                    diacritic = _SHORT_VOWEL_DIACRITIC.get(next_ph)
                    if diacritic is not None:
                        sub_cost, sub_text = solve(ci + 1, gem_pi + 1)
                        total = base_cost + 0.05 + sub_cost
                        if total < best_cost:
                            best_cost = total
                            best_text = ch + "ّ" + diacritic + sub_text

        return best_cost, best_text

    return solve(0, 0)


@lru_cache(maxsize=4096)
def _align_word_with_cost(persian_word: str, repr1_word: str) -> tuple[float, str | None]:
    """Align a single Persian word with a Repr. 1 token and return (cost, diacritized_word)."""
    if not persian_word or not repr1_word:
        return float("inf"), None

    phonemes, ezafe_tag = _split_ezafe(repr1_word)
    phonemes = phonemes.replace("-", "").replace("'", "?")

    bare_word = strip_diacritics(persian_word)
    cost, result = _align_core(persian_word, phonemes)

    # When '-ye' corresponds to a written final 'ی' (e.g., 'کلیدواژه‌های' vs 'kelidvAZehA-ye'),
    # keep 'y' in the stem alignment and apply '-e' as the trailing kasra.
    if (cost == float("inf") or cost > 1.5) and ezafe_tag == "-ye" and bare_word.endswith("ی"):
        retry_cost, retry_result = _align_core(persian_word, phonemes + "y")
        if retry_cost < cost:
            cost, result = retry_cost, retry_result
            ezafe_tag = "-e"

    # Handle hyphen-shifted '-ye' on silent-heh words (e.g., 'درباره' vs 'darbArey-e').
    if (
        (cost == float("inf") or cost > 1.5)
        and ezafe_tag == "-e"
        and bare_word.endswith("ه")
        and phonemes.endswith("ey")
    ):
        retry_cost, retry_result = _align_core(persian_word, phonemes[:-1])
        if retry_cost < cost:
            cost, result = retry_cost, retry_result
            ezafe_tag = "-ye"

    # Handle hyphenless '-ye' on silent-heh words (e.g., 'درباره' vs 'darbAreye').
    if (
        (cost == float("inf") or cost > 1.5)
        and not ezafe_tag
        and bare_word.endswith("ه")
        and phonemes.endswith("eye")
    ):
        retry_cost, retry_result = _align_core(persian_word, phonemes[:-2])
        if retry_cost < cost:
            cost, result = retry_cost, retry_result
            ezafe_tag = "-ye"

    if cost == float("inf") or cost > 1.5:
        return float("inf"), None

    return cost, _apply_ezafe_from_repr1(result, ezafe_tag)


def align_word_repr1_to_eraab(persian_word: str, repr1_word: str) -> str | None:
    """Project short vowels, shadda, and ezafe from a Repr. 1 token onto a Persian word."""
    _, aligned = _align_word_with_cost(persian_word, repr1_word)
    return aligned


def _merge_repr1_tokens(tokens: Sequence[str]) -> str:
    """Concatenate multiple Repr. 1 tokens while preserving any trailing ezafe tag."""
    if len(tokens) == 1:
        return tokens[0]
    last_stem, last_ezafe = _split_ezafe(tokens[-1])
    stem_parts = [tok.replace("-", "") for tok in tokens[:-1]]
    stem_parts.append(last_stem.replace("-", ""))
    return "".join(stem_parts) + last_ezafe

def align_clause_repr1_to_eraab(
    persian_clause: str,
    repr1_clause: str,
    clause_offset: int = 0,
    protected_spans: Sequence[tuple[int, int]] = (),
    lexicon_overrides: dict[str, str] | None = None,
    diacritic_level: str = "full",
    tts_overrides: dict[str, str] | None = None,
    db_lookup_fn: Callable[[str], str | None] | None = None,
) -> str:
    """Globally align a Persian clause with its Repr. 1 output using DP."""
    matches = list(re.finditer(r"\S+", persian_clause))
    ph_words = repr1_clause.strip().split()

    if not matches or not ph_words:
        return persian_clause

    words = [match.group(0) for match in matches]
    is_protected = [
        _overlaps_spans(clause_offset + m.start(), clause_offset + m.end(), protected_spans)
        for m in matches
    ]
    normalized_tts_overrides = (
        {normalize_lookup_key(k): v for k, v in tts_overrides.items()}
        if tts_overrides
        else {}
    )
    overrides = [
        None if (is_protected[i] or not lexicon_overrides)
        else lexicon_overrides.get(normalize_lookup_key(words[i]))
        for i in range(len(words))
    ]
    explicit_tts = [
        None if is_protected[i]
        else normalized_tts_overrides.get(normalize_lookup_key(words[i]))
        for i in range(len(words))
    ]

    def resolve_fallback_word(index: int) -> str:
        """Resolve a word when G2P skips it or runs out of phonemes."""
        if is_protected[index]:
            return words[index]
        if explicit_tts[index] is not None:
            return explicit_tts[index]  # type: ignore[return-value]
        if overrides[index] is not None:
            return overrides[index]  # type: ignore[return-value]
        if db_lookup_fn is not None and (
            diacritic_level == "full"
            or normalize_lookup_key(words[index]) in TTS_DISAMBIGUATE_WORDS
        ):
            db_pron = db_lookup_fn(words[index])
            if db_pron:
                return _clean_tts_marks(db_pron) if diacritic_level == "tts" else db_pron
        return (
            _strip_internal_diacritics(words[index])
            if diacritic_level in {"tts", "ezafe"}
            else words[index]
        )

    total_words = len(words)
    total_phones = len(ph_words)
    inf = float("inf")

    @lru_cache(maxsize=None)
    def dp(wi: int, pi: int) -> tuple[float, tuple[tuple[int, int, tuple[str, ...]], ...]]:
        if wi == total_words and pi == total_phones:
            return 0.0, ()
        if wi == total_words:
            return 1.8 * (total_phones - pi), ()
        if pi == total_phones:
            rest = tuple((i, i + 1, (resolve_fallback_word(i),)) for i in range(wi, total_words))
            return 2.0 * (total_words - wi), rest

        best_cost = inf
        best_ops: tuple[tuple[int, int, tuple[str, ...]], ...] = ()

        fa_word = words[wi]
        override = overrides[wi]
        tts_ovr = explicit_tts[wi]

        # 1. Protected token (transliterated English / data/english_lexicon.json / spoken number).
        if is_protected[wi]:
            zwnj_parts = len(fa_word.split("\u200c"))
            max_k = min(max(zwnj_parts + 1, 2), 6, total_phones - pi)
            for k in range(1, max_k + 1):
                _, ezafe_tag = _split_ezafe(ph_words[pi + k - 1])
                emitted = fa_word
                if ezafe_tag and wi + 1 < total_words and not is_protected[wi + 1]:
                    emitted = _apply_ezafe_from_repr1(fa_word, ezafe_tag)
                step_cost = 0.15 if k == 1 else (0.15 + 0.08 * (k - 1))
                sub_cost, sub_ops = dp(wi + 1, pi + k)
                total = step_cost + sub_cost
                if total < best_cost:
                    best_cost = total
                    best_ops = ((wi, wi + 1, (emitted,)),) + sub_ops
        else:
            # 2. Normal Persian word: try 1-to-1 and 1-to-k splits.
            max_k = min(3 if "\u200c" in fa_word else 2, total_phones - pi)
            for k in range(1, max_k + 1):
                merged_ph = _merge_repr1_tokens(ph_words[pi:pi + k])
                align_cost, aligned = _align_word_with_cost(fa_word, merged_ph)
                if aligned is not None:
                    _, ezafe_tag = _split_ezafe(merged_ph)
                    emitted = _format_for_diacritic_level(
                        fa_word,
                        aligned,
                        ezafe_tag,
                        diacritic_level,
                        tts_override=tts_ovr,
                        lexicon_override=override,
                    )
                    step_cost = align_cost + 0.2 * (k - 1)
                    sub_cost, sub_ops = dp(wi + 1, pi + k)
                    total = step_cost + sub_cost
                    if total < best_cost:
                        best_cost = total
                        best_ops = ((wi, wi + 1, (emitted,)),) + sub_ops
                elif k == 1 and (override is not None or tts_ovr is not None):
                    _, ezafe_tag = _split_ezafe(ph_words[pi])
                    emitted = _format_for_diacritic_level(
                        fa_word,
                        fa_word,
                        ezafe_tag,
                        diacritic_level,
                        tts_override=tts_ovr,
                        lexicon_override=override,
                    )
                    sub_cost, sub_ops = dp(wi + 1, pi + 1)
                    total = 0.8 + sub_cost
                    if total < best_cost:
                        best_cost = total
                        best_ops = ((wi, wi + 1, (emitted,)),) + sub_ops

            # 3. 2-to-1 Persian merge (e.g., 'می کنم' -> 'mikonam').
            if wi + 1 < total_words and not is_protected[wi + 1]:
                merged_fa = fa_word + "\u200c" + words[wi + 1]
                align_cost, merged_aligned = _align_word_with_cost(merged_fa, ph_words[pi])
                if merged_aligned is not None and "\u200c" in merged_aligned:
                    _, ezafe_tag = _split_ezafe(ph_words[pi])
                    left, right = merged_aligned.split("\u200c", 1)
                    left = _format_for_diacritic_level(
                        fa_word,
                        left,
                        "",
                        diacritic_level,
                        tts_override=tts_ovr,
                        lexicon_override=override,
                    )
                    right = _format_for_diacritic_level(
                        words[wi + 1],
                        right,
                        ezafe_tag,
                        diacritic_level,
                        tts_override=explicit_tts[wi + 1],
                        lexicon_override=overrides[wi + 1],
                    )
                    sub_cost, sub_ops = dp(wi + 2, pi + 1)
                    total = align_cost + 0.15 + sub_cost
                    if total < best_cost:
                        best_cost = total
                        best_ops = ((wi, wi + 2, (left, right)),) + sub_ops

        # 4. Skip one Persian word.
        sub_cost, sub_ops = dp(wi + 1, pi)
        total = 2.0 + sub_cost
        if total < best_cost:
            best_cost = total
            best_ops = ((wi, wi + 1, (resolve_fallback_word(wi),)),) + sub_ops

        # 5. Skip one phoneme token.
        sub_cost, sub_ops = dp(wi, pi + 1)
        total = 1.8 + sub_cost
        if total < best_cost:
            best_cost = total
            best_ops = sub_ops

        return best_cost, best_ops

    _, ops = dp(0, 0)
    replacements = list(words)
    for start_w, end_w, new_words in ops:
        replacements[start_w:end_w] = list(new_words)

    out_parts: list[str] = []
    cursor = 0
    for match, replacement in zip(matches, replacements):
        out_parts.append(persian_clause[cursor:match.start()])
        out_parts.append(replacement)
        cursor = match.end()
    out_parts.append(persian_clause[cursor:])
    return "".join(out_parts)


def diacritize_with_g2p(
    text: str,
    g2p_fn: Callable[[Sequence[str]], list[str]],
    protected_spans: Sequence[tuple[int, int]] = (),
    lexicon_overrides: dict[str, str] | None = None,
    diacritic_level: str = "full",
    tts_overrides: dict[str, str] | None = None,
    db_lookup_fn: Callable[[str], str | None] | None = None,
) -> str:
    """Diacritize text by splitting on punctuation, running G2P, and aligning back."""
    parts = _CLAUSE_SPLIT_RE.split(text)
    clauses_to_run: list[tuple[int, int, str]] = []

    offset = 0
    for idx, part in enumerate(parts):
        if part.strip() and not _CLAUSE_SPLIT_RE.fullmatch(part):
            clauses_to_run.append((idx, offset, part))
        offset += len(part)

    if not clauses_to_run:
        return text

    phoneme_outputs = g2p_fn([
        re.sub(r"[ّْٰ\u0640]", "", clause.strip())
        for _, _, clause in clauses_to_run
    ])
    for (part_idx, clause_offset, original_clause), repr1_clause in zip(clauses_to_run, phoneme_outputs):
        parts[part_idx] = align_clause_repr1_to_eraab(
            original_clause,
            repr1_clause,
            clause_offset=clause_offset,
            protected_spans=protected_spans,
            lexicon_overrides=lexicon_overrides,
            diacritic_level=diacritic_level,
            tts_overrides=tts_overrides,
            db_lookup_fn=db_lookup_fn,
        )

    return "".join(parts)
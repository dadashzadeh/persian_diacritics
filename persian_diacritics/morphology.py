"""Lightweight Persian morphology with optional Hazm lemmatization."""

from __future__ import annotations

from .dicts import ERAAB_VERB_STEMS


# Longest endings are checked first to avoid partial suffix matches.
FALLBACK_SUFFIXES = (
    "هایی", "های", "ها", "ترین", "تر",
    "ه‌ام", "ه‌ایم", "ه‌اید", "ه‌اند", "ه‌ای",
    "یم", "ید", "ند", "ام", "ات", "اش",
    "مان", "تان", "شان", "م", "ی",
)
FALLBACK_PREFIXES = ("نمی‌", "می‌", "نمی", "می")


class Morphology:
    """Split Persian tokens into a base form and attached affixes."""

    def __init__(self, lemmatizer=None):
        self.lemmatizer = lemmatizer

    def split(self, word: str) -> tuple[str, str, str]:
        """Return ``(root, prefix, suffix)`` for a token."""
        if self.lemmatizer is not None:
            try:
                lemma = self.lemmatizer.lemmatize(word)
                found = self._split_hazm_lemma(word, lemma)
                if found[0] != word:
                    return found
            except Exception:
                pass

        return self._split_fallback(word)

    @staticmethod
    def _split_hazm_lemma(word: str, lemma: str) -> tuple[str, str, str]:
        if not lemma or lemma == word:
            return word, "", ""

        candidates = [
            form for form in str(lemma).split("#")
            if form and form in word
        ]
        if not candidates:
            return word, "", ""

        root = max(candidates, key=len)
        prefix, separator, suffix = word.partition(root)
        if not separator:
            return word, "", ""
        return root, prefix, suffix

    @staticmethod
    def _split_fallback(word: str) -> tuple[str, str, str]:
        prefix = ""
        core = word
        for candidate in FALLBACK_PREFIXES:
            if core.startswith(candidate) and len(core) > len(candidate) + 1:
                prefix = candidate
                core = core[len(candidate):]
                break

        for suffix in FALLBACK_SUFFIXES:
            if core.endswith(suffix) and len(core) > len(suffix) + 1:
                root = core[:-len(suffix)]
                # Keep a ZWNJ that belongs to the suffix boundary with the suffix.
                if root.endswith("\u200c"):
                    root = root[:-1]
                    suffix = "\u200c" + suffix
                if root in ERAAB_VERB_STEMS or suffix.strip("\u200c") in {
                    "هایی", "های", "ها", "ترین", "تر", "یم", "ید", "ند", "م"
                }:
                    return root, prefix, suffix

        if prefix:
            return core, prefix, ""
        return word, "", ""

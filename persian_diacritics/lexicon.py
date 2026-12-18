"""Load and normalize custom Persian diacritization lexicons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .utils import normalize_lookup_key, DIACRITICS_RE


class EraabLexicon:
    """A lookup table mapping undiacritized keys to marked Persian forms."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self.entries: dict[str, str] = {}
        self.conflicts: list[tuple[str, str, str]] = []
        self.skipped_unmarked = 0
        self.loaded = False
        if self.path is not None and self.path.is_file():
            self.load(self.path)

    @staticmethod
    def _contains_diacritics(word: str) -> bool:
        return DIACRITICS_RE.search(word) is not None

    def _add_form(self, form: str, key_override: str | None = None, allow_unmarked: bool = False) -> None:
        value = form.strip()
        if not value:
            return
        if not allow_unmarked and not self._contains_diacritics(value):
            self.skipped_unmarked += 1
            return

        key = normalize_lookup_key(key_override if key_override is not None else value)
        if not key:
            return

        previous = self.entries.get(key)
        if previous is not None and previous != value:
            self.conflicts.append((key, previous, value))
        # Later entries in the user's JSON take precedence over earlier ones.
        self.entries[key] = value



    def _read_entry(self, entry: Any) -> None:
        if isinstance(entry, str):
            for form in entry.split("/"):
                self._add_form(form)
            return

        if isinstance(entry, dict):
            if entry.get("gelernt") is False:
                return
            raw_word = entry.get("word") or entry.get("form") or entry.get("text")
            explicit = (
                entry.get("eraab")
                or entry.get("pronunciation")
                or entry.get("diacritized")
            )
            if isinstance(explicit, str) and isinstance(raw_word, str):
                self._add_form(explicit)
            elif isinstance(raw_word, str):
                for form in raw_word.split("/"):
                    self._add_form(form)
            return

    def load(self, path: str | Path | None = None) -> dict[str, str]:
        """Load a JSON array or mapping and return the normalized entries."""
        source = Path(path) if path is not None else self.path
        if source is None:
            raise ValueError("A lexicon path is required.")
        if not source.is_file():
            raise FileNotFoundError("Lexicon file not found: {}".format(source))

        raw_content = source.read_text(encoding="utf-8-sig").strip()
        self.entries.clear()
        self.conflicts.clear()
        self.skipped_unmarked = 0

        if not raw_content:
            self.path = source
            self.loaded = True
            return self.entries

        payload = json.loads(raw_content)

        if isinstance(payload, list):
            for entry in payload:
                self._read_entry(entry)
        elif isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, str):
                    # Explicit key -> value mappings allow unmarked overrides (e.g., {"توجه": "توجه"}).
                    self._add_form(value, key_override=key, allow_unmarked=True)
                else:
                    self._read_entry(value)
        else:
            raise ValueError("The lexicon JSON must contain a list or object.")

        self.path = source
        self.loaded = True
        return self.entries

    def get(self, word: str, default: str | None = None) -> str | None:
        """Return a marked form for a word, if one is available."""
        return self.entries.get(normalize_lookup_key(word), default)

    def __len__(self) -> int:
        return len(self.entries)

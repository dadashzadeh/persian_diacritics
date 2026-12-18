"""Persian text diacritization and TTS preprocessing package."""

from __future__ import annotations

from .diacritizer import PersianDiacritizer
from .english import EnglishTransliterator
from .g2p_aligner import (
    align_clause_repr1_to_eraab,
    align_word_repr1_to_eraab,
    diacritize_with_g2p,
)
from .g2p_backend import DEFAULT_G2P_REPO, PersianG2PBackend
from .lexicon import EraabLexicon

__all__ = [
    "PersianDiacritizer",
    "EnglishTransliterator",
    "EraabLexicon",
    "PersianG2PBackend",
    "DEFAULT_G2P_REPO",
    "diacritize_with_g2p",
    "align_clause_repr1_to_eraab",
    "align_word_repr1_to_eraab",
    "__version__",
]

__version__ = "1.2.0"
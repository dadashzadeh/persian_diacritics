"""Persian text diacritizer focused on TTS-ready Persian orthography."""

from __future__ import annotations

import logging
import pickle
import re
import unicodedata
from pathlib import Path
from typing import Any

from .dicts import (
    COMMON_ADJECTIVES,
    CONJUNCTIONS,
    CONTEXT_PRONUNCIATION_OVERRIDES,
    ERAAB_ADDITIVES,
    ERAAB_VERB_STEMS,
    POS_PREFIXES,
    PREPOSITIONS,
    SPOKEN_HEH_SUFFIXES,
    SPOKEN_HEH_WORDS,
    TTS_SYMBOL_MAP,
)
from .english import ENGLISH_WORD_RE, EnglishTransliterator
from .g2p_aligner import (
    TTS_DISAMBIGUATE_WORDS,
    _clean_tts_marks,
    _strip_internal_diacritics,
    diacritize_with_g2p,
)
from .g2p_backend import DEFAULT_G2P_REPO, PersianG2PBackend
from .lexicon import EraabLexicon
from .morphology import Morphology
from .utils import (
    Database,
    normalize_lookup_key,
    normalize_persian_characters,
    number_to_persian_eraab,
    strip_leading_diacritics,
    valid_word,
)


LOGGER = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"

TOKEN_PATTERN = re.compile(
    r"\s+|"
    r"[A-Za-z]+(?:[’'\-][A-Za-z]+)*|"
    r"\d+(?:[.,]\d+)*[%٪]?|"
    r"[\u0621-\u063A\u0641-\u064A\u066E-\u06D3\u06FA-\u06FC"
    r"\u067E\u0686\u0698\u06A9\u06AF\u06BE\u06CC"
    r"\u200C\u064B-\u0652\u0670]+|"
    r".",
    re.UNICODE | re.DOTALL,
)

class _TextNormalizer:
    """Normalize Persian character variants while preserving whitespace."""

    def normalize(self, text: str) -> str:
        return normalize_persian_characters(text)


class _SimpleToken:
    """Small token representation used when no spaCy model is available."""

    def __init__(self, text: str, index: int, char_offset: int = 0):
        self.text = text
        self.i = index
        self.idx = char_offset
        self.whitespace_ = ""
        self.is_space = text.isspace()
        self.is_punct = bool(text) and not self.is_space and not valid_word(text) and not text.isalnum()
        self.tag_ = ""
        self.pos_ = ""
        self.dep_ = ""
        self.head = self
        self.children: list[_SimpleToken] = []


class _FallbackPipeline:
    """Tokenize text without requiring spaCy or a trained parser model."""

    def __call__(self, text: str) -> list[_SimpleToken]:
        tokens = [
            _SimpleToken(match.group(0), i, match.start())
            for i, match in enumerate(TOKEN_PATTERN.finditer(text))
        ]
        for token in tokens:
            if token.is_space or token.is_punct or not valid_word(token.text):
                continue
            key = normalize_lookup_key(token.text)
            if key in PREPOSITIONS:
                token.tag_ = "PREP"
                token.pos_ = "ADP"
            elif key in CONJUNCTIONS:
                token.tag_ = "CONJ"
                token.pos_ = "CCONJ"
            elif key in COMMON_ADJECTIVES:
                token.tag_ = "ADJ_AJP"
                token.pos_ = "ADJ"
            elif key in ERAAB_VERB_STEMS or key.endswith(("یم", "ید", "ند")):
                token.tag_ = "V_ACT"
                token.pos_ = "VERB"
            else:
                token.tag_ = "N_IANM"
                token.pos_ = "NOUN"
        return tokens


class PersianDiacritizer:
    """Add Persian diacritics using a custom lexicon and optional dictionaries.

    This implementation intentionally supports only ``eraab`` output. It does
    not generate IPA. Hazm and a trained spaCy parser are optional enhancements;
    the package remains usable without either dependency.
    """

    ZWNJ = "\u200c"

    _SUPPORTED_BACKENDS = frozenset({"lexicon", "g2p"})
    _SUPPORTED_ENGLISH_MODES = frozenset({"keep", "transliterate"})
    _SUPPORTED_DIACRITIC_LEVELS = frozenset({"full", "tts", "ezafe"})
    _EZAFE_BLOCKING_PUNCT = frozenset({
        "(", ")", "[", "]", "{", "}",
        "،", ",", ".", ":", ";", "؛",
        "!", "?", "؟", "…", "—", "–", "/", "\\",
    })
    
    def __init__(
        self,
        output_format: str = "eraab",
        backend: str = "lexicon",
        diacritic_level: str = "tts",
        tts_overrides: dict[str, str] | None = None,
        lexicon_path: str | Path | None = None,
        database_path: str | Path | None = None,
        nlp=None,
        lemmatizer=None,
        use_hazm: bool = True,
        use_spacy_model: bool = True,
        convert_numbers: bool = True,
        english_mode: str = "keep",
        english_lexicon_path: str | Path | None = None,
        english_transliterator: EnglishTransliterator | None = None,
        g2p_model: str | Path = DEFAULT_G2P_REPO,
        g2p_gguf_file: str | None = None,
        g2p_device: str | None = "auto",
        g2p_backend: PersianG2PBackend | None = None,
        g2p_n_threads: int | None = None,
    ):
        """Initialize the Persian diacritizer and TTS text preprocessor.

        Parameters
        ----------
        output_format : str, default="eraab"
            Output representation format. Only ``"eraab"`` (Persian orthography
            with diacritics) is supported.
        backend : {"lexicon", "g2p"}, default="lexicon"
            Diacritization engine to use:
            - ``"lexicon"``: Fast, rule- and dictionary-based pipeline using the
              custom JSON lexicon, SQLite dictionary, and optional Hazm/spaCy NLP.
            - ``"g2p"``: Neural G2P pipeline powered by ``PersianG2PBackend``
              (GGUF via ``llama-cpp-python`` or HuggingFace ``transformers``)
              aligned back onto the original Persian text.
            Automatically forced to ``"g2p"`` when ``g2p_backend`` is provided.
        diacritic_level : {"tts", "ezafe", "full"}, default="tts"
            Controls diacritic density produced by the ``"g2p"`` backend:
            - ``"tts"``: Selective diacritization optimized for neural TTS
              (syntactic ezafe, homographs, tricky clusters, and explicit
              overrides without heavy Arabic-style marks).
            - ``"ezafe"``: Keeps only syntactic ezafe markers and explicit
              lexicon/TTS overrides.
            - ``"full"``: Retains all aligned short vowels, shadda, and ezafe.
        tts_overrides : dict[str, str] | None, default=None
            Runtime word-to-pronunciation overrides (e.g., ``{"فرعی": "فَرعی"}``)
            applied with highest priority in the ``"g2p"`` backend.
        lexicon_path : str | Path | None, default=None
            Path to a custom Persian diacritization JSON lexicon. Defaults to
            ``data/eraab_lexicon.json`` when present. Entries in this file are
            applied verbatim across all backends and diacritic levels.
        database_path : str | Path | None, default=None
            Path to a compatible SQLite dictionary database (e.g.,
            ``moen_parsed.db`` or ``dehkhoda.db``). When ``None``, the package
            auto-discovers a database inside ``data/``. Used as the primary
            dictionary in ``"lexicon"`` mode and as a fallback in ``"g2p"`` mode.
        nlp : Any, default=None
            Optional pre-loaded spaCy pipeline (or compatible callable) used
            for tokenization, POS tagging, and dependency parsing in the
            ``"lexicon"`` backend.
        lemmatizer : Any, default=None
            Optional pre-loaded lemmatizer (e.g., ``hazm.Lemmatizer``) used for
            morphological splitting in the ``"lexicon"`` backend.
        use_hazm : bool, default=True
            If ``True`` and ``lemmatizer`` is ``None``, attempt to initialize
            ``hazm.Lemmatizer`` automatically for the ``"lexicon"`` backend.
            Falls back to built-in affix rules if Hazm is unavailable.
        use_spacy_model : bool, default=True
            If ``True`` and ``nlp`` is ``None``, attempt to load the bundled
            local spaCy model from ``data/cfg`` and ``data/nlp_data`` for the
            ``"lexicon"`` backend. Falls back to ``_FallbackPipeline`` if
            unavailable.
        convert_numbers : bool, default=True
            If ``True``, expand numeric, decimal, and percentage tokens (ASCII,
            Persian, and Arabic-Indic digits) into diacritized Persian words.
        english_mode : {"keep", "transliterate"}, default="keep"
            Strategy for handling English tokens embedded in Persian text:
            - ``"keep"``: Leave English tokens unchanged.
            - ``"transliterate"``: Convert English words and acronyms into
              diacritized Persian pronunciation before syntactic processing.
        english_lexicon_path : str | Path | None, default=None
            Path to a custom English-to-Persian JSON lexicon used when
            ``english_mode="transliterate"``. Defaults to
            ``data/english_lexicon.json`` when present.
        english_transliterator : EnglishTransliterator | None, default=None
            Optional pre-configured ``EnglishTransliterator`` instance to reuse
            instead of creating a new one.
        g2p_model : str | Path, default=DEFAULT_G2P_REPO
            HuggingFace repository ID, local Transformers model directory, or
            local ``.gguf`` file path used when ``backend="g2p"``.
        g2p_gguf_file : str | None, default=None
            Optional GGUF filename inside ``g2p_model`` on HuggingFace Hub
            (e.g., ``"persian-g2p-0.6b.Q6_K.gguf"``). When set, the file is
            downloaded via ``huggingface_hub`` and run with ``llama-cpp-python``.
        g2p_device : str | None, default="auto"
            Target execution device for ``backend="g2p"``: ``"auto"`` (or
            ``None``), ``"cpu"``, ``"gpu"``, ``"cuda"``, ``"cuda:<idx>"``, or
            ``"mps"``. Falls back to ``"cpu"`` if no compatible GPU is available.
        g2p_backend : PersianG2PBackend | None, default=None
            Optional pre-initialized ``PersianG2PBackend`` instance to share
            across multiple ``Phonemizer`` instances without reloading weights.
        g2p_n_threads : int | None, default=None
            Optional CPU thread count for ``llama-cpp-python`` GGUF inference.
            Defaults to the number of available CPU cores when ``None``.

        Raises
        ------
        ValueError
            If ``output_format``, ``backend``, ``english_mode``, or
            ``diacritic_level`` is set to an unsupported value.
        FileNotFoundError
            If an explicitly provided ``lexicon_path``, ``english_lexicon_path``,
            or local GGUF model path does not exist.
        ImportError
            If ``backend="g2p"`` is requested without the required optional
            dependencies (``llama-cpp-python``/``huggingface_hub`` for GGUF, or
            ``torch``/``transformers`` for HuggingFace models).
        """

        if output_format != "eraab":
            raise ValueError("This project supports only output_format='eraab'.")
        if backend not in self._SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}. Expected one of {sorted(self._SUPPORTED_BACKENDS)}."
            )
        if english_mode not in self._SUPPORTED_ENGLISH_MODES:
            raise ValueError(
                f"Unsupported english_mode={english_mode!r}. "
                f"Expected one of {sorted(self._SUPPORTED_ENGLISH_MODES)}."
            )
        if diacritic_level not in self._SUPPORTED_DIACRITIC_LEVELS:
            raise ValueError(
                f"Unsupported diacritic_level={diacritic_level!r}. "
                f"Expected one of {sorted(self._SUPPORTED_DIACRITIC_LEVELS)}."
            )

        self.diacritic_level = diacritic_level
        self.tts_overrides = dict(tts_overrides or {})
        self._normalized_tts_overrides = {
            normalize_lookup_key(k): v for k, v in self.tts_overrides.items()
        }
        self.output_format = "eraab"
        self.backend = "g2p" if g2p_backend is not None else backend
        self.convert_numbers = convert_numbers
        self.english_mode = english_mode
        self.english_transliterator = (
            english_transliterator
            if english_transliterator is not None
            else (
                EnglishTransliterator(lexicon_path=english_lexicon_path)
                if english_mode == "transliterate"
                else None
            )
        )
        self.normalizer = _TextNormalizer()
        self.additive_dict = dict(ERAAB_ADDITIVES)

        self.lexicon_path = Path(lexicon_path) if lexicon_path else DATA_DIR / "eraab_lexicon.json"
        if lexicon_path is not None and not self.lexicon_path.is_file():
            raise FileNotFoundError("Lexicon file not found: {}".format(self.lexicon_path))
        self.lexicon = EraabLexicon(self.lexicon_path if self.lexicon_path.is_file() else None)
        self.known_fa = self.lexicon.entries

        # Initialize optional neural G2P backend when requested.
        self.g2p_backend: PersianG2PBackend | None = None
        if self.backend == "g2p":
            self.g2p_backend = (
                g2p_backend
                if g2p_backend is not None
                else PersianG2PBackend(
                    model_path_or_repo=g2p_model,
                    gguf_file=g2p_gguf_file,
                    device=g2p_device,
                    n_threads=g2p_n_threads,
                )
            )
            self.lemmatizer = None
            self.morphology = Morphology(None)
            self.database_path = self._resolve_database_path(database_path)
            self.db = Database(self.database_path)
            self.nlp = _FallbackPipeline()
            self.has_dependency_parser = False
            return

        # Standard lexicon + dictionary + parser pipeline.
        self.lemmatizer = lemmatizer
        if self.lemmatizer is None and use_hazm:
            try:
                from hazm import Lemmatizer
                self.lemmatizer = Lemmatizer()
            except Exception as exc:
                LOGGER.info("Hazm is unavailable; fallback morphology will be used: %s", exc)

        self.morphology = Morphology(self.lemmatizer)

        self.database_path = self._resolve_database_path(database_path)
        self.db = Database(self.database_path)
        if self.database_path is None:
            LOGGER.info("No dictionary database found; the custom lexicon will be used.")
        elif not self.db.available:
            LOGGER.warning("Dictionary database is unavailable: %s", self.db.error or self.database_path)

        self.nlp = nlp
        if self.nlp is None and use_spacy_model:
            self.nlp = self._load_spacy_model()
        if self.nlp is None:
            self.nlp = _FallbackPipeline()
            self.has_dependency_parser = False
        else:
            self.has_dependency_parser = self._pipeline_has_parser(self.nlp)

    @staticmethod
    def _resolve_database_path(database_path: str | Path | None) -> Path | None:
        if database_path is not None:
            candidate = Path(database_path).expanduser()
            return candidate if candidate.is_file() else None

        candidates = (
            DATA_DIR / "moen_parsed.db",
            DATA_DIR / "dehkhoda.db",
            DATA_DIR / "dehkhoda_parsed.db",
        )
        return next((path for path in candidates if path.is_file()), None)

    @staticmethod
    def _pipeline_has_parser(nlp) -> bool:
        try:
            pipe_names = set(getattr(nlp, "pipe_names", []))
            return "parser" in pipe_names or "dependency_parser" in pipe_names
        except Exception:
            return False

    @staticmethod
    def normalize_eraab_key(word: str) -> str:
        """Normalize a Persian word for custom lexicon and dictionary lookup."""
        return normalize_lookup_key(word)

    def load_eraab_lexicon(self, file_path: str | Path | None = None) -> dict[str, str]:
        """Reload the custom lexicon from a JSON file."""
        self.lexicon.load(file_path or self.lexicon_path)
        self.known_fa = self.lexicon.entries
        return self.known_fa

    def _load_spacy_model(self):
        """Load the original project's local spaCy model when its files exist."""
        config_path = DATA_DIR / "cfg"
        model_path = DATA_DIR / "nlp_data"
        if not config_path.is_file() or not model_path.is_file():
            return None

        try:
            import spacy

            # Only load pickle files that belong to a trusted local model.
            with config_path.open("rb") as file:
                config = pickle.load(file)
            with model_path.open("rb") as file:
                model_bytes = pickle.load(file)

            lang_cls = spacy.util.get_lang_class(config["nlp"]["lang"])
            pipeline = lang_cls.from_config(config)
            pipeline.from_bytes(model_bytes)
            return pipeline
        except Exception as exc:
            LOGGER.warning("Could not load the optional spaCy model: %s", exc)
            return None

    def phonemize(self, text: str) -> str:
        """Return text with Persian diacritics while preserving source spacing."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return text

        normalized_text = self.normalizer.normalize(text)
        # Process line-by-line so dependency parsers do not create cross-line ezafe arcs.
        segments = re.split(r"(\r?\n)", normalized_text)
        output_segments = [
            segment if segment in ("\n", "\r\n") or not segment else self._phonemize_line(segment)
            for segment in segments
        ]
        return "".join(output_segments)

    def _phonemize_line(self, line: str) -> str:
        """Diacritize a single line of text."""
        if self.backend == "g2p" and self.g2p_backend is not None:
            return self._phonemize_line_with_g2p(line)

        protected_spans: list[tuple[int, int]] = []
        working_line = line
        if self.diacritic_level in {"tts", "ezafe"}:
            working_line = working_line.replace(",", "،")

        if self.english_mode == "transliterate" and self.english_transliterator is not None:
            working_line, protected_spans = self.english_transliterator.transliterate_text(working_line)

        doc = self.nlp(working_line)
        tokens = list(doc)
        protected_indices = self._collect_protected_token_indices(tokens, protected_spans)

        pronunciations = [
            tokens[index].text
            if index in protected_indices
            else self.phonemize_word(tokens, index)
            for index in range(len(tokens))
        ]

        # Apply syntax-dependent marks after all token pronunciations are ready.
        if self.has_dependency_parser:
            for index in range(len(tokens)):
                self.post_process(tokens, index, pronunciations, protected_indices)
        else:
            self._fallback_post_process(tokens, pronunciations, protected_indices)

        output_parts = []
        for token, pronunciation in zip(tokens, pronunciations):
            output_parts.append(pronunciation)
            output_parts.append(getattr(token, "whitespace_", ""))
        return "".join(output_parts)

    def _preprocess_line_for_g2p(self, line: str) -> tuple[str, list[tuple[int, int]]]:
        """Expand English words, numbers, and TTS symbols before G2P while tracking protected spans."""
        output_parts: list[str] = []
        protected_spans: list[tuple[int, int]] = []
        current_len = 0

        for match in TOKEN_PATTERN.finditer(line):
            token = match.group(0)
            replacement = token
            protect = False

            if (
                self.english_mode == "transliterate"
                and self.english_transliterator is not None
                and ENGLISH_WORD_RE.fullmatch(token)
            ):
                replacement = self.english_transliterator.transliterate_word(token)
                protect = True
            elif not token.isspace() and not valid_word(token):
                if self.convert_numbers:
                    spoken_number = number_to_persian_eraab(token)
                    if spoken_number is not None:
                        replacement = spoken_number
                        protect = True
                if not protect and token in TTS_SYMBOL_MAP:
                    replacement = TTS_SYMBOL_MAP[token]
                    protect = True

            span_start = current_len
            output_parts.append(replacement)
            current_len += len(replacement)
            if protect:
                protected_spans.append((span_start, current_len))

        return "".join(output_parts), protected_spans

    def _phonemize_line_with_g2p(self, line: str) -> str:
        """Diacritize a single line using the neural G2P backend and phoneme alignment."""
        working_line, protected_spans = self._preprocess_line_for_g2p(line)
        if self.diacritic_level in {"tts", "ezafe"}:
            # Normalize Latin commas inside Persian text to Persian commas for natural pauses.
            working_line = working_line.replace(",", "،")
        return diacritize_with_g2p(
            working_line,
            self.g2p_backend.predict,
            protected_spans=protected_spans,
            lexicon_overrides=self.known_fa,
            diacritic_level=self.diacritic_level,
            tts_overrides=self.tts_overrides,
            db_lookup_fn=self._g2p_db_fallback,
        )

    def _g2p_db_fallback(self, word: str) -> str | None:
        """Return a dictionary entry from data/*.db when G2P cannot align a word."""
        if not self.db.available:
            return None
        rows = self._lookup_database_forms(word)
        if not rows:
            return None
        return self.get_pronounce(rows[0]) or None

    @staticmethod
    def _collect_protected_token_indices(
        tokens,
        spans: list[tuple[int, int]],
    ) -> set[int]:
        """Return token indices whose character offsets fall inside transliterated spans."""
        if not spans:
            return set()
        protected: set[int] = set()
        for token_index, token in enumerate(tokens):
            token_start = getattr(token, "idx", -1)
            if token_start < 0:
                continue
            for span_start, span_end in spans:
                if span_start <= token_start < span_end:
                    protected.add(token_index)
                    break
        return protected

    def phonemize_word(self, sentence_tokens, idx: int) -> str:
        """Resolve a token using overrides, lexicon, dictionary, and morphology."""
        token = sentence_tokens[idx]
        original_word = token.text

        if getattr(token, "is_space", False):
            return original_word

        if not valid_word(original_word):
            if self.convert_numbers:
                spoken_number = number_to_persian_eraab(original_word)
                if spoken_number is not None:
                    return spoken_number
            if original_word in TTS_SYMBOL_MAP:
                return TTS_SYMBOL_MAP[original_word]
            return original_word

        key = self.normalize_eraab_key(original_word)

        # Keep common function words in their conventional Persian spelling.
        if key == "و":
            return "و"
        if key == "چون":
            return "چون"

        # 1. Runtime TTS overrides take highest priority across all diacritic levels.
        tts_override = self._normalized_tts_overrides.get(key)
        if tts_override is not None:
            return tts_override

        # 2. Entries from data/eraab_lexicon.json always apply verbatim in all modes.
        custom_pronunciation = self.known_fa.get(key)
        if custom_pronunciation is not None:
            return custom_pronunciation

        # In 'ezafe' mode, skip dictionary/morphology diacritics; ezafe is added in post-processing.
        if self.diacritic_level == "ezafe":
            return _strip_internal_diacritics(original_word)

        # Preserve explicitly marked input when no override exists.
        if self._has_diacritics(original_word):
            return _clean_tts_marks(original_word) if self.diacritic_level == "tts" else original_word

        # 3. Apply neighbor-based disambiguation for known same-POS homographs.
        context_pronunciation = self._resolve_context_override(sentence_tokens, idx, key)
        if context_pronunciation is not None:
            return _clean_tts_marks(context_pronunciation) if self.diacritic_level == "tts" else context_pronunciation

        # In 'tts' mode, only diacritize homographs and tricky cluster words from the dictionary.
        if self.diacritic_level == "tts" and key not in TTS_DISAMBIGUATE_WORDS:
            return _strip_internal_diacritics(original_word)

        resolved = self._resolve_dictionary_and_morphology(sentence_tokens, idx, original_word, key)
        if self.diacritic_level == "tts":
            return _clean_tts_marks(resolved)
        return resolved

    def _resolve_dictionary_and_morphology(
        self,
        sentence_tokens,
        idx: int,
        original_word: str,
        key: str,
    ) -> str:
        """Look up a token in the SQLite dictionary and fallback morphology rules."""
        token = sentence_tokens[idx]
        token_tag = getattr(token, "tag_", "") or ""
        is_verb = self._is_verb(token_tag, key)

        # 1. Prefer a dictionary entry for the exact spelling.
        exact_rows = self._lookup_database_forms(original_word)
        exact_pronunciation = self._select_token_pronunciation(
            sentence_tokens, idx, exact_rows, is_verb
        )
        if exact_pronunciation is not None:
            return exact_pronunciation

        # 2. Split the token into a lemma and its prefix/suffix.
        root, prefix, suffix = self.morphology.split(original_word)
        word_additives = (prefix, suffix)
        root_key = self.normalize_eraab_key(root)

        # 3. A custom root entry also applies to its inflected forms.
        custom_root_pronunciation = self.known_fa.get(root_key)
        if custom_root_pronunciation is not None:
            return self.phonemize_additives(custom_root_pronunciation, word_additives)

        # 4. Resolve known verb-stem homographs before noun dictionary records.
        if is_verb and root in ERAAB_VERB_STEMS:
            return self.phonemize_additives(ERAAB_VERB_STEMS[root], word_additives)

        # 5. Look up the root in the main dictionary.
        root_rows = self._lookup_database_forms(root)
        root_pronunciation = self._select_token_pronunciation(
            sentence_tokens, idx, root_rows, is_verb
        )
        if root_pronunciation is not None:
            return self.phonemize_additives(root_pronunciation, word_additives)

        return original_word

    def _resolve_context_override(self, sentence_tokens, idx: int, key: str) -> str | None:
        """Resolve same-POS homographs using immediate previous or next Persian words."""
        prev_idx = self._previous_word_index(sentence_tokens, idx)
        next_idx = self._next_word_index(sentence_tokens, idx)

        if prev_idx is not None:
            prev_key = self.normalize_eraab_key(sentence_tokens[prev_idx].text)
            override = (
                CONTEXT_PRONUNCIATION_OVERRIDES.get((key, prev_key, "prev"))
                or CONTEXT_PRONUNCIATION_OVERRIDES.get((key, prev_key, "any"))
            )
            if override is not None:
                return override

        if next_idx is not None:
            next_key = self.normalize_eraab_key(sentence_tokens[next_idx].text)
            override = (
                CONTEXT_PRONUNCIATION_OVERRIDES.get((key, next_key, "next"))
                or CONTEXT_PRONUNCIATION_OVERRIDES.get((key, next_key, "any"))
            )
            if override is not None:
                return override

        return None

    @staticmethod
    def _next_word_index(tokens, index: int) -> int | None:
        """Return the index of the next valid Persian word token, if any."""
        for candidate_index in range(index + 1, len(tokens)):
            candidate = tokens[candidate_index]
            if getattr(candidate, "is_space", False):
                continue
            if not valid_word(candidate.text):
                continue
            return candidate_index
        return None

    @staticmethod
    def _has_diacritics(word: str) -> bool:
        return any(char in "ًٌٍَُِّْٰ" for char in word)

    @staticmethod
    def _is_verb(tag: str, key: str) -> bool:
        if tag.startswith("V_") or tag == "VERB":
            return True
        if tag.startswith(("N_", "ADJ", "PROPN")) or tag in {"NOUN", "N", "ADJ"}:
            return False
        return key in ERAAB_VERB_STEMS

    def _lookup_database_forms(self, word: str) -> list[tuple[Any, ...]]:
        candidates = []
        for candidate in (word, self.normalize_eraab_key(word)):
            if candidate and candidate not in candidates:
                candidates.append(candidate)
        for candidate in candidates:
            rows = self.db.lookup_word(candidate)
            if rows:
                return rows
        return []

    def _select_token_pronunciation(self, sentence_tokens, idx, rows, is_verb: bool):
        """Select a dictionary pronunciation compatible with token POS."""
        if not rows:
            return None

        token = sentence_tokens[idx]
        tag = getattr(token, "tag_", "") or ""

        for row in rows:
            if len(row) < 4:
                continue
            database_family = self.translate_pos(row[3])
            if not database_family:
                continue
            if is_verb and database_family == "VERB":
                pron = self.get_pronounce(row)
                if pron:
                    return pron
            if not is_verb and self._tag_matches_family(tag, database_family):
                pron = self.get_pronounce(row)
                if pron:
                    return pron

        if is_verb:
            return None

        # Use a unique non-verb record safely even when a fallback tagger guessed NOUN.
        non_verb_rows = [
            row for row in rows
            if (len(row) <= 3 or self.translate_pos(row[3]) != "VERB") and self.get_pronounce(row)
        ]
        if len(non_verb_rows) == 1:
            return self.get_pronounce(non_verb_rows[0])

        # Fall back to the first non-verb entry when no dependency parser is available.
        if not tag or not self.has_dependency_parser:
            if non_verb_rows:
                return self.get_pronounce(non_verb_rows[0])
            return self.get_pronounce(rows[0]) or None

        return None

    @staticmethod
    def _tag_matches_family(tag: str, family: str) -> bool:
        if not tag:
            return False
        if family == "VERB":
            return tag.startswith("V_") or tag == "VERB"
        if family == "ADJ":
            return tag.startswith("ADJ") or tag == "ADJ"
        if family == "NOUN":
            return tag.startswith(("N_", "PROPN")) or tag in {"NOUN", "N"}
        if family == "ADV":
            return tag.startswith("ADV") or tag == "ADV"
        if family == "ADP":
            return tag in {"PREP", "ADP", "P"}
        if family == "PRON":
            return tag.startswith("PRO") and not tag.startswith("PROPN")
        return False

    @staticmethod
    def _split_lemma(word: str, lemma: str) -> tuple[str, str, str]:
        """Find the longest lemma form contained in a word."""
        return Morphology._split_hazm_lemma(word, lemma)

    def phonemize_additives(self, pronounce: str, word_additives) -> str:
        """Apply known prefixes and suffixes without losing ZWNJ characters."""
        if not word_additives:
            return pronounce
        prefix, suffix = word_additives
        prefix_pronunciation = self._pronounce_additive(prefix, is_prefix=True)
        suffix_pronunciation = self._pronounce_additive(suffix, is_prefix=False)
        return prefix_pronunciation + pronounce + suffix_pronunciation

    def _pronounce_additive(self, additive: str, is_prefix: bool = False) -> str:
        if not additive:
            return ""

        key = additive.strip(self.ZWNJ)
        if not key:
            return additive

        mapped = self.additive_dict.get(key, additive)
        mapped = str(mapped)

        if additive.startswith(self.ZWNJ) and not mapped.startswith(self.ZWNJ):
            mapped = self.ZWNJ + mapped
        if additive.endswith(self.ZWNJ) and not mapped.endswith(self.ZWNJ):
            mapped += self.ZWNJ
        return mapped

    @staticmethod
    def get_pronounce(row) -> str:
        """Extract and sanitize the Persian diacritized form from a dictionary row."""
        if len(row) <= 2 or row[2] is None:
            return ""
        return strip_leading_diacritics(str(row[2]).strip())

    def choose_pronounce(self, sentence_tokens, idx: int, pronounces) -> str:
        """Choose a dictionary pronunciation using POS where possible."""
        token = sentence_tokens[idx]
        tag = getattr(token, "tag_", "") or ""
        for row in pronounces:
            if len(row) > 3:
                family = self.translate_pos(row[3])
                if family and self._tag_matches_family(tag, family):
                    return self.get_pronounce(row)
        return self.get_pronounce(pronounces[0]) if pronounces else ""

    @staticmethod
    def translate_pos(pos: str | None) -> str:
        """Map Dehkhoda/Moein part-of-speech labels to broad POS families."""
        if not pos:
            return ""
        value = unicodedata.normalize("NFC", str(pos)).strip()
        for prefix, family in sorted(POS_PREFIXES.items(), key=lambda item: len(item[0]), reverse=True):
            if value.startswith(prefix):
                return family
        return ""

    @staticmethod
    def _is_spoken_heh(pronunciation: str) -> bool:
        """Determine whether a final 'ه' is pronounced (/h/) rather than silent (/e/)."""
        key = normalize_lookup_key(pronunciation)
        if key in SPOKEN_HEH_WORDS or key.endswith(SPOKEN_HEH_SUFFIXES):
            return True

        # Inspect characters immediately preceding the final 'ه'.
        trimmed = pronunciation.rstrip("ًٌٍَُِّْٰ")
        if not trimmed.endswith("ه") or len(trimmed) < 2:
            return False

        prefix = trimmed[:-1]
        # Damma or sukun before final 'ه' indicates a spoken /h/ (e.g. 'تَوَجُّه', 'وَجْه').
        if prefix.endswith(("ُ", "ْ")):
            return True

        bare_prefix = prefix.rstrip("ًٌٍَُِّْٰ")
        # Words ending in 'اه' (e.g. 'راه', 'نگاه', 'دانشگاه') almost always have a spoken /h/.
        return bare_prefix.endswith("ا")

    def add_ezafe(self, target_idx: int, phonemized_list: list[str]) -> None:
        """Add an ezafe marker to a valid Persian nominal head when syntax requires it."""
        if not (0 <= target_idx < len(phonemized_list)):
            return

        pronunciation = phonemized_list[target_idx]
        if not pronunciation or not valid_word(pronunciation):
            return

        # Never attach ezafe to prepositions or conjunctions.
        if normalize_lookup_key(pronunciation) in PREPOSITIONS | CONJUNCTIONS:
            return

        if pronunciation.endswith(("ِ", "‌ی", "یِ", "هٔ")):
            return

        bare = pronunciation.rstrip("ًٌٍَُِّْٰ")
        if self.diacritic_level == "tts" and bare.endswith("های"):
            return
        if bare.endswith("ه"):
            suffix = "ِ" if self._is_spoken_heh(pronunciation) else "‌ی"
        elif bare.endswith("او"):
            # Final 'و' after 'ا' is usually consonantal /v/ (e.g. 'گاوِ', 'ناوِ').
            suffix = "ِ"
        elif bare.endswith(("ا", "و")):
            suffix = "یِ"
        else:
            suffix = "ِ"
        phonemized_list[target_idx] += suffix

    def post_process(
        self,
        doc,
        idx: int,
        phonemized_list: list[str],
        protected_indices: set[int] | None = None,
    ) -> None:
        """Apply parser-based ezafe rules to syntactic nominal heads."""
        protected = protected_indices or set()
        token = doc[idx]
        dependency = getattr(token, "dep_", "")

        # Adjectival modifiers require ezafe on their nominal head.
        if dependency == "amod":
            head_index = getattr(getattr(token, "head", None), "i", -1)
            if (
                0 <= head_index < len(doc)
                and not (head_index in protected and idx in protected)
                and not self._is_blocked_by_following_punct(doc, head_index)
            ):
                self.add_ezafe(head_index, phonemized_list)
            return

        # A nominal modifier with an explicit case marker is usually governed
        # by a preposition and must not trigger ezafe on the head.
        if dependency in {"nmod", "nmod:poss"}:
            children = list(getattr(token, "children", []))
            has_case_marker = any(getattr(child, "dep_", "") == "case" for child in children)
            if not has_case_marker:
                head_index = getattr(getattr(token, "head", None), "i", -1)
                if (
                    0 <= head_index < len(doc)
                    and not (head_index in protected and idx in protected)
                    and not self._is_blocked_by_following_punct(doc, head_index)
                ):
                    self.add_ezafe(head_index, phonemized_list)

    _EZAFE_BLOCKING_PUNCT = frozenset({
        "(", ")", "[", "]", "{", "}",
        "،", ",", ".", ":", ";", "؛",
        "!", "?", "؟", "…", "—", "–", "/", "\\",
    })

    def _is_blocked_by_following_punct(self, tokens, head_index: int) -> bool:
        """Return True if the next non-space token after head_index blocks ezafe."""
        for next_idx in range(head_index + 1, len(tokens)):
            next_token = tokens[next_idx]
            if getattr(next_token, "is_space", False):
                continue
            return next_token.text in self._EZAFE_BLOCKING_PUNCT
        return False

    def _fallback_post_process(
        self,
        tokens,
        pronunciations: list[str],
        protected_indices: set[int] | None = None,
    ) -> None:
        """Apply conservative adjective-based ezafe when no parser is present."""
        protected = protected_indices or set()
        for index, token in enumerate(tokens):
            if getattr(token, "is_space", False) or not valid_word(token.text):
                continue
            if index in protected or not self._is_adjective_token(token):
                continue

            previous_index = self._previous_word_index(tokens, index)
            if previous_index is None:
                continue
            if self._is_blocked_by_following_punct(tokens, previous_index):
                continue
            previous_token = tokens[previous_index]

            if self._is_adjective_token(previous_token):
                continue
            if normalize_lookup_key(previous_token.text) in PREPOSITIONS | CONJUNCTIONS:
                continue

            self.add_ezafe(previous_index, pronunciations)

    @staticmethod
    def _previous_word_index(tokens, index: int) -> int | None:
        for candidate_index in range(index - 1, -1, -1):
            candidate = tokens[candidate_index]
            if getattr(candidate, "is_space", False):
                continue
            if not valid_word(candidate.text):
                continue
            return candidate_index
        return None

    def _is_adjective_token(self, token) -> bool:
        tag = getattr(token, "tag_", "") or ""
        if tag.startswith("ADJ") or tag == "ADJ":
            return True
        key = normalize_lookup_key(token.text)
        if key in COMMON_ADJECTIVES:
            return True
        rows = self._lookup_database_forms(token.text)
        return any(len(row) > 3 and self.translate_pos(row[3]) == "ADJ" for row in rows)

    def close(self) -> None:
        """Close the optional dictionary database and release G2P model resources."""
        if getattr(self, "db", None) is not None:
            self.db.close()
        if getattr(self, "g2p_backend", None) is not None:
            self.g2p_backend.close()

    def __enter__(self) -> "Phonemizer":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

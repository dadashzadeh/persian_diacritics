# persian diacritics

A lightweight, modular Python library for **Persian (Farsi) text diacritization (Eraab) and TTS preprocessing**.

Designed specifically to prepare real-world Persian text for both **neural multilingual TTS engines** (which require natural Persian prosody without Arabic-like over-diacritization) and **traditional/educational pipelines** requiring full vowelization.

## Features

- **Dual Diacritization Backends**
  - **`lexicon` (Default):** Zero-dependency fast pipeline using custom JSON lexicons, optional SQLite dictionaries (Moein/Dehkhoda), morphological splitting, and optional Hazm/spaCy integration.
  - **`g2p` (Neural):** Context-aware homograph disambiguation and high-accuracy ezafe detection powered by [`mehdi-hf/persian-g2p-0.6b`](https://huggingface.co/mehdi-hf/persian-g2p-0.6b), aligned back onto the original Persian orthography via dynamic programming.
- **GGUF & Transformers Support (`auto` / `cpu` / `gpu`)**
  - Run quantized `.gguf` models (e.g., `Q6_K.gguf`) via `llama-cpp-python` without PyTorch, or load full HuggingFace models via `transformers`.
  - Automatic GPU detection (`CUDA` / `MPS`) with seamless fallback to CPU, or explicit device selection.
- **3 Diacritic Density Levels (`tts`, `ezafe`, `full`)**
  - **`tts`:** Optimized for neural TTS — keeps syntactic ezafe, homographs, and tricky consonant clusters while stripping Arabic-triggering marks (`ّ`, `ْ`, redundant `وُ`).
  - **`ezafe`:** Minimalist mode adding only syntactic ezafe markers and explicit user overrides.
  - **`full`:** Full vowelization including short vowels, shadda, and ezafe.
- **English-to-Persian Transliteration (`english_mode="transliterate"`)**
  - Multi-layer conversion for embedded English words, brand names, and acronyms into TTS-friendly diacritized Persian (custom JSON lexicon → acronym spelling → optional CMUdict via `pronouncing` → rule-based G2P fallback).
- **Number & Symbol Expansion**
  - Converts ASCII, Persian (`۰-۹`), and Arabic-Indic integers, decimals, percentages, and common symbols into spoken Persian words.
- **Strict Custom Override Priority**
  - Entries in `data/eraab_lexicon.json`, `data/english_lexicon.json`, and runtime `tts_overrides` are always respected across all modes.

---

## Installation

### Core (zero external dependencies)
```bash
pip install -e .
```

### With Quantized GGUF Backend + English CMUdict (Recommended for TTS)
```bash
pip install -e ".[gguf,english]"
```

> **Note for NVIDIA GPU with GGUF:** Install a CUDA-enabled wheel of `llama-cpp-python`, for example (CUDA 12.4):
> ```bash
> pip install llama-cpp-python --force-reinstall --no-cache-dir --extra-index-url [https://abetlen.github.io/llama-cpp-python/whl/cu124](https://abetlen.github.io/llama-cpp-python/whl/cu124)
> ```

### With Full HuggingFace Transformers Backend
```bash
pip install -e ".[transformers,english]"
```

### With Lexicon NLP Enhancements (Hazm / spaCy)
```bash
pip install -e ".[lexicon]"
```

---

## Quick Start

### 1. Neural G2P Backend (GGUF — Recommended for Neural TTS)
```python
from persian_diacritics import PersianDiacritizer

text = "توجه ویژه‌ای به کلیدواژه‌های فرعی و نان تست (Google Keyword Planner) داشته باشید."

with PersianDiacritizer(
    backend="g2p",
    g2p_model="models/persian-g2p-0.6b.Q6_K.gguf",
    g2p_device="auto",             # "auto", "cpu", "gpu", "cuda", or "mps"
    diacritic_level="tts",         # "tts", "ezafe", or "full"
    english_mode="transliterate",  # "keep" or "transliterate"
) as diacritizer:
    print("Device:", diacritizer.g2p_backend.resolved_device)
    print(diacritizer.phonemize(text))
```

### 2. Download GGUF Directly from HuggingFace Hub
```python
with PersianDiacritizer(
    backend="g2p",
    g2p_model="mehdi-hf/persian-g2p-0.6b-GGUF",
    g2p_gguf_file="persian-g2p-0.6b.Q6_K.gguf",
    g2p_device="cpu",
    english_mode="transliterate",
) as diacritizer:
    print(diacritizer.phonemize(text))
```

### 3. Full HuggingFace Transformers Model
```python
with PersianDiacritizer(
    backend="g2p",
    g2p_model="mehdi-hf/persian-g2p-0.6b",
    g2p_device="gpu",
    english_mode="transliterate",
) as diacritizer:
    print(diacritizer.phonemize(text))
```

### 4. Fast Lexicon Backend (No Neural Model Required)
```python
from persian_diacritics import PersianDiacritizer

with PersianDiacritizer(
    backend="lexicon",
    diacritic_level="tts",
    english_mode="transliterate",
) as diacritizer:
    print(diacritizer.phonemize("بیش از 22.5% کاربران از PDF و USB استفاده می‌کنند."))
```

---

## Diacritic Levels Comparison

| Feature | `"ezafe"` | `"tts"` (Default) | `"full"` |
| :--- | :---: | :---: | :---: |
| Syntactic Ezafe (`ِ`, `‌ی`, `یِ`) | Yes | Yes (clean) | Yes |
| Homographs & tricky clusters (`تُست`, `گُل`, `فَرعی`) | No | Yes | Yes |
| Full internal short vowels on common words | No | No | Yes |
| Shadda (`ّ`) & Sukun (`ْ`) | Stripped | Stripped | Kept |
| Custom `data/*.json` & `tts_overrides` | Always applied | Always applied | Always applied |

---

## Custom Pronunciations & Lexicons

1. **Persian Lexicon (`persian_diacritics/data/eraab_lexicon.json`)**
   Supports either a JSON array of diacritized words or an explicit `key: value` mapping:
   ```json
   {
     "هدر": "هِدِر",
     "هدرها": "هِدِرها",
     "توجه": "توجه"
   }
   ```

2. **English Transliteration Lexicon (`persian_diacritics/data/english_lexicon.json`)**
   ```json
   {
     "google": "گوگِل",
     "semrush": "سِمراش",
     "ahrefs": "اِی اِچ رِفس",
     "spotify": "اِسپاتیفای"
   }
   ```

3. **Runtime Overrides**
   ```python
   diacritizer = PersianDiacritizer(
       backend="g2p",
       g2p_model="models/persian-g2p-0.6b.Q6_K.gguf",
       tts_overrides={"فرعی": "فَرعی"},
   )
   ```

---

## Project Structure

```text
persian-diacritics/
├── pyproject.toml
├── MANIFEST.in
├── README.md
├── LICENSE
└── persian_diacritics/
    ├── __init__.py
    ├── diacritizer.py      # Main PersianDiacritizer pipeline
    ├── dicts.py            # Morphological, POS, spoken-heh, and symbol rules
    ├── english.py          # Multi-layer English-to-Persian transliterator
    ├── g2p_aligner.py      # DP Grapheme-Phoneme aligner (Repr. 1 -> Eraab)
    ├── g2p_backend.py      # Unified GGUF (llama.cpp) & Transformers backend
    ├── lexicon.py          # Custom JSON lexicon loader
    ├── morphology.py       # Affix splitting with optional Hazm support
    ├── utils.py            # Normalization, number-to-word expansion, SQLite DB
    └── data/
        ├── english_lexicon.json
        └── eraab_lexicon.json
        └── moen_parsed.db
```

---

## Choosing an Output Mode for Your TTS Model

Before using this library, check what your TTS model actually expects as input.
The answer decides which `diacritic_level` (or whether a phoneme output) you need.

### Step 1: Find out what the model consumes

| Where to look | What to look for | What it means |
|---|---|---|
| README / model card | `phonemizer`, `espeak-ng`, `G2P`, `IPA`, `misaki` | Model needs phoneme input |
| `config.json` | `phoneme_type`, `phoneme_id_map`, `espeak.voice` | Model needs phoneme input (e.g. Piper / VITS) |
| Token vocabulary (`vocab`, `tokens.txt`) | IPA symbols such as `ʃ`, `ʒ`, `ɒ`, `ɾ` | Phoneme input |
| Token vocabulary | Persian/Arabic letters | Raw text (grapheme) input |
| Inference code | `phonemize(`, `text_to_sequence`, `KPipeline` | A phonemizer runs before the model |
| Runtime errors | `espeak not installed` | The model depends on an external phonemizer |

### Step 2: Pick the matching pipeline

| Model input | Recommended setup |
|---|---|
| Raw Persian text (multilingual neural TTS) | `backend="g2p"` or `"lexicon"`, `diacritic_level="tts"` |
| Raw text, only ezafe needed | `diacritic_level="ezafe"` |
| Educational / full vowelization | `diacritic_level="full"` |
| IPA phonemes (Piper, Kokoro, StyleTTS2 style) | Use the G2P phoneme output (Repr. 1) and convert it to the model's own symbol set |

### Step 3: Verify the model supports Persian sounds

Open the model vocabulary and check for the Persian-specific phonemes:
`ʃ` (ش), `ʒ` (ژ), `x` (خ), `q` / `ɢ` (ق/غ), `ɒ` (آ), `tʃ` (چ).
If they are missing, the model cannot speak Persian correctly, even with a perfect G2P front end.

### Common pitfalls

- **Symbol mismatch:** a model trained on espeak-style IPA will not understand another notation.
  Convert Repr. 1 to IPA first, then remove or map symbols that are not in the model vocabulary.
- **espeak-ng format:** espeak-ng accepts only its own IPA dialect, not arbitrary IPA strings.
- **Grapheme-only models:** these learn pronunciation from raw text, so wrong readings are hard to fix.
  Diacritics, ezafe markers and custom lexicons (`tts_overrides`) are the practical way to correct them.
- **Latin words in Persian text:** G2P models trained on Persian will guess their pronunciation badly.
  Use `english_mode="transliterate"` so words like `SEO` become Persian spellings before G2P.

### Quick decision guide

1. Does the model vocabulary contain IPA symbols? Use phoneme output.
2. Does it contain only letters? Use `tts` or `ezafe` diacritics.
3. Unsure? Test `tts` first, then compare with `ezafe` and `full` on homographs like `گُل` / `گِل`.

---

## Acknowledgments

- Neural G2P alignment is designed for [`mehdi-hf/persian-g2p-0.6b`](https://huggingface.co/mehdi-hf/persian-g2p-0.6b) (Repr. 1 phoneme notation).

## Additional Resources

The following projects, datasets, and models provide
additional resources for Persian text processing,
grapheme-to-phoneme conversion (G2P), phonemization,
and pronunciation disambiguation.

These resources are independent projects and are not
required dependencies of this repository.

### Persian G2P Tools & Research

- **[HomoRich – Persian Homograph Dataset](https://github.com/MahtaFetrat/HomoRich-G2P-Persian)**
  A large-scale Persian sentence-level dataset for
  G2P conversion, focusing on homograph disambiguation
  and contextual pronunciation.

- **[GE2PE – Persian Grapheme-to-Phoneme](https://github.com/Sharif-SLPL/GE2PE)**
  A research project introducing context-based
  Persian G2P models and datasets for pronunciation,
  Ezafe detection, and homograph disambiguation.

### Persian G2P Models

- **[Persian G2P 0.6B – GGUF](https://huggingface.co/mradermacher/persian-g2p-0.6b-GGUF)**
  Quantized versions of a Persian G2P language model,
  suitable for local inference using GGUF-compatible
  runtimes such as llama.cpp and Ollama.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Original Project & Attribution

This project is forked from
[de-mh/persian_phonemizer](https://github.com/de-mh/persian_phonemizer),
originally developed by [Mohamadhosein Dehghani](https://github.com/de-mh).

The original project is licensed under the MIT License.
Its original copyright notice and license terms are preserved
in this repository.

This fork has been independently extended and maintained
with additional features and modifications.

"""Lexical and morphological rules for Persian diacritization."""

# Persian verb stems whose spelling is ambiguous in general dictionaries.
ERAAB_VERB_STEMS = {
    "کن": "کُن",
}

# Persian affix pronunciations. Unknown affixes are preserved as written.
ERAAB_ADDITIVES = {
    # Personal and verbal endings
    "م": "َم",
    "ی": "ی",
    "یم": "یم",
    "ید": "ید",
    "ند": "َند",
    "ه": "ه",
    "ه‌ام": "ه‌اَم",
    "ه‌ای": "ه‌ای",
    "ه‌ایم": "ه‌ایم",
    "ه‌اید": "ه‌اید",
    "ه‌اند": "ه‌اند",
    "‌ام": "اَم",
    "‌ات": "اَت",
    "‌اش": "اَش",
    "مان": "مان",
    "تان": "تان",
    "شان": "شان",
    # Derivational and comparative endings
    "تر": "تَر",
    "ترین": "تَرین",
    "یی": "یی",
    "ان": "ان",
    # Plural endings. Ezafe is handled by syntax, not by this table.
    "ها": "ها",
    "های": "های",
    "هایی": "هایی",
    # Verbal prefixes
    "ب": "بِ",
    "ن": "نَ",
    "می": "می‌",
    "نمی": "نِمی‌",
}

# Dictionary part-of-speech labels mapped to the parser tag families.
POS_PREFIXES = {
    "مص": "VERB",
    "اِمص": "VERB",
    "فعل": "VERB",
    "صفت": "ADJ",
    "ص": "ADJ",
    "اِ": "NOUN",
    "اسم": "NOUN",
    "قید": "ADV",
    "ق": "ADV",
    "ضمیر": "PRON",
    "ضم": "PRON",
    "حرف": "ADP",
    "حر": "ADP",
}

# A compact fallback adjective vocabulary used when no dependency parser exists.
# Extend this set with domain-specific adjectives as needed.
COMMON_ADJECTIVES = {
    "اصلی",
    "فرعی",
    "جدید",
    "قدیمی",
    "مهم",
    "بزرگ",
    "کوچک",
    "خوب",
    "بد",
    "مناسب",
    "فارسی",
    "انگلیسی",
    "تخصصی",
    "عمومی",
    "اختصاصی",
    "مختلف",
    "بیشتر",
    "کمتر",
    "دقیق",
    "صحیح",
    "درست",
    "طبیعی",
    "رایج",
    "کوتاه",
    "بلند",
    "ساده",
    "پیچیده",
    "کامل",
    "بهتر",
    "بهترین",
    "مفید",
    "کاربردی",
    "ضروری",
    "قابل‌استفاده",
}

PREPOSITIONS = {
    "از", "به", "با", "در", "بر", "برای", "تا", "بدون", "روی",
    "زیر", "نزد", "نزدیک", "مانند", "مثل", "چون", "همچون", "طبق",
    "درباره", "میان", "بین", "پس", "پیش", "سوی", "جز",
}

CONJUNCTIONS = {"و", "یا", "اما", "ولی", "بلکه", "زیرا", "پس"}

# Words ending in a pronounced final 'ه' (/h/) that take kasra ('ِ') instead of '‌ی'.
SPOKEN_HEH_WORDS = {
    "توجه",
    "متوجه",
    "شبیه",
    "توجیه",
    "تنبیه",
    "تشبیه",
    "رفاه",
    "گروه",
    "کوه",
    "اندوه",
    "انبوه",
    "شکوه",
    "پژوه",
    "ستوه",
    "مکروه",
    "مرفه",
    "منزه",
    "وجه",
    "فقه",
    "شبه",
    "ده",
    "مه",
    "زه",
    "آگه",
    "تنگه",
}

# Productive suffixes ending in a pronounced final 'ه' (/h/).
SPOKEN_HEH_SUFFIXES = (
    "گاه",
    "خواه",
    "پژوه",
    "فروشگاه",
    "شبیه",
    "توجیه",
)

# Standalone symbols expanded into diacritized Persian words for TTS.
TTS_SYMBOL_MAP = {
    "%": "دَرصَد",
    "٪": "دَرصَد",
    "+": "بِه‌عَلاوِه‌ی",
    "=": "مُساویِ",
    "&": "وَ",
}

# Lightweight neighbor-based overrides for same-POS homographs.
# Key format: (target_word_key, neighbor_word_key, direction) where direction is 'prev', 'next', or 'any'.
CONTEXT_PRONUNCIATION_OVERRIDES = {
    ("کرم", "خاکی", "next"): "کِرم",
    ("کرم", "ابریشم", "next"): "کِرم",
    ("کرم", "پوست", "any"): "کِرِم",
    ("کرم", "دست", "any"): "کِرِم",
    ("کرم", "ضدآفتاب", "any"): "کِرِم",
    ("دور", "همی", "next"): "دُور",
    ("دور", "برگردان", "next"): "دُور",
    ("ملک", "مسکونی", "next"): "مِلک",
    ("ملک", "تجاری", "next"): "مِلک",
}
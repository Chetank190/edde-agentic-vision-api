import re


def safe_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"none assigned", "none", "nan"}:
        return ""
    return text


def normalize_for_model(text: str) -> str:
    text = safe_text(text).lower()
    text = re.sub(r"[^\w\s\-:.'\"()/_]", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def advanced_clean_ocr_text(raw_text: str) -> str:
    """Mirrors utils.advanced_clean_ocr_text for discipline_engine / late merge parity."""
    if not raw_text or not raw_text.strip():
        return ""

    text = raw_text
    cleanup_patterns = [
        r"Project No.*?Saved:.*",
        r"DATE PLOTTED:.*?(AM|PM)",
        r"PLOT DATE:.*?\d{4}",
        r"FILE NAME:.*?\.dwg",
        r"DRAWING NO:.*?\n",
        r"REVISION:.*?\n",
        r"SCALE:.*?\n",
        r"DRAWN BY:.*?\n",
        r"CHECKED BY:.*?\n",
        r"AutoCAD.*?\n",
        r"©.*?\d{4}.*?\n",
        r"\b[A-Z]{2,}\s*\d+[A-Z]*\b",
    ]
    for pattern in cleanup_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL)

    text = re.sub(r"[^\w\s\-:.'\"()/_,]", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\n\s*\n", "\n", text)

    words = text.split()
    filtered_words = []
    for word in words:
        if len(word) >= 3 or word.lower() in [
            "ac",
            "dc",
            "hp",
            "tv",
            "pc",
            "av",
            "it",
            "up",
            "dn",
            "no",
            "rm",
            "wc",
        ]:
            filtered_words.append(word)

    text = " ".join(filtered_words)
    text = re.sub(r"\b(\w+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
    return text.strip()


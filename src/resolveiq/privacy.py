"""Pattern-based masking of sensitive data. Not a complete PII solution."""
import re


def mask_pii(text: str) -> str:
    text = re.sub(r"\b(?:\d[ -]?){13,19}\b", "[CARD] ", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    return re.sub(r"(?<!\w)\+?\d[\d -]{9,}\d", "[PHONE]", text)

"""Strict GSM8K final-line numeric exact match."""
from decimal import Decimal
import re


NUMBER = re.compile(r"####[ \t]+([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)")


def answer(text):
    lines = text.rstrip().splitlines()
    match = NUMBER.fullmatch(lines[-1].strip()) if lines else None
    if match:
        value = Decimal(match[1].replace(",", ""))
        if not value:
            return "0"
        fixed = format(value, "f")
        return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed
    return None

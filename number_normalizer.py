"""Normalise one Traditional Chinese or English numeric expression."""

import argparse
from dataclasses import dataclass
from decimal import Decimal, localcontext
import json
import re
import unicodedata


@dataclass(frozen=True)
class Number:
    value: Decimal
    unit: str = "number"

    def to_dict(self) -> dict[str, str]:
        text = format(self.value, "f")
        return {"value": text.rstrip("0").rstrip(".") if "." in text else text, "unit": self.unit}


_SMALL = {"十": 10, "百": 100, "千": 1000}
_LARGE = {"萬": 10_000, "億": 100_000_000, "兆": 1_000_000_000_000}
_DIGITS = "零一二三四五六七八九"
_ALTERNATE = str.maketrans("〇○兩两壹貳贰參叁肆伍陸陆柒捌玖拾佰仟万亿点块", "零零二二一二二三三四五六六七八九十百千萬億點塊")
_SHORT_TENS = str.maketrans({"廿": "二十", "卅": "三十", "卌": "四十"})
_TO_ASCII = str.maketrans(_DIGITS, "0123456789")
_ARABIC = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_EN_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_EN_VALUES = {word: value for value, word in enumerate(_EN_SMALL)}
_EN_TENS = {word: index * 10 for index, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2
)}
_EN_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000, "trillion": 1_000_000_000_000}
_UNITS = {
    "元": "TWD", "圓": "TWD", "塊": "TWD", "新臺幣": "TWD", "新台幣": "TWD", "twd": "TWD", "ntd": "TWD", "nt$": "TWD",
    "美元": "USD", "美金": "USD", "usd": "USD", "us$": "USD", "us dollar": "USD", "us dollars": "USD", "dollar": "USD", "dollars": "USD",
    "$": "dollar", "%": "percent", "percent": "percent", "per cent": "percent",
    "人": "people", "位": "people", "people": "people", "person": "people", "persons": "people",
    "歲": "age", "years old": "age", "year old": "age",
    "天": "day", "日": "day", "day": "day", "days": "day",
    "月": "month", "個月": "month", "month": "month", "months": "month",
    "年": "year", "year": "year", "years": "year",
    "個": "count", "名": "people", "席": "seat", "席次": "seat", "seat": "seat", "seats": "seat",
    "次": "occurrence", "屆": "term", "任": "term", "項": "item", "種": "kind", "級": "level", "條": "article", "款": "clause",
    "縣": "county", "市": "city", "縣市": "county_or_city", "直轄市": "municipality",
}
_PREFIXES = ("新臺幣", "新台幣", "美元", "美金", "twd", "ntd", "nt$", "usd", "us$", "$")
# ASCII suffixes must be separate words. Currency codes and symbols can touch a digit.
_SUFFIX = re.compile(
    r"(?:" + "|".join(
        (r"\s+" if unit.isascii() and unit[0].isalpha() and unit not in {"twd", "ntd", "usd"} else r"\s*")
        + re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True)
    ) + r")$"
)


def _chinese_section(text: str) -> Decimal | None:
    if re.fullmatch(_ARABIC, text):
        return Decimal(text.replace(",", ""))
    whole, point, fraction = text.partition("點")
    if point and not re.fullmatch(f"[{_DIGITS}0-9]+", fraction):
        return None
    value = _chinese_integer_section(whole)
    if value is None:
        return None
    if point:
        return Decimal(f"{value}.{fraction.translate(_TO_ASCII)}")
    return Decimal(value)


def _chinese_integer_section(text: str) -> int | None:
    digits = text.translate(_TO_ASCII)
    if re.fullmatch(r"[0-9]+", digits):
        return int(digits)

    total = 0
    last_unit = 10_000
    previous_end = 0
    for match in re.finditer(r"[十百千]", text):
        unit = _SMALL[match[0]]
        coefficient = text[previous_end:match.start()].lstrip("零0")
        if not coefficient and not previous_end and unit == 10 and not match.start():
            coefficient = "一"
        digit = coefficient.translate(_TO_ASCII)
        if not re.fullmatch(r"[1-9]", digit) or unit >= last_unit:
            return None
        total += int(digit) * unit
        last_unit = unit
        previous_end = match.end()
    if not previous_end:
        return None
    tail = text[previous_end:].translate(_TO_ASCII)
    if not tail:
        return total
    if not re.fullmatch(r"[0-9]+", tail) or not 0 < int(tail) < last_unit:
        return None
    # 一百二 / 一千二 are colloquial and ambiguous without a lower unit or 零.
    if last_unit > 10 and len(tail) == 1:
        return None
    return total + int(tail)


def _chinese_number(text: str) -> Decimal | None:
    total = Decimal(0)
    last_scale = 10**16
    previous_end = 0
    for match in re.finditer(r"[萬億兆]", text):
        scale = _LARGE[match[0]]
        section = _chinese_section(text[previous_end:match.start()])
        # 金額為零時仍可能附上量級，例如「零萬元」。
        if section == 0 and not previous_end and match.end() == len(text):
            return Decimal(0)
        if section is None or not 0 < section < last_scale // scale or (previous_end and scale >= last_scale):
            return None
        if section != section.to_integral_value() and match.end() != len(text):
            return None
        total += section * scale
        last_scale = scale
        previous_end = match.end()
    if not previous_end:
        return _chinese_section(text)
    remainder = text[previous_end:]
    if not remainder:
        return total
    tail = _chinese_section(remainder)
    if tail is None or not 0 < tail < last_scale:
        return None
    # 一萬二 and 1萬2 leave the place value of the final digit unclear.
    if re.fullmatch(r"[1-9]", remainder) or re.fullmatch(f"[{_DIGITS[1:]}][{_DIGITS}]*", remainder):
        return None
    return total + tail


def _english_group(words: list[str]) -> int | None:
    total = 0
    if len(words) >= 2 and words[1] == "hundred" and (words[0] == "a" or words[0] in _EN_SMALL[1:10]):
        total = _EN_VALUES.get(words[0], 1) * 100
        words = words[2:]
        if words and words[0] == "and":
            words = words[1:]
            if not words:
                return None
    if not words:
        return total or None
    if len(words) == 1 and words[0] in _EN_VALUES and (not total or words[0] != "zero"):
        return total + _EN_VALUES[words[0]]
    if words[0] in _EN_TENS:
        if len(words) == 1:
            return total + _EN_TENS[words[0]]
        if len(words) == 2 and words[1] in _EN_SMALL[1:10]:
            return total + _EN_TENS[words[0]] + _EN_VALUES[words[1]]
    return None


def _english_number(text: str) -> Decimal | None:
    scaled = re.fullmatch(rf"({_ARABIC})\s+(thousand|million|billion|trillion)", text)
    if scaled:
        return Decimal(scaled[1].replace(",", "")) * _EN_SCALES[scaled[2]]
    if not re.fullmatch(r"[a-z]+(?:[\s-]+[a-z]+)*", text):
        return None
    words = text.replace("-", " ").split()
    total, start, previous_scale = 0, 0, 10**15
    fractional = ""
    if "point" in words:
        index = words.index("point")
        digits = words[index + 1:]
        if not digits or any(word not in _EN_SMALL[:10] for word in digits):
            return None
        fractional = "".join(str(_EN_VALUES[word]) for word in digits)
        words = words[:index]
    for index, word in enumerate(words):
        if word not in _EN_SCALES:
            continue
        scale = _EN_SCALES[word]
        section = words[start:index]
        group = 1 if section == ["a"] else _english_group(section)
        if not group or scale >= previous_scale:
            return None
        total += group * scale
        previous_scale, start = scale, index + 1
    tail = words[start:]
    if total and tail and tail[0] == "and":
        tail = tail[1:]
        if not tail:
            return None
    group = _english_group(tail) if tail else 0
    if group is None or (not tail and not total and not fractional):
        return None
    return Decimal(f"{total + group}.{fractional or '0'}")


def normalize_number(text: str) -> Number | None:
    """Return an exact value and unit, or None for unsupported/ambiguous text."""
    if not isinstance(text, str) or len(text) > 160:
        return None
    text = unicodedata.normalize("NFKC", text).strip().lower().translate(_ALTERNATE).translate(_SHORT_TENS)
    text = text.replace("−", "-").replace("‐", "-").replace("‑", "-")
    if not text:
        return None

    sign = 1
    sign_match = re.match(r"(?:([+\-負正])\s*|(minus|negative|plus|positive)\s+)", text)
    if sign_match:
        sign = -1 if (sign_match[1] or sign_match[2]) in {"-", "負", "minus", "negative"} else 1
        text = text[sign_match.end():]

    roc = text.startswith("民國")
    if roc:
        # 先留下年份寫法。等數字轉換成功後，再加 1911 換成西元。
        text = text[2:].strip()
        if re.fullmatch(r"元\s*年?", text):
            text = "1年"
    ordinal = text.startswith("第")
    if ordinal:
        text = text[1:].strip()
    prefix_unit = None
    if text.startswith("百分之"):
        prefix_unit, text = "percent", text[3:].strip()
    else:
        for prefix in _PREFIXES:
            if text.startswith(prefix):
                prefix_unit, text = _UNITS[prefix], text[len(prefix):].strip()
                break

    suffix = _SUFFIX.search(text)
    suffix_unit = _UNITS[suffix[0].strip()] if suffix else None
    if suffix:
        text = text[:suffix.start()].strip()
    # Handle `USD 5 dollars` and `新臺幣五元`, but reject conflicting units.
    if prefix_unit and suffix_unit and prefix_unit != suffix_unit:
        return None
    if not text:
        return None
    unit = prefix_unit or suffix_unit or "number"
    if sum(character.isdigit() for character in text) > 24:
        return None
    adjacent_digits = text.replace(" ", "") if re.search(r"[零一二三四五六七八九十百千萬億兆點]", text) else text
    with localcontext() as context:
        # Keep all digits when adding a fractional remainder below a scale such as 兆.
        context.prec = max(28, len(text) + 12)
        value = _chinese_number(adjacent_digits)
        # 原有的英文數字仍可使用，例如 one thousand。
        if value is None:
            value = _english_number(text)
    if value is None:
        return None
    if sign < 0 and value:
        value = value.copy_negate()
    if roc:
        if unit not in {"number", "year"} or not 1 <= value <= 999 or value != value.to_integral_value():
            return None
        return Number(value + 1911, "year")
    if ordinal and unit == "number":
        unit = "ordinal"
    return Number(value, unit)


def main() -> None:
    parser = argparse.ArgumentParser(description="將一個中文或英文數字寫法轉成阿拉伯數字。")
    parser.add_argument("expression", metavar="數字", help="例如 一萬二千、三十五點二五、民國35年")
    args = parser.parse_args()
    number = normalize_number(args.expression)
    if number is None:
        parser.exit(1, "無法辨識這個數字。請輸入一個明確的數字寫法，例如「一萬二千」。\n")
    print(json.dumps(number.to_dict()))


if __name__ == "__main__":
    main()

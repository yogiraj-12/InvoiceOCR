import dataclasses
import datetime as _dt
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


_DATE_KEYWORDS = {
    "invoice date": 5,
    "issue date": 5,
    "date of issue": 5,
    "issued": 3,
    "due date": 5,
    "payment due": 4,
    "date": 2,
    "dob": 5,
    "d.o.b": 5,
    "birth": 3,
}


_PRE_NUMERIC_DATE_RE = re.compile(
    r"(?<!\d)(?P<a>\d{1,4})\s*([\-\/.]|\s)\s*(?P<b>\d{1,2})\s*([\-\/.]|\s)\s*(?P<c>\d{1,4})(?!\d)"
)

_MONTH_NAME_RE_FRAGMENT = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

_PRE_MONTH_DD_YYYY_RE = re.compile(
    rf"(?i)(?<![a-z])(?P<month>{_MONTH_NAME_RE_FRAGMENT})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(?P<year>\d{{2,4}})(?!\d)"
)

_PRE_DD_MONTH_YYYY_RE = re.compile(
    rf"(?i)(?<!\d)(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month>{_MONTH_NAME_RE_FRAGMENT})\s*,?\s*(?P<year>\d{{2,4}})(?!\d)"
)

_ISO_STRICT_RE = re.compile(r"^(?P<year>19\d\d|20\d\d|2100)-(?P<month>0[1-9]|1[0-2])-(?P<day>0[1-9]|[12]\d|3[01])$")


@dataclasses.dataclass(frozen=True)
class TextItem:
    text: str
    confidence: Optional[float]
    bbox: Optional[Any] = None


@dataclasses.dataclass(frozen=True)
class DateCandidate:
    original_text: str
    context_text: str
    confidence: float
    keyword_score: int
    normalized: Optional[str] = None
    parse_error: Optional[str] = None
    ambiguous: bool = False


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _coerce_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x)


def _extract_items_from_predict_result(res_obj: Any) -> List[TextItem]:
    res = None
    if isinstance(res_obj, dict) and "res" in res_obj:
        res = res_obj.get("res")
    elif hasattr(res_obj, "res"):
        res = getattr(res_obj, "res")
    elif isinstance(res_obj, dict):
        res = res_obj

    if not isinstance(res, dict):
        return []

    rec_texts = res.get("rec_texts")
    rec_scores = res.get("rec_scores")
    rec_boxes = res.get("rec_boxes")
    if rec_boxes is None:
        rec_boxes = res.get("rec_polys")

    if isinstance(rec_texts, Sequence) and not isinstance(rec_texts, (str, bytes)):
        items: List[TextItem] = []
        for i, t in enumerate(rec_texts):
            conf = None
            if isinstance(rec_scores, Sequence) and i < len(rec_scores):
                conf = _safe_float(rec_scores[i])
            bbox = None
            if isinstance(rec_boxes, Sequence) and i < len(rec_boxes):
                bbox = rec_boxes[i]
            items.append(TextItem(text=_coerce_text(t), confidence=conf, bbox=bbox))
        return items

    return []


def extract_text_items(ocr_output: Any) -> List[TextItem]:
    if ocr_output is None:
        return []

    if isinstance(ocr_output, str):
        return [TextItem(text=ocr_output, confidence=None, bbox=None)]

    items: List[TextItem] = []

    if isinstance(ocr_output, dict):
        items.extend(_extract_items_from_predict_result(ocr_output))
        if items:
            return items

    if isinstance(ocr_output, Sequence) and not isinstance(ocr_output, (str, bytes)):
        for elem in ocr_output:
            if elem is None:
                continue

            if isinstance(elem, dict) or hasattr(elem, "res"):
                items.extend(_extract_items_from_predict_result(elem))
                continue

            if isinstance(elem, Sequence) and not isinstance(elem, (str, bytes)):
                if elem and isinstance(elem[0], Sequence) and not isinstance(elem[0], (str, bytes)):
                    for line in elem:
                        if not (isinstance(line, Sequence) and len(line) >= 2):
                            continue
                        bbox = line[0]
                        payload = line[1]
                        if isinstance(payload, Sequence) and len(payload) >= 2:
                            text = _coerce_text(payload[0])
                            conf = _safe_float(payload[1])
                            items.append(TextItem(text=text, confidence=conf, bbox=bbox))
                    continue

                if len(elem) >= 2 and isinstance(elem[1], Sequence):
                    payload = elem[1]
                    if len(payload) >= 2:
                        items.append(
                            TextItem(
                                text=_coerce_text(payload[0]),
                                confidence=_safe_float(payload[1]),
                                bbox=elem[0],
                            )
                        )
                    continue

            if isinstance(elem, str):
                items.append(TextItem(text=elem, confidence=None, bbox=None))

    return items


def _normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _correct_ocr_noise(text: str) -> str:
    if not text:
        return text

    def fix_token(tok: str) -> str:
        if not re.search(r"\d", tok):
            return tok
        tok = re.sub(r"[oO](?=[\d/\-.])", "0", tok)
        tok = re.sub(r"(?<=[\d/\-.])[oO]", "0", tok)
        tok = re.sub(r"[iIl](?=[\d/\-.])", "1", tok)
        tok = re.sub(r"(?<=[\d/\-.])[iIl]", "1", tok)
        return tok

    parts = re.split(r"(\s+)", text)
    fixed = "".join(fix_token(p) if not p.isspace() else p for p in parts)
    fixed = fixed.replace("—", "-").replace("–", "-")
    fixed = re.sub(r"[|]", "/", fixed)
    fixed = _normalize_whitespace(fixed)
    return fixed


def _keyword_weight(text: str) -> int:
    t = text.lower()
    score = 0
    for k, w in _DATE_KEYWORDS.items():
        if k in t:
            score = max(score, w)
    return score


def _sort_items_reading_order(items: List[TextItem]) -> List[TextItem]:
    def key(it: TextItem) -> Tuple[int, int]:
        b = it.bbox
        if b is None:
            return (10**9, 10**9)
        try:
            if isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b):
                x1, y1, x2, y2 = b
                return (int(y1), int(x1))
            if isinstance(b, (list, tuple)) and len(b) >= 2:
                xs = [p[0] for p in b if isinstance(p, (list, tuple)) and len(p) >= 2]
                ys = [p[1] for p in b if isinstance(p, (list, tuple)) and len(p) >= 2]
                if xs and ys:
                    return (int(min(ys)), int(min(xs)))
        except Exception:
            return (10**9, 10**9)
        return (10**9, 10**9)

    if any(it.bbox is not None for it in items):
        return sorted(items, key=key)
    return list(items)


def _merge_label_value_lines(items: List[TextItem]) -> List[TextItem]:
    if not items:
        return items

    merged: List[TextItem] = []
    i = 0
    while i < len(items):
        cur = items[i]
        cur_text = _normalize_whitespace(cur.text)
        cur_kw = _keyword_weight(cur_text)
        has_date = bool(_PRE_NUMERIC_DATE_RE.search(cur_text) or _PRE_MONTH_DD_YYYY_RE.search(cur_text) or _PRE_DD_MONTH_YYYY_RE.search(cur_text))
        if (
            i + 1 < len(items)
            and cur_kw > 0
            and not has_date
            and re.search(r"[:\-]\s*$", cur_text)
        ):
            nxt = items[i + 1]
            joined_text = _normalize_whitespace(f"{cur_text} {nxt.text}")
            confs = [c for c in [cur.confidence, nxt.confidence] if c is not None]
            conf = sum(confs) / len(confs) if confs else None
            bbox = cur.bbox if cur.bbox is not None else nxt.bbox
            merged.append(TextItem(text=joined_text, confidence=conf, bbox=bbox))
            i += 2
            continue

        merged.append(cur)
        i += 1

    return merged


def _pivot_two_digit_year(two_digit: int, pivot: int = 69) -> int:
    if two_digit <= pivot:
        return 2000 + two_digit
    return 1900 + two_digit


def _try_build_date(y: int, m: int, d: int) -> Tuple[Optional[_dt.date], Optional[str]]:
    try:
        return _dt.date(y, m, d), None
    except ValueError as e:
        return None, str(e)


def _parse_numeric_date(a: int, b: int, c: int, *, day_first: Optional[bool], allow_two_digit_year: bool) -> Tuple[Optional[_dt.date], bool, Optional[str]]:
    y = None
    m = None
    d = None

    ambiguous = False

    if a >= 1000:
        y = a
        m = b
        d = c
    elif c >= 1000:
        y = c
        if a > 12 and b <= 12:
            d, m = a, b
        elif b > 12 and a <= 12:
            m, d = a, b
        elif a <= 12 and b <= 12:
            ambiguous = True
            if day_first is None:
                return None, True, "Ambiguous numeric date order (DD/MM vs MM/DD)"
            if day_first:
                d, m = a, b
            else:
                m, d = a, b
        else:
            return None, False, "Invalid month/day values"
    else:
        if not allow_two_digit_year:
            return None, False, "Two-digit year not allowed"
        y = _pivot_two_digit_year(c)
        if a > 12 and b <= 12:
            d, m = a, b
        elif b > 12 and a <= 12:
            m, d = a, b
        elif a <= 12 and b <= 12:
            ambiguous = True
            if day_first is None:
                return None, True, "Ambiguous numeric date order (DD/MM vs MM/DD)"
            if day_first:
                d, m = a, b
            else:
                m, d = a, b
        else:
            return None, False, "Invalid month/day values"

    dt, err = _try_build_date(y, m, d)
    if not dt:
        return None, ambiguous, err
    return dt, ambiguous, None


def _parse_month_name_date(month_name: str, day: int, year: int, *, allow_two_digit_year: bool) -> Tuple[Optional[_dt.date], Optional[str]]:
    mn = _MONTHS.get(month_name.lower())
    if not mn:
        return None, "Unknown month name"

    if year < 100:
        if not allow_two_digit_year:
            return None, "Two-digit year not allowed"
        year = _pivot_two_digit_year(year)

    dt, err = _try_build_date(year, mn, day)
    if not dt:
        return None, err
    return dt, None


def _extract_candidates_from_text(item: TextItem) -> List[DateCandidate]:
    raw = _normalize_whitespace(item.text)
    if not raw:
        return []

    corrected = _correct_ocr_noise(raw)
    kw = _keyword_weight(corrected)

    conf = item.confidence if item.confidence is not None else 0.0

    cands: List[DateCandidate] = []

    for m in _PRE_NUMERIC_DATE_RE.finditer(corrected):
        original = m.group(0)
        cands.append(
            DateCandidate(
                original_text=original,
                context_text=corrected,
                confidence=float(conf),
                keyword_score=kw,
            )
        )

    for m in _PRE_MONTH_DD_YYYY_RE.finditer(corrected):
        original = m.group(0)
        cands.append(
            DateCandidate(
                original_text=original,
                context_text=corrected,
                confidence=float(conf),
                keyword_score=kw,
            )
        )

    for m in _PRE_DD_MONTH_YYYY_RE.finditer(corrected):
        original = m.group(0)
        cands.append(
            DateCandidate(
                original_text=original,
                context_text=corrected,
                confidence=float(conf),
                keyword_score=kw,
            )
        )

    return cands


def _infer_day_first(candidates: List[DateCandidate]) -> Optional[bool]:
    ddmm = 0
    mmdd = 0

    for c in candidates:
        m = _PRE_NUMERIC_DATE_RE.search(_correct_ocr_noise(c.original_text))
        if not m:
            continue
        a = int(m.group("a"))
        b = int(m.group("b"))
        cval = int(m.group("c"))
        if a >= 1000 or cval < 1000:
            continue
        if cval >= 1000:
            if a > 12 and b <= 12:
                ddmm += 1
            elif b > 12 and a <= 12:
                mmdd += 1

    if ddmm == 0 and mmdd == 0:
        return None
    return ddmm >= mmdd


def _normalize_candidate(
    cand: DateCandidate,
    *,
    day_first: Optional[bool],
    allow_two_digit_year: bool,
    min_year: int,
    max_year: int,
) -> DateCandidate:
    txt = _correct_ocr_noise(cand.original_text)

    m = _PRE_NUMERIC_DATE_RE.fullmatch(_normalize_whitespace(txt))
    if m:
        a = int(m.group("a"))
        b = int(m.group("b"))
        cval = int(m.group("c"))
        dt, ambiguous, err = _parse_numeric_date(a, b, cval, day_first=day_first, allow_two_digit_year=allow_two_digit_year)
        if err:
            return dataclasses.replace(cand, normalized=None, parse_error=err, ambiguous=ambiguous)
        if not (min_year <= dt.year <= max_year):
            return dataclasses.replace(cand, normalized=None, parse_error="Year out of allowed range", ambiguous=ambiguous)
        return dataclasses.replace(cand, normalized=dt.isoformat(), parse_error=None, ambiguous=ambiguous)

    m = _PRE_MONTH_DD_YYYY_RE.fullmatch(_normalize_whitespace(txt))
    if m:
        month = m.group("month")
        day = int(m.group("day"))
        year = int(m.group("year"))
        dt, err = _parse_month_name_date(month, day, year, allow_two_digit_year=allow_two_digit_year)
        if err:
            return dataclasses.replace(cand, normalized=None, parse_error=err)
        if not (min_year <= dt.year <= max_year):
            return dataclasses.replace(cand, normalized=None, parse_error="Year out of allowed range")
        return dataclasses.replace(cand, normalized=dt.isoformat(), parse_error=None)

    m = _PRE_DD_MONTH_YYYY_RE.fullmatch(_normalize_whitespace(txt))
    if m:
        day = int(m.group("day"))
        month = m.group("month")
        year = int(m.group("year"))
        dt, err = _parse_month_name_date(month, day, year, allow_two_digit_year=allow_two_digit_year)
        if err:
            return dataclasses.replace(cand, normalized=None, parse_error=err)
        if not (min_year <= dt.year <= max_year):
            return dataclasses.replace(cand, normalized=None, parse_error="Year out of allowed range")
        return dataclasses.replace(cand, normalized=dt.isoformat(), parse_error=None)

    return dataclasses.replace(cand, normalized=None, parse_error="Unrecognized date format")


def _regex_and_calendar_valid(iso_date: str) -> Tuple[bool, Optional[str]]:
    m = _ISO_STRICT_RE.fullmatch(iso_date)
    if not m:
        return False, "Normalized date does not match strict ISO pattern"

    y = int(m.group("year"))
    mo = int(m.group("month"))
    d = int(m.group("day"))

    dt, err = _try_build_date(y, mo, d)
    if not dt:
        return False, err

    return True, None


def _logical_validate(
    iso_date: str,
    *,
    no_future: bool,
    reference_date: Optional[_dt.date],
) -> Tuple[bool, Optional[str]]:
    y, m, d = map(int, iso_date.split("-"))
    dt, err = _try_build_date(y, m, d)
    if not dt:
        return False, err

    today = reference_date or _dt.date.today()

    if no_future and dt > today:
        return False, "Date is in the future"

    return True, None


def validate_dates_from_ocr(
    ocr_output: Any,
    *,
    document_type: Optional[str] = None,
    no_future: bool = False,
    min_year: int = 1900,
    max_year: int = 2100,
    allow_two_digit_year: bool = False,
    day_first: Optional[bool] = None,
    reference_date: Optional[_dt.date] = None,
) -> Dict[str, Any]:
    items = extract_text_items(ocr_output)
    items = _sort_items_reading_order(items)
    items = _merge_label_value_lines(items)

    logger.debug("Extracted %d OCR text items", len(items))

    candidates: List[DateCandidate] = []
    for it in items:
        candidates.extend(_extract_candidates_from_text(it))

    if not candidates:
        return {
            "extracted_date": None,
            "original_text": None,
            "confidence": 0.0,
            "regex_valid": False,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": "No date found",
        }

    inferred_day_first = _infer_day_first(candidates)
    effective_day_first = day_first if day_first is not None else inferred_day_first

    normalized: List[DateCandidate] = []
    for c in candidates:
        normalized.append(
            _normalize_candidate(
                c,
                day_first=effective_day_first,
                allow_two_digit_year=allow_two_digit_year,
                min_year=min_year,
                max_year=max_year,
            )
        )

    def score(c: DateCandidate) -> Tuple[int, float, int]:
        ok = 1 if c.normalized else 0
        amb = 0 if c.ambiguous else 1
        return (ok * 100 + c.keyword_score * 10 + amb, c.confidence, len(c.original_text))

    best = max(normalized, key=score)

    if not best.normalized:
        return {
            "extracted_date": None,
            "original_text": best.original_text,
            "confidence": float(best.confidence),
            "regex_valid": False,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": best.parse_error or "Failed to parse date",
        }

    regex_valid, regex_err = _regex_and_calendar_valid(best.normalized)
    if not regex_valid:
        return {
            "extracted_date": best.normalized,
            "original_text": best.original_text,
            "confidence": float(best.confidence),
            "regex_valid": False,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": regex_err or "Regex validation failed",
        }

    logical_valid, logical_err = _logical_validate(
        best.normalized,
        no_future=no_future,
        reference_date=reference_date,
    )

    if not logical_valid:
        return {
            "extracted_date": best.normalized,
            "original_text": best.original_text,
            "confidence": float(best.confidence),
            "regex_valid": True,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": logical_err or "Logical validation failed",
        }

    _ = document_type

    return {
        "extracted_date": best.normalized,
        "original_text": best.original_text,
        "confidence": float(best.confidence),
        "regex_valid": True,
        "logical_valid": True,
        "final_status": "VALID",
    }


def extract_all_dates_from_ocr(
    ocr_output: Any,
    *,
    min_year: int = 1900,
    max_year: int = 2100,
    allow_two_digit_year: bool = False,
    day_first: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    items = extract_text_items(ocr_output)
    items = _sort_items_reading_order(items)
    items = _merge_label_value_lines(items)

    candidates: List[DateCandidate] = []
    for it in items:
        candidates.extend(_extract_candidates_from_text(it))

    inferred_day_first = _infer_day_first(candidates)
    effective_day_first = day_first if day_first is not None else inferred_day_first

    out: List[Dict[str, Any]] = []
    for c in candidates:
        n = _normalize_candidate(
            c,
            day_first=effective_day_first,
            allow_two_digit_year=allow_two_digit_year,
            min_year=min_year,
            max_year=max_year,
        )
        out.append(
            {
                "extracted_date": n.normalized,
                "original_text": n.original_text,
                "confidence": float(n.confidence),
                "keyword_score": int(n.keyword_score),
                "ambiguous": bool(n.ambiguous),
                "parse_error": n.parse_error,
                "context_text": n.context_text,
            }
        )

    return out


def validate_invoice_dates_from_ocr(
    ocr_output: Any,
    *,
    min_year: int = 1900,
    max_year: int = 2100,
    allow_two_digit_year: bool = False,
    day_first: Optional[bool] = None,
    invoice_date_no_future: bool = True,
    reference_date: Optional[_dt.date] = None,
) -> Dict[str, Any]:
    items = extract_text_items(ocr_output)
    items = _sort_items_reading_order(items)
    items = _merge_label_value_lines(items)

    candidates: List[DateCandidate] = []
    for it in items:
        candidates.extend(_extract_candidates_from_text(it))

    if not candidates:
        return {
            "invoice_date": None,
            "due_date": None,
            "regex_valid": False,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": "No date found",
        }

    inferred_day_first = _infer_day_first(candidates)
    effective_day_first = day_first if day_first is not None else inferred_day_first

    normalized: List[DateCandidate] = []
    for c in candidates:
        normalized.append(
            _normalize_candidate(
                c,
                day_first=effective_day_first,
                allow_two_digit_year=allow_two_digit_year,
                min_year=min_year,
                max_year=max_year,
            )
        )

    def label_of(ctx: str) -> Optional[str]:
        t = ctx.lower()
        if "due date" in t or "payment due" in t:
            return "due_date"
        if "invoice date" in t:
            return "invoice_date"
        if "issue date" in t or "date of issue" in t or "issued" in t:
            return "invoice_date"
        return None

    labeled: Dict[str, List[DateCandidate]] = {"invoice_date": [], "due_date": []}
    for c in normalized:
        if not c.normalized:
            continue
        lab = label_of(c.context_text)
        if lab:
            labeled[lab].append(c)

    def best_of(pool: List[DateCandidate]) -> Optional[DateCandidate]:
        if not pool:
            return None

        def sc(c: DateCandidate) -> Tuple[int, float, int]:
            amb = 0 if c.ambiguous else 1
            return (c.keyword_score * 10 + amb, c.confidence, len(c.original_text))

        return max(pool, key=sc)

    inv = best_of(labeled["invoice_date"]) or best_of([c for c in normalized if c.normalized])
    due = best_of(labeled["due_date"])

    if not inv:
        return {
            "invoice_date": None,
            "due_date": None,
            "regex_valid": False,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": "Failed to parse any date",
        }

    inv_regex, inv_re_err = _regex_and_calendar_valid(inv.normalized)
    if not inv_regex:
        return {
            "invoice_date": inv.normalized,
            "due_date": due.normalized if due else None,
            "regex_valid": False,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": inv_re_err or "Invoice date regex validation failed",
        }

    inv_log, inv_log_err = _logical_validate(
        inv.normalized,
        no_future=invoice_date_no_future,
        reference_date=reference_date,
    )
    if not inv_log:
        return {
            "invoice_date": inv.normalized,
            "due_date": due.normalized if due else None,
            "regex_valid": True,
            "logical_valid": False,
            "final_status": "INVALID",
            "error_reason": inv_log_err or "Invoice date logical validation failed",
        }

    if due and due.normalized:
        due_regex, due_re_err = _regex_and_calendar_valid(due.normalized)
        if not due_regex:
            return {
                "invoice_date": inv.normalized,
                "due_date": due.normalized,
                "regex_valid": False,
                "logical_valid": False,
                "final_status": "INVALID",
                "error_reason": due_re_err or "Due date regex validation failed",
            }

        due_log, due_log_err = _logical_validate(
            due.normalized,
            no_future=False,
            reference_date=reference_date,
        )
        if not due_log:
            return {
                "invoice_date": inv.normalized,
                "due_date": due.normalized,
                "regex_valid": True,
                "logical_valid": False,
                "final_status": "INVALID",
                "error_reason": due_log_err or "Due date logical validation failed",
            }

        inv_dt = _dt.date.fromisoformat(inv.normalized)
        due_dt = _dt.date.fromisoformat(due.normalized)
        if inv_dt > due_dt:
            return {
                "invoice_date": inv.normalized,
                "due_date": due.normalized,
                "regex_valid": True,
                "logical_valid": False,
                "final_status": "INVALID",
                "error_reason": "Cross-date consistency failed: invoice/issue date is after due date",
            }

    return {
        "invoice_date": inv.normalized,
        "invoice_date_original_text": inv.original_text,
        "invoice_date_confidence": float(inv.confidence),
        "due_date": due.normalized if due else None,
        "due_date_original_text": due.original_text if due else None,
        "due_date_confidence": float(due.confidence) if due else 0.0,
        "regex_valid": True,
        "logical_valid": True,
        "final_status": "VALID",
    }

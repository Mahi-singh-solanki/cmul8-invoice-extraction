
import re
from difflib import SequenceMatcher
from typing import Any


# Keep aliases specific. Generic labels are intentionally excluded
# where they are likely to produce unrelated matches.

FIELD_LABELS = {
    "Invoice_number": [
        "INVOICE NUMBER",
        "INVOICE NO",
        "INVOICE NO.",
        "INVOICE #",
        "INV NO",
        "INV NUMBER",
        "INVOICE",
    ],

    "Invoice_date": [
        "INVOICE DATE",
        "DATE OF INVOICE",
        "INV DATE",
        "INVOICE DAT",
    ],

    "due_date": [
        "PAYMENT DUE DATE",
        "PAYMENT DUE",
        "DUE DATE",
        "DATE DUE",
    ],

    "Purchase_order": [
        "PURCHASE ORDER NUMBER",
        "PURCHASE ORDER NO",
        "PURCHASE ORDER",
        "PURCHASE ORDER #",
        "YOUR ORDER NUMBER",
        "CUSTOMER PO NUMBER",
        "CUSTOMER PO",
        "PO NUMBER",
        "PO NO",
        "PO #",
        "YOUR PO NUMBER",
        "AGENCY PO",
    ],

    "total_amount": [
        "TOTAL INVOICE AMOUNT",
        "GOODS TOTAL",
        "TOLA",  # OCR confusion for TOTAL
        "TOTAT",  # OCR confusion for TOTAL
        "TOTAL INVOICE",
        "INVOICE TOTAL",
        "INVOICE AMOUNT",
        "TOTAL AMOUNT THIS INVOICE",
        "TOTAL BILLING",
        "NET TOTAL",
        "TOTAL CHARGES",
        "TOTAL COST",
        "TOTAL AMOUNT",
        "PAY THIS AMOUNT",
        "PLEASE PAY THIS AMOUNT",
        "PLEASE REMIT THIS AMOUNT",
    ],

    "amount_due": [
        "TOTAL AMOUNT DUE",
        "TOTAL AMOUNT DUE UPON RECEIPT",
        "TOTAL BALANCE DUE",
        "TOTAL DUE",
        "AMOUNT DUE",
        "AMT DUE",
        "NET DUE",
        "BALANCE DUE",
        "TOTAL COSTS DUE",
        "TOTAL PRICE NOW DUE FOR PAYMENT",
    ],

    "total_tax_amount": [
        "TOTAL TAX AMOUNT",
        "TOTAL TAX",
        "TAX TOTAL",
        "SALES TAX",
        "SALE TAX",
        "TOTAL TAXES",
    ],
}


# ---------------------------------------------------------
# Text normalization
# ---------------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(text).upper(),
    )


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(
        None,
        normalize_text(a),
        normalize_text(b),
    ).ratio()


def combine_boxes(items: list[dict]) -> list[int]:
    return [
        min(item["box"][0] for item in items),
        min(item["box"][1] for item in items),
        max(item["box"][2] for item in items),
        max(item["box"][3] for item in items),
    ]


# ---------------------------------------------------------
# Convert OCR output into a unified region structure
# ---------------------------------------------------------

def flatten_regions(
    ocr_data: dict,
) -> list[dict[str, Any]]:

    regions = []

    for page_data in ocr_data.get("pages", []):

        page_number = page_data.get("page", 1)

        for region in page_data.get("regions", []):

            text = str(region.get("text", "")).strip()
            box = region.get("box")

            if not text or not box or len(box) != 4:
                continue

            regions.append({
                "text": text,
                "box": [int(value) for value in box],
                "confidence": float(
                    region.get("confidence", 0)
                ),
                "page": page_number,
                "words": region.get("words", []),
            })

    return regions


# ---------------------------------------------------------
# Label detection
# ---------------------------------------------------------


def match_label_in_text(
    text: str,
    labels: list[str],
    threshold: float = 0.88,
):
    tokens = re.findall(r"[A-Z0-9#]+", text.upper())

    if not tokens:
        return None

    best_match = None

    for label in labels:
        target_tokens = re.findall(
            r"[A-Z0-9#]+",
            label.upper(),
        )

        if not target_tokens:
            continue

        count = len(target_tokens)

        # Never match a two-word label using just one word.
        for start in range(len(tokens) - count + 1):
            window = tokens[start:start + count]
            candidate_text = " ".join(window)

            score = similarity(candidate_text, label)

            if score < threshold:
                continue

            if (
                best_match is None
                or score > best_match["score"]
                or (
                    score == best_match["score"]
                    and len(normalize_text(label))
                    > len(normalize_text(best_match["label"]))
                )
            ):
                best_match = {
                    "label": label,
                    "score": score,
                    "start": start,
                    "end": start + count,
                    "tokens": tokens,
                }

    return best_match

def is_postal_box_context(text: str) -> bool:
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())

    # Handles P.O. BOX, P.O. B0X, and P.O. 8OX.
    return bool(re.search(r"PO[B8][O0]X", compact))


def find_label_matches(
    regions: list[dict],
) -> list[dict]:
    matches = []

    for region in regions:
        region_text = region["text"]

        for field_name, labels in FIELD_LABELS.items():
            # A postal P.O. Box is an address, not a purchase-order label.
            if (
                field_name == "Purchase_order"
                and is_postal_box_context(region_text)
            ):
                continue

            match = match_label_in_text(region_text, labels)

            if not match:
                continue

            # Generic INVOICE is a label only when an identifier follows it.
            # Do not treat INVOICE DATE / INVOICE COPY / headings as numbers.
            if field_name == "Invoice_number" and match["label"] == "INVOICE":
                raw_invoice = re.search(r"\bINVOICE\b", region_text, re.IGNORECASE)
                if not raw_invoice:
                    continue
                suffix = region_text[raw_invoice.end():]
                if re.match(r"\s*(?:DATE|COPY|TOTAL|AMOUNT|NUM(?:BER)?|NO\.?)", suffix, re.IGNORECASE):
                    continue
                if not re.search(r"\d", suffix):
                    continue

            # A bare TOTAL alias must be an isolated label. Otherwise it
            # incorrectly matches headings such as TOTAL GROSS WT/QUANTITY.
            if (
                field_name == "total_amount"
                and match["label"] == "TOTAL"
                and re.sub(r"[^A-Z0-9]", "", region_text.upper()) != "TOTAL"
            ):
                continue

            if (
                field_name == "total_amount"
                and match["label"] in {
                "TOTAL AMOUNT",
                "TOTAL",
                }
                and re.search(
                r"\bDUE\b",
                region_text[region_text.upper().find(match["label"]):],
                re.IGNORECASE,
                )
                ):
                continue

            matches.append({
                "field": field_name,
                "label": match["label"],
                "label_score": match["score"],
                "region": region,
                "box": region["box"],
                "page": region["page"],
                "matched_tokens": match["tokens"][
                    match["start"]:match["end"]
                ],
                "all_tokens": match["tokens"],
                "end_token": match["end"],
            })

    # Keep the strongest match when overlapping aliases
    # identify the same field in the same region.
    matches.sort(
        key=lambda item: (
            item["page"],
            item["region"]["box"][1],
            -item["label_score"],
            -len(normalize_text(item["label"])),
        )
    )

    selected = []
    occupied = set()

    for match in matches:
        key = (
            match["page"],
            tuple(match["box"]),
            match["field"],
        )

        if key in occupied:
            continue

        occupied.add(key)
        selected.append(match)

    return selected


# ---------------------------------------------------------
# Field-specific validation
# ---------------------------------------------------------

DATE_PATTERN = re.compile(
    r"^(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|"
    r"\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|"
    r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
    r"[A-Z]*\.?\s*\d{1,2}(?:,)?\s*[/,-]?\s*\d{2,4}"
    r"|"
    r"\d{1,2}\s+"
    r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
    r"[A-Z]*\.?\s+\d{2,4}"
    r")$",
    re.IGNORECASE,
)



MONEY_PATTERN = re.compile(
    r"(?<![A-Z0-9])"
    r"\$?\s*"
    r"\(?-?\d[\d,.:]*\d\)?"
    r"(?:CR|DR|T)?"
    r"(?![A-Z0-9])",
    re.IGNORECASE,
)


def extract_money_value(text: str) -> str | None:
    # Do not extract fragments from a date such as 5/08/89.
    compact = text.strip()
    if re.fullmatch(r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", compact):
        return None

    # OCR often splits thousands separators: "3, 722.27". Rejoin only
    # whitespace adjacent to numeric separators before applying the regex.
    text = re.sub(r"(?<=\d)\s+(?=[,.:])|(?<=[,.:])\s+(?=\d)", "", text)
    match = MONEY_PATTERN.search(text)

    if not match:
        return None

    value = match.group().strip()
    value = re.sub(r"(?:CR|DR|T)$", "", value, flags=re.IGNORECASE)
    value = value.replace("$", "").replace(" ", "")
    value = value.strip("()")

    # Identify the decimal separator using the final two digits.
    if any(separator in value for separator in (".", ",", ":")):
        decimal_pos = max(
            value.rfind("."),
            value.rfind(","),
            value.rfind(":"),
        )
        integer_part = value[:decimal_pos]
        decimal_part = value[decimal_pos + 1:]

        if len(decimal_part) == 2:
            integer_part = re.sub(r"[,.]", "", integer_part)
            return f"{integer_part}.{decimal_part}"

    elif value.count(".") > 1 or value.count(",") > 1:
        separator = "." if "." in value else ","
        integer_part, decimal_part = value.rsplit(separator, 1)

        if len(decimal_part) == 2:
            integer_part = integer_part.replace(".", "").replace(",", "")
            return f"{integer_part}.{decimal_part}"

    elif "." in value or "," in value:
        separator = "." if "." in value else ","
        integer_part, decimal_part = value.rsplit(separator, 1)

        if len(decimal_part) == 2:
            integer_part = integer_part.replace(".", "").replace(",", "")
            return f"{integer_part}.{decimal_part}"

    return value



def is_valid_candidate(
    field_name: str,
    text: str,
) -> bool:

    text = text.strip()

    if not text:
        return False

    upper = text.upper()

    if field_name in ("Invoice_date", "due_date"):
        return bool(
            DATE_PATTERN.fullmatch(
                upper.replace("  ", " ")
            )
        )

    if field_name in (
        "total_amount",
        "amount_due",
        "total_tax_amount",
    ):
        # Reject payment terms and non-monetary text.
        if re.search(
            r"\bNET\s*\d+\b|\bDAYS?\b|\bTERMS?\b",
            upper,
        ):
            return False

        return extract_money_value(text) is not None

    
    if field_name == "Purchase_order":

        upper = text.upper().strip()

        # Reject dates.
        if re.fullmatch(
            r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
            upper,
        ):
                return False

        return clean_purchase_order_candidate(upper) is not None

    if field_name == "Invoice_number":

        cleaned = re.sub(
            r"[^A-Z0-9]",
            "",
            upper,
        )

        return (
            2 <= len(cleaned) <= 30
            and bool(re.search(r"\d", cleaned))
        )

    return False



def clean_purchase_order_candidate(text: str) -> str | None:
    text = text.upper().strip()

    # Remove common PO prefixes.
    text = re.sub(
        r"^(?:P\.?\s*O\.?\s*(?:NO\.?|NUMBER|#)?|"
        r"PURCHASE\s+ORDER\s*(?:NO\.?|NUMBER|#)?|"
        r"NO\.?)\s*[:#-]?\s*",
        "",
        text,
    )

    # Remove common trailing OCR contamination.
    text = re.sub(
        r"\s+(?:AM[O0]UNT|ACCOUNT|NUMBER|DATE|TOTAL)$",
        "",
        text,
    )

    text = text.strip(" :#-")

    if not text:
        return None

    # Reject obvious address and descriptive words.
    forbidden_words = {
        "BOX", "B0X", "SOX", "ADDRESS", "STREET",
        "AVENUE", "ROAD", "PARK", "SUITE", "FLOOR",
        "CITY", "STATE", "COUNTRY", "ZIP", "POSTAL",
        "LIMASSOL", "CANOGA", "PHILA",
        "CONTAINER", "SHIPMENT", "SEAL",
    }

    tokens = re.findall(r"[A-Z0-9]+", text)

    if any(token in forbidden_words for token in tokens):
        return None

    # Reject long descriptive phrases.
    if len(tokens) > 3:
        return None

    # Allow structured identifiers such as RDL/05333/A.
    # Do not allow ordinary descriptive phrases such as "3305 LIMASSOL".
    segmented_identifier = bool(
        re.fullmatch(r"[A-Z0-9]+(?:[/-][A-Z0-9]+)+", text)
        and re.search(r"\d", text)
    )

    if not segmented_identifier and any(
        token.isalpha() and len(token) > 2
        for token in tokens
    ):
        return None

    cleaned = re.sub(r"[^A-Z0-9]", "", text)

    if not (2 <= len(cleaned) <= 30):
        return None

    if not re.search(r"\d", cleaned):
        return None

    return text

# ---------------------------------------------------------
# Extract text remaining after a label in the same region
# ---------------------------------------------------------



def get_inline_value(label_match: dict) -> str | None:

    text = label_match["region"]["text"]

    tokens = label_match["all_tokens"]
    end_token = label_match["end_token"]

    remaining = tokens[end_token:]

    if not remaining:
        return None

    value = " ".join(remaining).strip(" :#-")

    field_name = label_match["field"]

    if field_name in ("Invoice_date", "due_date"):
        value = normalize_ocr_date(value)

        if is_valid_candidate(field_name, value):
            return value

        return None

    if field_name == "Invoice_number":
        if label_match["label"] == "INVOICE":
            raw = label_match["region"]["text"]
            raw_match = re.search(
                r"\bINVOICE\b\s*[:#-]?\s*([A-Z0-9]+(?:[-/][A-Z0-9]+)*)",
                raw,
                re.IGNORECASE,
            )
            if raw_match and re.search(r"\d", raw_match.group(1)):
                return raw_match.group(1).upper()

        identifier = extract_identifier_from_mixed_text(value)

        if identifier:
            return identifier

    if field_name == "Purchase_order":
        return clean_purchase_order_candidate(value)

    return value or None


# ---------------------------------------------------------
# Spatial association
# ---------------------------------------------------------

def vertical_overlap_ratio(
    box_a: list[int],
    box_b: list[int],
) -> float:

    overlap = max(
        0,
        min(box_a[3], box_b[3])
        - max(box_a[1], box_b[1]),
    )

    height_a = max(1, box_a[3] - box_a[1])
    height_b = max(1, box_b[3] - box_b[1])

    return overlap / min(height_a, height_b)


def horizontal_overlap_ratio(
    box_a: list[int],
    box_b: list[int],
) -> float:

    overlap = max(
        0,
        min(box_a[2], box_b[2])
        - max(box_a[0], box_b[0]),
    )

    width_a = max(1, box_a[2] - box_a[0])
    width_b = max(1, box_b[2] - box_b[0])

    return overlap / min(width_a, width_b)


def spatial_candidates(
    label_match: dict,
    regions: list[dict],
) -> list[dict]:

    label_box = label_match["box"]
    label_page = label_match["page"]

    candidates = []

    label_height = max(
        1,
        label_box[3] - label_box[1],
    )

    for region in regions:

        if region["page"] != label_page:
            continue

        if region is label_match["region"]:
            continue

        text = region["text"].strip()

        if not text:
            continue

        box = region["box"]

        vertical_overlap = vertical_overlap_ratio(
            label_box,
            box,
        )

        horizontal_overlap = horizontal_overlap_ratio(
            label_box,
            box,
        )

        horizontal_gap = box[0] - label_box[2]

        vertical_gap = box[1] - label_box[3]

        # Candidate on the same visual row, to the right.
        monetary_field = label_match["field"] in (
            "total_amount",
            "amount_due",
            "total_tax_amount",
        )

        # Some invoices place the amount far to the right of a long label.
        # Keep the normal limit for other fields; widen only monetary rows.
        max_right_gap = (
            max(1200, label_height * 20)
            if monetary_field
            else max(250, label_height * 6)
        )

        same_row = (
            horizontal_gap >= -10
            and horizontal_gap <= max_right_gap
            and vertical_overlap >= 0.35
        )

        center_x_distance = abs(
            (box[0] + box[2]) / 2
            - (label_box[0] + label_box[2]) / 2
        )

        # Some forms place the amount below the label in the same column.
        max_below_gap = (
            label_height * 10
            if monetary_field
            else label_height * 3.0
        )

        below = (
            0 <= vertical_gap <= max_below_gap
            and (
                horizontal_overlap >= 0.15
                or center_x_distance <= (150 if monetary_field else 250)
            )
        )

        if not same_row and not below:
            continue

        if same_row:
            distance = max(0, horizontal_gap)
            direction = "right"
        else:
            distance = max(0, vertical_gap)
            direction = "below"

        candidates.append({
            "region": region,
            "direction": direction,
            "distance": distance,
            "vertical_overlap": vertical_overlap,
            "horizontal_overlap": horizontal_overlap,
        })

    return candidates

def normalize_ocr_date(text: str) -> str:
    """
    Normalize OCR dates where separators were lost.
    Example: 01 31 82 -> 01/31/82
    """
    text = text.strip()

    month_compact = re.fullmatch(
        r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s*(\d{1,2})[/,-](\d{2,4})",
        text,
        re.IGNORECASE,
    )
    if month_compact:
        return f"{month_compact.group(1).upper()} {month_compact.group(2)}/{month_compact.group(3)}"

    match = re.fullmatch(
        r"(\d{1,2})\s+(\d{1,2})\s+(\d{2,4})",
        text,
    )

    if match:
        return (
            f"{match.group(1)}/"
            f"{match.group(2)}/"
            f"{match.group(3)}"
        )

    return text



def extract_identifier_from_mixed_text(text: str) -> str | None:
    """
    Extract an invoice identifier when OCR combines a date
    and invoice number in the same region.

    Example:
        01/25/93 00054758 -> 00054758
    """

    text = text.strip()

    date_pattern = re.compile(
        r"^\s*"
        r"(?:"
        r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|"
        r"\d{4}[/-]\d{1,2}[/-]\d{1,2}"
        r")"
        r"\s+"
        r"(.+?)"
        r"\s*$"
    )

    match = date_pattern.fullmatch(text)

    if not match:
        return None

    identifier = match.group(1).strip(" :#-")

    if is_valid_candidate("Invoice_number", identifier):
        return identifier

    return None

def get_candidate_text(
    region: dict,
    field_name: str,
) -> str | None:

    text = region["text"].strip()

    if field_name in (
        "total_amount",
        "amount_due",
        "total_tax_amount",
    ):
        return extract_money_value(text)

    if field_name in ("Invoice_date", "due_date"):

        date_pattern = re.compile(
            r"\b(?:"
            r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
            r"|"
            r"\d{4}[/-]\d{1,2}[/-]\d{1,2}"
            r"|"
            r"\d{1,2}\s+\d{1,2}\s+\d{2,4}"
            r"|"
            r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
            r"[A-Z]*\.?\s*\d{1,2}[/,-]?\s*\d{2,4}"
            r"|"
            r"\d{1,2}\s+"
            r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
            r"[A-Z]*\.?\s+\d{2,4}"
            r")\b",
            re.IGNORECASE,
        )

        match = date_pattern.search(text)

        if match:
            value = normalize_ocr_date(match.group().strip())

            if is_valid_candidate(field_name, value):
                return value

        return None

    if field_name == "Purchase_order":

        return clean_purchase_order_candidate(text)

    if field_name == "Invoice_number":

        cleaned = text.strip(" :#-")

        if len(cleaned.split()) > 3:
            return None

        identifier = extract_identifier_from_mixed_text(cleaned)

        if identifier:
            return identifier

        if is_valid_candidate(field_name, cleaned):
            return cleaned


# ---------------------------------------------------------
# Candidate scoring and extraction
# ---------------------------------------------------------

def score_candidate(
    label_match: dict,
    candidate: dict,
) -> float:

    confidence = float(
        candidate["region"].get("confidence", 0)
    )

    distance = candidate["distance"]

    proximity_score = max(
        0,
        100 - distance / 12,
    )

    alignment_score = (
        candidate["vertical_overlap"] * 100
        if candidate["direction"] == "right"
        else candidate["horizontal_overlap"] * 100
    )

    label_score = label_match["label_score"] * 100

    return round(
        confidence * 0.30
        + proximity_score * 0.35
        + alignment_score * 0.20
        + label_score * 0.15,
        2,
    )


def extract_value_after_label(
    label_match: dict,
    regions: list[dict],
    field_name: str,
):

    # First check whether the label and value are in the
    # same OCR region.
    inline_value = get_inline_value(label_match)

    if inline_value and is_valid_candidate(
        field_name,
        inline_value,
    ):
        region = label_match["region"]

        return {
            "text": inline_value,
            "box": region["box"],
            "confidence": region["confidence"],
            "score": round(
                region["confidence"] * 0.7
                + label_match["label_score"] * 30,
                2,
            ),
        }

    candidates = spatial_candidates(
        label_match,
        regions,
    )

    # "PAY THIS AMOUNT" is often printed beside dates, addresses and
    # machine-readable number strings. Accept only a nearby amount row.
    if field_name == "total_amount" and label_match["label"] in {
        "PAY THIS AMOUNT", "PLEASE PAY THIS AMOUNT"
    }:
        candidates = [
            candidate for candidate in candidates
            if (
                (candidate["direction"] == "below" and candidate["distance"] <= 80)
                or (candidate["direction"] == "right" and candidate["distance"] <= 180)
            )
        ]

    if (
    field_name == "total_amount"
    and label_match["label"] == "TOTAL"
):
        candidates = [
        candidate
        for candidate in candidates
        if candidate["direction"] == "right"
    ]

    if (
        field_name == "total_amount"
        and label_match["label"] == "GOODS TOTAL"
    ):
        candidates = [
            candidate
            for candidate in candidates
            if candidate["direction"] == "right"
        ]

    # When a monetary label has a same-row value, prefer it over unrelated
    # amounts in nearby text below the label (e.g. discount instructions).
    if field_name in ("total_amount", "amount_due", "total_tax_amount"):
        valid_right_candidates = [
            candidate for candidate in candidates
            if candidate["direction"] == "right"
            and (candidate_value := get_candidate_text(candidate["region"], field_name))
            and is_valid_candidate(field_name, candidate_value)
        ]
        if valid_right_candidates:
            candidates = valid_right_candidates

    valid_candidates = []

    for candidate in candidates:

        region = candidate["region"]

        value = get_candidate_text(
            region,
            field_name,
        )

        if not value:
            continue

        if not is_valid_candidate(
            field_name,
            value,
        ):
            continue

        score = score_candidate(
            label_match,
            candidate,
        )

        valid_candidates.append({
            "text": value,
            "box": region["box"],
            "confidence": region["confidence"],
            "score": score,
            "direction": candidate["direction"],
        })

    if not valid_candidates:
        return None

    valid_candidates.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return valid_candidates[0]


# ---------------------------------------------------------
# Main extraction function
# ---------------------------------------------------------

def extract_fields(
    ocr_data: dict,
) -> dict[str, list[dict[str, Any]]]:

    regions = flatten_regions(ocr_data)

    label_matches = find_label_matches(regions)

    results = {
        field_name: []
        for field_name in FIELD_LABELS
    }

    for label_match in label_matches:

        field_name = label_match["field"]

        value = extract_value_after_label(
            label_match,
            regions,
            field_name,
        )

        if not value:
            continue

        region = label_match["region"]

        result = {
            "field": field_name,
            "detected_label": label_match["label"],
            "label_box": label_match["box"],
            "value": value["text"],
            "value_box": value["box"],
            "confidence": value["confidence"],
            "page": label_match["page"],
            "label_confidence": round(
                region["confidence"],
                2,
            ),
            "block_num": 0,
            "line_num": 0,
            "candidate_score": value["score"],
        }

        results[field_name].append(result)

    # Deduplicate identical candidates on the same page.
    for field_name, candidates in results.items():

        unique = {}

        for candidate in candidates:

            key = (
                candidate["page"],
                normalize_text(candidate["value"]),
            )

            existing = unique.get(key)

            if (
                existing is None
                or candidate["candidate_score"]
                > existing["candidate_score"]
            ):
                unique[key] = candidate

        results[field_name] = sorted(
            unique.values(),
            key=lambda item: item["candidate_score"],
            reverse=True,
        )

    return results


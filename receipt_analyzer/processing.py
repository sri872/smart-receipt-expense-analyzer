from __future__ import annotations

import io
import os
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
import pymupdf


MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 20
PDF_RENDER_SCALE = 2.0


def _decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("The image exceeds the 20 MB upload limit.")
    if not (image_bytes.startswith(b"\xff\xd8\xff") or image_bytes.startswith(b"\x89PNG\r\n\x1a\n")):
        raise ValueError("Upload a valid JPG or PNG image.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("The image dimensions are too large to process safely.")
            oriented = ImageOps.exif_transpose(source)
            image = cv2.cvtColor(
                np.asarray(oriented.convert("RGB")), cv2.COLOR_RGB2BGR
            )
    except ValueError:
        raise
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError("The image dimensions are too large to process safely.")
    return image


def assess_image_quality(image: np.ndarray) -> dict[str, float | bool]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return {
        "width": float(gray.shape[1]),
        "height": float(gray.shape[0]),
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def _order_ocr_results(results: list[Any]) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for result in results:
        if len(result) < 3 or not str(result[1]).strip():
            continue
        box = np.asarray(result[0], dtype=float)
        if box.ndim != 2 or box.shape[0] < 4:
            continue
        left = float(np.min(box[:, 0]))
        top = float(np.min(box[:, 1]))
        right = float(np.max(box[:, 0]))
        bottom = float(np.max(box[:, 1]))
        detections.append({
            "text": str(result[1]).strip(),
            "confidence": float(result[2]),
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
            "center_y": (top + bottom) / 2,
            "height": max(1.0, bottom - top),
        })
    if not detections:
        return []

    tolerance = max(8.0, float(np.median([item["height"] for item in detections])) * 0.55)
    rows: list[list[dict[str, Any]]] = []
    for item in sorted(detections, key=lambda value: (value["center_y"], value["left"])):
        matching_row = next(
            (
                row for row in rows
                if abs(
                    item["center_y"]
                    - sum(entry["center_y"] for entry in row) / len(row)
                ) <= tolerance
            ),
            None,
        )
        if matching_row is None:
            rows.append([item])
        else:
            matching_row.append(item)
    rows.sort(key=lambda row: sum(item["center_y"] for item in row) / len(row))
    return [
        {
            "text": " ".join(item["text"] for item in sorted(row, key=lambda value: value["left"])),
            "confidence": float(np.mean([item["confidence"] for item in row])),
        }
        for row in rows
    ]


def _refine_currency_prefixed_amounts(
    results: list[Any], image: np.ndarray, reader: Any
) -> tuple[list[Any], list[dict[str, Any]]]:
    amount_pattern = re.compile(
        r"^\s*(?:(?:₹|[$€£]|INR|USD|EUR|GBP|Rs\.?|r)\s*)?"
        r"\d[\d.,]*\s*$",
        re.IGNORECASE,
    )
    money_pattern = re.compile(r"\d+[.,]\d{2}\s*$")
    currency_prefix = any(
        re.match(r"^\s*(?:₹|Rs\.?|INR|r)\s*(?=\d)", str(result[1]), re.I)
        and money_pattern.search(str(result[1]))
        for result in results
        if len(result) >= 3
    )
    if not currency_prefix:
        return results, []

    _, foreground = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    refined = list(results)
    changes: list[dict[str, Any]] = []
    for index, result in enumerate(results):
        if len(result) < 3 or not amount_pattern.fullmatch(str(result[1])):
            continue
        text = str(result[1]).strip()
        if not money_pattern.search(text):
            continue
        box = np.asarray(result[0], dtype=float)
        if box.ndim != 2 or box.shape[0] < 4:
            continue
        left, top = np.floor(box.min(axis=0)).astype(int)
        right, bottom = np.ceil(box.max(axis=0)).astype(int)
        height = bottom - top
        if height < 12 or right <= left:
            continue
        glyphs = sorted(
            (
                (int(x), int(y), int(width), int(glyph_height))
                for x, y, width, glyph_height, area in stats[1:component_count]
                if left <= x < right
                and top <= y < bottom
                and area >= 40
                and glyph_height >= max(8, int(height * 0.45))
            ),
            key=lambda glyph: glyph[0],
        )
        digit_count = len(re.findall(r"\d", text))
        explicit_symbol_prefix = bool(re.match(r"^\s*r\s*(?=\d)", text, re.I))
        if len(glyphs) != digit_count and not (
            explicit_symbol_prefix and len(glyphs) == digit_count + 1
        ):
            continue

        marker_x, _, marker_width, _ = glyphs[0]
        crop_left = marker_x + marker_width + 3
        if crop_left >= right:
            continue
        retry = reader.recognize(
            image,
            horizontal_list=[(crop_left, right, top, bottom)],
            free_list=[],
            allowlist="0123456789.,",
        )
        if not retry:
            continue
        candidate = str(retry[0][1]).strip()
        confidence = float(retry[0][2])
        candidate_glyph_count = sum(
            1
            for x, y, width, glyph_height, area in stats[1:component_count]
            if crop_left <= x < right
            and top <= y < bottom
            and area >= 40
            and glyph_height >= max(8, int(height * 0.45))
        )
        if (
            confidence < 0.9
            or not re.fullmatch(r"\d+[.,]\d{2}", candidate)
            or len(re.findall(r"\d", candidate)) != candidate_glyph_count
        ):
            continue
        refined[index] = (result[0], f"₹{candidate}", confidence)
        changes.append(
            {
                "original": text,
                "recognized": candidate,
                "confidence": confidence,
            }
        )
    return refined, changes


def _rectify_receipt(image: np.ndarray) -> tuple[np.ndarray, bool]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image.shape[0] * image.shape[1]
    candidates = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    for contour in candidates:
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        area = cv2.contourArea(polygon)
        if len(polygon) != 4 or area < image_area * 0.22 or area > image_area * 0.96:
            continue
        points = polygon.reshape(4, 2).astype("float32")
        sums = points.sum(axis=1)
        differences = np.diff(points, axis=1).ravel()
        ordered = np.array(
            [
                points[np.argmin(sums)],
                points[np.argmin(differences)],
                points[np.argmax(sums)],
                points[np.argmax(differences)],
            ],
            dtype="float32",
        )
        top_left, top_right, bottom_right, bottom_left = ordered
        width = int(max(np.linalg.norm(bottom_right - bottom_left), np.linalg.norm(top_right - top_left)))
        height = int(max(np.linalg.norm(top_right - bottom_right), np.linalg.norm(top_left - bottom_left)))
        if width < 100 or height < 100:
            continue
        destination = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype="float32",
        )
        transform = cv2.getPerspectiveTransform(ordered, destination)
        return cv2.warpPerspective(image, transform, (width, height)), True
    return image, False


def _deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    _, foreground = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    coordinates = cv2.findNonZero(foreground)
    if coordinates is None or len(coordinates) < 20:
        return gray, 0.0
    angle = float(cv2.minAreaRect(coordinates)[-1])
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.7 or abs(angle) > 12:
        return gray, 0.0
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def preprocess_image_with_diagnostics(
    image_bytes: bytes,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Conservatively enhance an image and report which changes were applied."""
    image = _decode_image(image_bytes)
    original_size = image.shape[:2]
    image, perspective_corrected = _rectify_receipt(image)
    height, width = image.shape[:2]
    if max(height, width) < 1400:
        scale = min(2.0, 1400 / max(height, width))
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quality = assess_image_quality(gray)
    deskewed, deskew_angle = _deskew(gray)
    if deskew_angle:
        gray = deskewed
    low_contrast = quality["contrast"] < 42 or quality["brightness"] < 65
    blurred = quality["sharpness"] < 75
    if low_contrast:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if blurred:
        gray = cv2.fastNlMeansDenoising(gray, None, 6, 7, 21)
    if low_contrast or blurred:
        processed = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
    else:
        processed = gray
    diagnostics = {
        **quality,
        "original_width": float(original_size[1]),
        "original_height": float(original_size[0]),
        "perspective_corrected": perspective_corrected,
        "deskew_angle": deskew_angle,
        "contrast_enhanced": low_contrast,
        "denoised": blurred,
        "thresholded": low_contrast or blurred,
    }
    return processed, diagnostics


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    processed, _ = preprocess_image_with_diagnostics(image_bytes)
    return processed


def configured_ocr_languages() -> tuple[str, ...]:
    raw = os.environ.get("RECEIPT_OCR_LANGUAGES", "en")
    languages = tuple(dict.fromkeys(part.strip().lower() for part in raw.split(",") if part.strip()))
    if not languages or any(not re.fullmatch(r"[a-z]{2,3}", language) for language in languages):
        raise ValueError("RECEIPT_OCR_LANGUAGES must be a comma-separated list of EasyOCR language codes.")
    return languages


@lru_cache(maxsize=8)
def _get_ocr_reader(languages: tuple[str, ...] = ("en",)) -> Any:
    try:
        import easyocr
    except ImportError as exc:
        raise RuntimeError(
            "EasyOCR is not installed. Install the project requirements to enable OCR."
        ) from exc
    return easyocr.Reader(list(languages), gpu=False, verbose=False)


def run_ocr_details(
    image_bytes: bytes,
) -> tuple[
    str,
    str,
    float | None,
    list[dict[str, Any]],
    np.ndarray,
    dict[str, Any],
    list[dict[str, Any]],
]:
    processed, diagnostics = preprocess_image_with_diagnostics(image_bytes)
    reader = _get_ocr_reader(configured_ocr_languages())
    results = reader.readtext(processed, detail=1, paragraph=False)
    lines = _order_ocr_results(results)
    confidences = [line["confidence"] for line in lines]
    confidence = sum(confidences) / len(confidences) if confidences else None
    refined_results, refinements = _refine_currency_prefixed_amounts(
        results, processed, reader
    )
    extraction_lines = _order_ocr_results(refined_results)
    return (
        "\n".join(line["text"] for line in lines),
        "\n".join(line["text"] for line in extraction_lines),
        confidence,
        lines,
        processed,
        diagnostics,
        refinements,
    )


def run_ocr(image_bytes: bytes) -> tuple[str, float | None]:
    text, _, confidence, _, _, _, _ = run_ocr_details(image_bytes)
    return text, confidence


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


_AMOUNT_PATTERN = re.compile(
    r"(?<![\w.])(?:(?:₹|[$€£])\s*|(?:INR|USD|EUR|GBP|Rs\.?)\s*)?"
    r"(\d{1,3}(?:,\d{2})*,\d{3}(?:\.\d{1,2})?|"
    r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?![\w.])",
    re.IGNORECASE,
)


def parse_money(value: str) -> Decimal:
    """Parse common decimal and thousands separators without float rounding."""
    normalized = re.sub(r"[^\d.,-]", "", value)
    if not normalized or normalized in {"-", ".", ","}:
        raise ValueError(f"Not a monetary amount: {value!r}")
    if "." in normalized and "," in normalized:
        decimal_separator = "." if normalized.rfind(".") > normalized.rfind(",") else ","
        grouping_separator = "," if decimal_separator == "." else "."
        normalized = normalized.replace(grouping_separator, "")
        if decimal_separator == ",":
            normalized = normalized.replace(",", ".")
    elif "," in normalized:
        whole, _, fraction = normalized.rpartition(",")
        if len(fraction) in (1, 2):
            normalized = f"{whole.replace(',', '')}.{fraction}"
        else:
            normalized = normalized.replace(",", "")
    elif "." in normalized:
        whole, _, fraction = normalized.rpartition(".")
        if len(fraction) == 3 and len(whole) <= 3:
            normalized = whole + fraction
    try:
        return Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(f"Not a monetary amount: {value!r}") from exc


def _amount_matches(line: str) -> list[tuple[str, Decimal, int, int]]:
    without_percentages = re.sub(
        r"(?<!\w)\d+(?:\.\d+)?\s*%", " ", line
    )
    amounts: list[tuple[str, Decimal, int, int]] = []
    for match in _AMOUNT_PATTERN.finditer(without_percentages):
        try:
            amount = parse_money(match.group(1))
            if amount >= Decimal("0"):
                amounts.append((match.group(1), amount, match.start(), match.end()))
        except (TypeError, ValueError):
            continue
    return amounts


def extract_amounts(line: str) -> list[float]:
    return [float(amount) for _, amount, _, _ in _amount_matches(line)]


def _extract_date(text: str) -> str | None:
    patterns = [
        r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
        r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
        r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
        r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b",
    ]
    formats = (
        "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y",
        "%m-%d-%Y", "%d/%m/%y", "%m/%d/%y", "%d-%m-%y", "%m-%d-%y",
        "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y",
        "%b %d, %Y", "%B %d, %Y",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            candidate = match.group(0).replace(",", "")
            for date_format in formats:
                try:
                    return datetime.strptime(candidate, date_format).date().isoformat()
                except ValueError:
                    continue
    return None


def _clean_merchant(candidate: str) -> str:
    candidate = re.sub(
        r"^\s*(?:merchant|business|store|name)\s*[:#-]\s*",
        "",
        candidate,
        flags=re.IGNORECASE,
    )
    candidate = candidate.replace("’", "'").replace("‘", "'")
    candidate = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "o", candidate)
    candidate = re.sub(r"(?<=[A-Za-z])0(?='s\b)", "o", candidate)
    candidate = re.sub(r"(?<=[A-Za-z])1(?=[A-Za-z])", "i", candidate)
    candidate = re.sub(r"(?<=[A-Za-z])5(?=[A-Za-z])", "s", candidate)
    candidate = re.sub(r"\s+", " ", candidate)
    candidate = candidate.strip(" :-|.,")
    if re.match(r"(?i)^domino'?s\s+pizza(?:e)?(?:\b|$)", candidate):
        return "Domino's Pizza"
    return candidate


def _extract_merchant(lines: list[str]) -> str | None:
    ignored = re.compile(
        r"\b(receipt|invoice|tax|subtotal|total|cash|change|date|tel|phone|"
        r"address|thank you|www\.|http|vat|gst|register|cashier|currency|"
        r"order\s*(?:no|number)|invoice\s*(?:no|number))\b",
        re.IGNORECASE,
    )
    for line in lines[:10]:
        candidate = _clean_merchant(line)
        if (
            len(candidate) >= 2
            and re.search(r"[A-Za-z]", candidate)
            and not ignored.search(candidate)
            and not extract_amounts(candidate)
            and not _extract_date(candidate)
        ):
            return candidate[:100] or None
    return None


def _join_split_amount_lines(lines: list[str]) -> list[str]:
    joined: list[str] = []
    bare_amount = re.compile(
        r"^\s*(?:(?:₹|[$€£])\s*|(?:INR|USD|EUR|GBP|Rs\.?)\s*)?"
        r"(?:\d{1,3}(?:,\d{2})*,\d{3}|\d{1,7}(?:,\d{3})*)"
        r"(?:\.\d{1,2})?\s*%?\s*$",
        re.IGNORECASE,
    )
    for line in lines:
        if (
            joined
            and not extract_amounts(joined[-1])
            and not _extract_date(joined[-1])
            and (
                bare_amount.fullmatch(line)
                or re.fullmatch(r"\s*[₹$€£]\s*", line)
            )
        ):
            joined[-1] = f"{joined[-1]} {line}".strip()
        else:
            joined.append(line)
    return joined


def extract_receipt_information(text: str) -> dict[str, Any]:
    lines = _join_split_amount_lines(
        [line.strip() for line in (text or "").splitlines() if line.strip()]
    )
    total: float | None = None
    tax: float | None = None
    subtotal: float | None = None
    tax_percentage: float | None = None
    items: list[dict[str, Any]] = []
    total_candidates: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_labels = [
        (7, re.compile(r"\bgrand\s+total\b", re.I)),
        (6, re.compile(r"\b(?:amount\s+payable|total\s+payable|payable)\b", re.I)),
        (5, re.compile(r"\b(?:amount\s+due|balance\s+due)\b", re.I)),
        (4, re.compile(r"\bnet\s+total\b", re.I)),
        (3, re.compile(r"\btotal\s+amount\b", re.I)),
        (1, re.compile(r"\bbalance\b", re.I)),
        (2, re.compile(r"\btotal\b", re.I)),
    ]

    for index, line in enumerate(lines):
        matched_amounts = _amount_matches(line)
        amounts = [amount for _, amount, _, _ in matched_amounts]
        normalized = clean_text(line)
        if _extract_date(line) or re.search(r"\b(date|phone|tel)\b", normalized):
            continue
        if re.search(r"\b(?:invoice|receipt|order)\s*(?:no|number|#)\b", normalized):
            continue
        percentage_match = re.search(
            r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%", line
        )
        has_tax_label = bool(re.search(r"\b(?:gst|vat|sales\s+tax|tax)\b", normalized))
        if percentage_match and has_tax_label and tax_percentage is None:
            tax_percentage = float(percentage_match.group(1))

        is_subtotal = bool(re.search(r"\bsub\s*total\b", normalized))
        if is_subtotal and amounts:
            subtotal = float(amounts[-1])
            continue

        tax_label = bool(re.search(r"\b(?:gst|vat|sales\s+tax|tax)\b", normalized))
        if tax_label:
            if amounts:
                # Percentage tokens are removed before amounts are parsed; the
                # remaining amount is therefore the monetary tax, not its rate.
                tax = float(amounts[-1])
            elif percentage_match and index + 1 < len(lines):
                next_line = lines[index + 1]
                next_amounts = extract_amounts(next_line)
                if (
                    next_amounts
                    and not re.search(r"[A-Za-z]{3,}", next_line)
                    and (re.search(r"[₹$€£]", next_line) or len(next_amounts) == 1)
                ):
                    tax = next_amounts[-1]
            continue

        label = next(
            ((rank, pattern) for rank, pattern in total_labels if pattern.search(normalized)),
            None,
        )
        if label and amounts and not re.search(r"\b(?:subtotal|tax|discount)\b", normalized):
            rank, _ = label
            total_candidates.append({
                "rank": rank,
                "index": index,
                "amount": float(amounts[-1]),
            })
            continue

        if amounts and len(line) > 2 and not re.search(
            r"\b(?:change|cash|card|tendered|discount|subtotal|address|phone|tel|ph)\b",
            normalized,
        ):
            _, amount_decimal, _, _ = matched_amounts[-1]
            amount = float(amount_decimal)
            description = line[:matched_amounts[-1][2]].strip(" .:-₹$€£")
            description = re.sub(r"(?i)\b(?:INR|USD|EUR|GBP|Rs\.?)\s*$", "", description).strip(" .:-")
            has_explicit_price = bool(
                re.search(r"[₹$€£]|(?:INR|USD|EUR|GBP|Rs\.?)", line, re.I)
                or re.search(r"\d[.,]\d{2}", line)
            )
            if (
                has_explicit_price
                and description
                and re.search(r"[A-Za-z]", description)
            ):
                items.append({"description": description[:120], "amount": amount})

    if total_candidates:
        chosen_total = max(total_candidates, key=lambda item: (item["rank"], item["index"]))
        total = chosen_total["amount"]
    else:
        chosen_total = None

    money_quantum = Decimal("0.01")
    subtotal_decimal = Decimal(str(subtotal)) if subtotal is not None else None
    tax_decimal = Decimal(str(tax)) if tax is not None else None
    arithmetic_total = (
        float((subtotal_decimal + tax_decimal).quantize(money_quantum))
        if subtotal_decimal is not None and tax_decimal is not None
        else None
    )
    if subtotal is not None and items:
        item_sum = float(
            sum((Decimal(str(item["amount"])) for item in items), Decimal("0"))
            .quantize(money_quantum)
        )
        if abs(item_sum - subtotal) > 0.02:
            warnings.append(
                f"Item prices sum to {item_sum:.2f}, which differs from the detected subtotal {subtotal:.2f}."
            )
    if (
        subtotal is not None
        and tax is not None
        and tax_percentage is not None
        and abs(
            float(
                (Decimal(str(subtotal)) * Decimal(str(tax_percentage)) / Decimal("100"))
                .quantize(money_quantum)
            ) - tax
        ) > 0.02
    ):
        warnings.append(
            f"The detected {tax_percentage:g}% tax rate does not match the tax amount {tax:.2f} on subtotal {subtotal:.2f}."
        )

    total_confidence: float | None = None
    if total is not None and arithmetic_total is not None and abs(total - arithmetic_total) > 0.02:
        warnings.append(
            f"Detected total {total:.2f} does not match subtotal plus tax ({arithmetic_total:.2f}); please verify it."
        )
        total_confidence = 0.35
    elif total is not None:
        total_confidence = 0.96 if chosen_total and chosen_total["rank"] >= 4 else 0.82
        if arithmetic_total is not None:
            total_confidence = 0.99
    elif arithmetic_total is not None:
        warnings.append(
            f"No payable total was detected. Subtotal plus tax would be {arithmetic_total:.2f}, but it is not used as the receipt total; please review."
        )
    elif total is not None and (subtotal is not None or items):
        reference = subtotal if subtotal is not None else round(sum(item["amount"] for item in items), 2)
        if reference > 0 and (total < reference - 0.02 or total > reference * 1.5):
            warnings.append(
                f"Detected total {total:.2f} looks inconsistent with the detected subtotal/item sum {reference:.2f}; please verify it."
            )
            total_confidence = 0.35

    if total is not None and total_confidence is not None and total_confidence < 0.6:
        if not any("uncertain" in warning.lower() for warning in warnings):
            warnings.append("The extracted total is uncertain and should be reviewed before saving.")

    currency_patterns = [
        (r"₹|\bINR\b|\bRs\.?\b|Indian\s+Rupee", "INR"),
        (r"€|\bEUR\b", "EUR"),
        (r"£|\bGBP\b", "GBP"),
        (r"\bUSD\b|\$", "USD"),
        (r"\bCAD\b", "CAD"), (r"\bAUD\b", "AUD"), (r"\bEUR\b", "EUR"),
        (r"\bJPY\b|\bYen\b|¥", "JPY"),
    ]
    currency = next(
        (code for pattern, code in currency_patterns if re.search(pattern, text or "", re.I)),
        None,
    )
    return {
        "merchant": _extract_merchant(lines),
        "receipt_date": _extract_date(text or ""),
        "subtotal": subtotal,
        "total": total,
        "tax": tax,
        "tax_percentage": tax_percentage,
        "currency": currency,
        "items": items,
        "total_confidence": total_confidence,
        "warnings": warnings,
    }


def _analyze_pdf(pdf_bytes: bytes) -> dict[str, Any]:
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("The PDF exceeds the 20 MB upload limit.")
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc
    try:
        if document.needs_pass:
            raise ValueError("Encrypted PDFs are not supported. Remove the password and upload again.")
        if not document.is_pdf or document.page_count < 1:
            raise ValueError("The PDF contains no readable pages.")
        if document.page_count > MAX_PDF_PAGES:
            raise ValueError(f"The PDF exceeds the {MAX_PDF_PAGES}-page processing limit.")
        raw_pages: list[str] = []
        extraction_pages: list[str] = []
        confidences: list[float] = []
        quality_rows: list[dict[str, Any]] = []
        refinements: list[dict[str, Any]] = []
        ocr_pages = 0
        for number, page in enumerate(document, start=1):
            embedded = page.get_text("text").strip()
            if len(re.findall(r"[A-Za-z0-9]", embedded)) >= 12:
                raw_pages.append(embedded)
                extraction_pages.append(embedded)
                continue
            rect = page.rect
            if int(rect.width * PDF_RENDER_SCALE) * int(rect.height * PDF_RENDER_SCALE) > MAX_IMAGE_PIXELS:
                raise ValueError(f"PDF page {number} is too large to render safely.")
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE), alpha=False)
            if pixmap.width * pixmap.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"PDF page {number} is too large to process safely.")
            raw, extraction, confidence, _, _, quality, page_refinements = run_ocr_details(pixmap.tobytes("png"))
            raw_pages.append(raw)
            extraction_pages.append(extraction)
            if confidence is not None:
                confidences.append(float(confidence))
            if quality:
                quality_rows.append(quality)
            refinements.extend({"page": number, **entry} for entry in page_refinements)
            ocr_pages += 1
    finally:
        document.close()

    raw_text = "\n\n".join(f"--- Page {i} ---\n{text}" for i, text in enumerate(raw_pages, start=1)).strip()
    extraction_text = "\n\n".join(f"--- Page {i} ---\n{text}" for i, text in enumerate(extraction_pages, start=1)).strip()
    confidence = float(np.mean(confidences)) if confidences else None
    extracted = extract_receipt_information(extraction_text)
    if extracted["total_confidence"] is not None and confidence is not None and confidence < 0.6:
        extracted["total_confidence"] = min(extracted["total_confidence"], confidence)
        extracted["warnings"].append(f"Overall PDF OCR confidence is {confidence:.0%}; review amounts before saving.")
    image_quality: dict[str, Any] = {"pages": len(raw_pages), "ocr_pages": ocr_pages}
    for key in ("width", "height"):
        values = [float(row[key]) for row in quality_rows if key in row]
        if values:
            image_quality[key] = max(values)
    for key in ("brightness", "contrast", "sharpness"):
        values = [float(row[key]) for row in quality_rows if key in row]
        if values:
            image_quality[key] = float(np.mean(values))
    return {**extracted, "ocr_text": raw_text, "extraction_text": extraction_text,
            "ocr_confidence": confidence, "image_quality": image_quality,
            "ocr_refinements": refinements, "source_type": "pdf",
            "page_count": len(raw_pages), "ocr_pages": ocr_pages}


def analyze_receipt(image_bytes: bytes) -> dict[str, Any]:
    if image_bytes.startswith(b"%PDF-"):
        return _analyze_pdf(image_bytes)
    (
        text,
        extraction_text,
        confidence,
        _,
        _,
        image_quality,
        refinements,
    ) = run_ocr_details(image_bytes)
    extracted = extract_receipt_information(extraction_text)
    if extracted["total_confidence"] is not None and confidence is not None and confidence < 0.6:
        extracted["total_confidence"] = min(extracted["total_confidence"], confidence)
        extracted["warnings"].append(
            f"Overall OCR confidence is {confidence:.0%}; review extracted amounts before saving."
        )
    if refinements:
        extracted["warnings"].append(
            "A second OCR pass separated printed currency symbols from amounts. Review the extracted amounts before saving."
        )
        if extracted["total_confidence"] is not None:
            extracted["total_confidence"] = min(
                extracted["total_confidence"],
                min(item["confidence"] for item in refinements),
            )
    return {
        **extracted,
        "ocr_text": text,
        "extraction_text": extraction_text,
        "ocr_confidence": confidence,
        "image_quality": image_quality,
        "ocr_refinements": refinements,
    }

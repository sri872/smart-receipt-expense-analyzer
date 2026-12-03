"""Non-destructive receipt integrity and potential-duplicate indicators."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .database import UPLOAD_DIR


def analyze_receipt_integrity(
    receipt: dict[str, Any],
    other_receipts: list[dict[str, Any]] | None = None,
    items: list[dict[str, Any]] | None = None,
    *,
    tolerance: Decimal = Decimal("0.02"),
) -> dict[str, Any]:
    indicators: list[dict[str, str]] = []
    other_receipts = other_receipts or []
    items = items if items is not None else receipt.get("items", [])
    sha = receipt.get("image_sha256")
    for row in other_receipts:
        if row.get("id") == receipt.get("id"):
            continue
        if sha and row.get("image_sha256") == sha:
            indicators.append({"label": "Potential duplicate", "reason": f"Image bytes match receipt #{row.get('id')}."})
        elif (
            receipt.get("merchant") and row.get("merchant")
            and str(receipt["merchant"]).strip().casefold() == str(row["merchant"]).strip().casefold()
            and receipt.get("receipt_date") == row.get("receipt_date")
            and receipt.get("currency") == row.get("currency")
            and receipt.get("total") is not None and receipt.get("total") == row.get("total")
        ):
            indicators.append({"label": "Potential duplicate", "reason": f"Merchant, date, currency, and total match receipt #{row.get('id')}."})

    def decimal(value: Any) -> Decimal | None:
        try:
            result = Decimal(str(value)) if value is not None else None
            return result if result is not None and result.is_finite() else None
        except (InvalidOperation, TypeError, ValueError):
            return None

    subtotal, tax, total = (decimal(receipt.get(key)) for key in ("subtotal", "tax", "total"))
    arithmetic_checked = False
    if subtotal is not None and tax is not None and total is not None:
        arithmetic_checked = True
        expected = subtotal + tax
        if abs(expected - total) > tolerance:
            indicators.append({"label": "Needs review", "reason": f"Subtotal plus tax is {expected:.2f}, while recorded total is {total:.2f}."})
    item_amounts = [decimal(item.get("amount")) for item in items if isinstance(item, dict)]
    if subtotal is not None and item_amounts and all(value is not None for value in item_amounts):
        arithmetic_checked = True
        item_sum = sum((value for value in item_amounts if value is not None), Decimal("0"))
        if abs(item_sum - subtotal) > tolerance:
            indicators.append({"label": "Needs review", "reason": f"Recorded item prices sum to {item_sum:.2f}, while subtotal is {subtotal:.2f}."})

    if indicators:
        status = "Potential duplicate" if all(row["label"] == "Potential duplicate" for row in indicators) else "Needs review"
    elif arithmetic_checked:
        status = "Validated"
    else:
        status = "Insufficient information"
    return {"status": status, "indicators": indicators, "disclaimer": "Indicators support manual review and cannot prove document fraud."}


def perceptual_image_hash(image_bytes: bytes) -> int:
    """Return a DCT perceptual hash for supported raster images."""
    if not image_bytes.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        raise ValueError("Perceptual comparison supports JPG and PNG images only.")
    with Image.open(io.BytesIO(image_bytes)) as source:
        gray = np.asarray(ImageOps.exif_transpose(source).convert("L").resize((32, 32)))
    transformed = cv2.dct(np.float32(gray))[:8, :8]
    values = transformed.flatten()
    median = float(np.median(values))
    bits = values > median
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def find_perceptual_duplicates(
    receipt: dict[str, Any], records: list[dict[str, Any]], *, max_distance: int = 6,
    upload_dir: str | Path = UPLOAD_DIR,
) -> list[dict[str, Any]]:
    safe_root = Path(upload_dir).resolve()
    path = Path(str(receipt.get("image_path") or ""))
    try:
        path = path.resolve(strict=True)
        path.relative_to(safe_root)
    except (OSError, ValueError):
        return []
    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        return []
    try:
        reference = perceptual_image_hash(path.read_bytes())
    except (OSError, ValueError):
        return []
    matches = []
    for other in records:
        if other.get("id") == receipt.get("id"):
            continue
        if receipt.get("image_sha256") and other.get("image_sha256") == receipt.get("image_sha256"):
            continue
        other_path = Path(str(other.get("image_path") or ""))
        try:
            other_path = other_path.resolve(strict=True)
            other_path.relative_to(safe_root)
        except (OSError, ValueError):
            continue
        if not other_path.is_file() or other_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        try:
            candidate = perceptual_image_hash(other_path.read_bytes())
        except (OSError, ValueError):
            continue
        distance = (reference ^ candidate).bit_count()
        if distance <= max_distance:
            matches.append({
                "receipt_id": other.get("id"),
                "distance": distance,
                "label": "Potential duplicate",
                "reason": "Image appearance is similar; this does not establish a duplicate or prove tampering.",
            })
    return sorted(matches, key=lambda row: row["distance"])

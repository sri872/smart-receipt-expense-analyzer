"""Original synthetic receipt fixtures shared by OCR and PDF regression tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def synthetic_dominos_receipt_png() -> bytes:
    """Create a clean, redistributable receipt image without external assets."""
    image = np.full((1500, 1200, 3), 255, dtype=np.uint8)
    rows = [
        ("DOMINO'S PIZZA", 1.9),
        ("24 NOV 2026", 1.7),
        ("Veg Pizza  299.00", 1.7),
        ("Garlic Bread  149.00", 1.7),
        ("Pepsi  60.00", 1.7),
        ("Subtotal  508.00", 1.7),
        ("GST: 5%  25.40", 2.0),
        ("TOTAL  533.40", 1.9),
        ("Currency INR", 1.5),
    ]
    y = 140
    for text, scale in rows:
        cv2.putText(
            image,
            text,
            (90, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        y += 140
    encoded_ok, encoded = cv2.imencode(".png", image)
    assert encoded_ok
    return encoded.tobytes()

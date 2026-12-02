from __future__ import annotations

import io

import pandas as pd


def export_receipts_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def export_receipts_pdf(frame: pd.DataFrame) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)
    rows = [["Merchant", "Date", "Amount", "Category"]]
    rows.extend(
        [
            str(row["display_merchant"]),
            str(row["display_date"]),
            "" if pd.isna(row["total"]) else f"{row['total']:.2f} {row.get('currency') or ''}".strip(),
            str(row["category"]),
        ]
        for _, row in frame.iterrows()
    )
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087f8c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#d9e2e7")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f8f8")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    document.build([table])
    return buffer.getvalue()

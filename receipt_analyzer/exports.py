from __future__ import annotations

import io
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd

from .analytics import aggregate_spending, unique_receipts


_SUMMARY_COLUMNS = ["section", "period", "currency", "amount", "transactions"]


def export_receipts_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def export_financial_summary_csv(
    summary: pd.DataFrame, report_range: str | None = None
) -> bytes:
    report = summary.copy()
    if report_range:
        report.insert(0, "report_range", report_range)
    return export_receipts_csv(report)


def export_receipts_pdf(frame: pd.DataFrame) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)
    rows = [["Merchant", "Date", "Amount", "Category"]]
    rows.extend(
        [
            str(row.get("display_merchant") or row.get("merchant") or "Not detected"),
            str(row.get("display_date") or row.get("receipt_date") or "Not detected"),
            "" if pd.isna(row.get("total")) else f"{row['total']:.2f} {row.get('currency') or ''}".strip(),
            str(row.get("category") or "Other"),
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


def build_financial_summary(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build currency-separated summary rows from unique saved transactions."""
    selected = unique_receipts(records)
    rows: list[dict[str, Any]] = []

    def add(section: str, period: str, currency: str, amount: Decimal, count: int) -> None:
        rows.append({
            "section": section,
            "period": period,
            "currency": currency,
            "amount": amount,
            "transactions": count,
        })

    for item in aggregate_spending(selected, "all"):
        add("All-time spending", "All time", item["currency"], item["total"], item["receipts"])
    for frequency, section in (
        ("monthly", "Monthly spending"),
        ("yearly", "Yearly spending"),
    ):
        for item in aggregate_spending(selected, frequency):
            add(section, item["period"], item["currency"], item["total"], item["receipts"])

    grouped: dict[tuple[str, str, str], list[Decimal]] = defaultdict(list)
    tax_grouped: dict[str, list[Decimal]] = defaultdict(list)
    for record in selected:
        currency = str(record.get("currency") or "Not detected").strip() or "Not detected"
        total = _to_decimal(record.get("total"))
        if total is not None:
            category = str(record.get("category") or "Other")
            merchant = str(record.get("merchant") or "Not detected")
            grouped[("Category spending", category, currency)].append(total)
            grouped[("Merchant spending", merchant, currency)].append(total)
        tax = _to_decimal(record.get("tax"))
        if tax is not None:
            tax_grouped[currency].append(tax)

    for (section, period, currency), amounts in sorted(grouped.items()):
        add(section, period, currency, sum(amounts, Decimal("0")), len(amounts))
    for currency, amounts in sorted(tax_grouped.items()):
        add("Recorded tax", "All time", currency, sum(amounts, Decimal("0")), len(amounts))
    return pd.DataFrame(rows, columns=_SUMMARY_COLUMNS)


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or pd.isna(value):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return amount if amount.is_finite() else None


def export_financial_summary_pdf(
    summary: pd.DataFrame, report_range: str | None = None
) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        title="Financial Summary",
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    content = [Paragraph("Smart Receipt &amp; Expense Analyzer - Financial Summary", styles["Title"])]
    if report_range:
        content.append(Paragraph(f"Selected period: {escape(report_range)}", styles["Normal"]))
    content.append(Spacer(1, 14))
    table_rows = [["Section", "Period", "Currency", "Amount", "Transactions"]]
    for row in summary.itertuples(index=False):
        amount = _to_decimal(row.amount)
        table_rows.append([
            str(row.section),
            str(row.period),
            str(row.currency),
            "" if amount is None else f"{amount:,.2f}",
            str(row.transactions),
        ])
    table = Table(table_rows, repeatRows=1, colWidths=[160, 170, 90, 110, 90])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087f8c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#cbd5dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f8f8")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (3, 1), (-1, -1), "RIGHT"),
    ]))
    content.append(table)
    document.build(content)
    return buffer.getvalue()

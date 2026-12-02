from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from receipt_analyzer.classifier import MODEL_PATH, classify_expense, evaluate_classifiers
from receipt_analyzer.database import (
    CATEGORIES,
    DATABASE_PATH,
    UPLOAD_DIR,
    delete_all_receipts,
    delete_demo_receipts,
    delete_receipt,
    find_duplicate_receipt,
    get_duplicate_groups,
    get_receipt_items,
    get_receipts,
    initialize_database,
    save_receipt,
    update_receipt,
)
from receipt_analyzer.exports import export_receipts_csv, export_receipts_pdf
from receipt_analyzer.processing import analyze_receipt, clean_text, parse_money
from receipt_analyzer.rag import answer_question


st.set_page_config(
    page_title="Smart Receipt Analyzer",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --ink:#eef3f8; --muted:#a2adba; --teal:#48c4c6; --pale:#161d27; }
    html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:#0e1117; color:#e6edf3; }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 {
        font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color:var(--ink); letter-spacing:-.025em;
    }
    [data-testid="stMain"] p, [data-testid="stMain"] label { color:#c4cbd4; }
    [data-testid="stMain"] .block-container { padding-top:4rem; padding-bottom:3rem; max-width:1420px; }
    [data-testid="stSidebar"] {
        background:#151a22 !important;
        color:#e6edf3 !important;
        border-right:1px solid #29313d;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [role="radiogroup"] label,
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color:#d5dde6 !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label {
        padding:.58rem .7rem;
        margin:.12rem 0;
        border-radius:9px;
        transition:background-color .15s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:hover { background:#202936; }
    [data-testid="stSidebar"] [role="radiogroup"] [aria-checked="true"] { accent-color:#48c4c6; }
    [data-testid="stMetric"] {
        background:#171d27 !important;
        border:1px solid #2a3442;
        padding:20px 22px;
        min-height:112px;
        border-radius:14px;
        box-shadow:0 8px 24px #00000018;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { color:#aeb9c6 !important; }
    [data-testid="stMetricValue"] { color:#f2f6fa !important; font-weight:700; }
    [data-testid="stHorizontalBlock"] { gap:1.15rem; }
    .eyebrow { color:#59d0ce; font-weight:700; font-size:.76rem; letter-spacing:.12em; text-transform:uppercase; }
    .subtle { color:#a2adba; }
    [data-testid="stAlert"] { background:#171d27; border:1px solid #2a3442; color:#d5dde6; }
    [data-testid="stAlert"] p { color:#d5dde6 !important; }
    .demo-note { padding:12px 16px; border-radius:10px; background:#302818; border:1px solid #68532c; color:#f3d896; }
    .stButton > button[kind="primary"] { background:#087f8c; border-color:#087f8c; color:white; }
    </style>
    """,
    unsafe_allow_html=True,
)

initialize_database()


def _records() -> list[dict[str, Any]]:
    return get_receipts()


def _dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    for column in ("total", "tax", "confidence", "total_confidence", "neural_confidence"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["receipt_date"] = pd.to_datetime(frame["receipt_date"], errors="coerce")
    frame["display_merchant"] = frame["merchant"].fillna("Not detected")
    frame["display_date"] = frame["receipt_date"].dt.strftime("%Y-%m-%d").fillna("Not detected")
    return frame


def _money(value: float, currency: str | None = None) -> str:
    currency_symbols = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}
    symbol = currency_symbols.get(currency or "", "")
    return f"{symbol}{value:,.2f}" if symbol else f"{value:,.2f} {currency or ''}".strip()


def _currency_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["display_currency"] = result["currency"].fillna("Not detected").replace("", "Not detected")
    return result


def _currency_summary(values: pd.Series, currencies: pd.Series) -> str:
    data = pd.DataFrame({"value": values, "currency": currencies}).dropna(subset=["value"])
    if data.empty:
        return "—"
    data["currency"] = data["currency"].fillna("Not detected").replace("", "Not detected")
    groups = data.groupby("currency")["value"].sum()
    return " · ".join(_money(float(amount), code) for code, amount in groups.items())


def _currency_extreme(frame: pd.DataFrame, operation: str) -> str:
    if frame.empty or "total" not in frame.columns:
        return "—"
    valid = _currency_frame(frame.dropna(subset=["total"]))
    if valid.empty:
        return "—"
    values = valid.groupby("display_currency")["total"].agg(operation)
    return " · ".join(_money(float(amount), code) for code, amount in values.items())


def _reviewed_amount(value: str, label: str) -> float | None:
    if not value.strip():
        return None
    amount = parse_money(value)
    if amount < Decimal("0"):
        raise ValueError(f"{label} cannot be negative.")
    return float(amount)


def _reviewed_tax_rate(value: str) -> float | None:
    if not value.strip():
        return None
    try:
        rate = Decimal(value.replace("%", "").strip())
    except InvalidOperation as exc:
        raise ValueError("Tax percentage must be a number.") from exc
    if not Decimal("0") <= rate <= Decimal("100"):
        raise ValueError("Tax percentage must be between 0 and 100.")
    return float(rate)


def _reviewed_date(value: str) -> str | None:
    return date.fromisoformat(value.strip()).isoformat() if value.strip() else None


def _chart_layout(fig: Any) -> Any:
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=12, r=12, t=42, b=12),
        font=dict(family="sans-serif", color="#c4cbd4"),
        title_font=dict(family="sans-serif", size=17, color="#eef3f8"),
        colorway=["#087f8c", "#56a3a6", "#f0a35e", "#6e78a6", "#93c6b8", "#dc7a6a"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#29313d", zerolinecolor="#394452"),
        yaxis=dict(gridcolor="#29313d", zerolinecolor="#394452"),
    )
    return fig


def _show_empty_chart(message: str = "Add receipts to see your spending here.") -> None:
    st.info(message)


def _total_amount(records: list[dict[str, Any]]) -> float:
    return sum(float(row["total"]) for row in records if row.get("total") is not None)


def _training_examples(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    examples = []
    for row in records:
        if row.get("category") and row.get("ocr_text"):
            examples.append({
                "training_text": " ".join(
                    str(row.get(field) or "")
                    for field in ("merchant", "ocr_text")
                ),
                "category": row["category"],
            })
    return examples


def dashboard_page(records: list[dict[str, Any]]) -> None:
    st.markdown('<div class="eyebrow">Your money, at a glance</div>', unsafe_allow_html=True)
    st.title("Expense dashboard")
    st.caption("A clear view of your receipts and spending, kept privately on this device.")
    duplicates = get_duplicate_groups()
    if duplicates:
        groups = "; ".join(", ".join(f"#{receipt_id}" for receipt_id in group) for group in duplicates)
        st.warning(
            f"Exact-image duplicate receipts detected ({groups}). They are retained and included in totals; review history before deleting any."
        )
    if not records:
        st.info("Your dashboard is ready. Upload a receipt or load clearly labeled demo data to get started.")

    frame = _dataframe(records)
    amounts = frame["total"].dropna() if not frame.empty else pd.Series(dtype=float)
    metrics = st.columns(4)
    metrics[0].metric(
        "Total expenses",
        _currency_summary(frame["total"], frame["currency"]) if not frame.empty else "—",
    )
    metrics[1].metric("Receipts", f"{len(records):,}")
    average_frame = _currency_frame(frame.dropna(subset=["total"])) if not frame.empty else pd.DataFrame()
    average_values = (
        average_frame.groupby("display_currency")["total"].mean()
        if not average_frame.empty else pd.Series(dtype=float)
    )
    metrics[2].metric(
        "Average receipt",
        " · ".join(_money(float(value), code) for code, value in average_values.items())
        if not average_values.empty else "—",
    )
    metrics[3].metric("Highest per currency", _currency_extreme(frame, "max"))

    left, right = st.columns([1.55, 1])
    with left:
        st.subheader("Monthly spending")
        if not frame.empty and frame["receipt_date"].notna().any() and frame["total"].notna().any():
            monthly = _currency_frame(frame.dropna(subset=["receipt_date", "total"])).assign(
                month=lambda data: data["receipt_date"].dt.to_period("M").astype(str)
            ).groupby(["month", "display_currency"], as_index=False)["total"].sum()
            fig = px.line(monthly, x="month", y="total", color="display_currency", markers=True, labels={"total": "Amount", "month": "", "display_currency": "Currency"})
            st.plotly_chart(_chart_layout(fig), use_container_width=True)
        else:
            _show_empty_chart("Dated receipt totals will appear here.")
    with right:
        st.subheader("Spending by category")
        if not frame.empty and frame["total"].notna().any():
            by_category = _currency_frame(frame.dropna(subset=["total"])).groupby(
                ["category", "display_currency"], as_index=False
            )["total"].sum()
            by_category["category_currency"] = by_category["category"] + " · " + by_category["display_currency"]
            fig = px.pie(by_category, names="category_currency", values="total", hole=.62)
            st.plotly_chart(_chart_layout(fig), use_container_width=True)
        else:
            _show_empty_chart()

    recent_col, insight_col = st.columns([1.4, 1])
    with recent_col:
        st.subheader("Recent receipts")
        if records:
            recent = frame.head(6)
            st.dataframe(
                recent[["display_merchant", "display_date", "total", "currency", "category"]].rename(
                    columns={"display_merchant": "Merchant", "display_date": "Date", "total": "Amount", "currency": "Currency", "category": "Category"}
                ),
                hide_index=True,
                use_container_width=True,
                column_config={"Amount": st.column_config.NumberColumn(format="%.2f")},
            )
        else:
            _show_empty_chart()
    with insight_col:
        st.subheader("Spending insights")
        if frame.empty or frame["total"].dropna().empty:
            st.caption("Insights appear once there are saved receipt totals.")
        else:
            valid = frame.dropna(subset=["total"])
            valid = _currency_frame(valid)
            category_totals = valid.groupby(["display_currency", "category"])["total"].sum()
            merchant_totals = valid.groupby(["display_currency", "display_merchant"])["total"].sum()
            category_winners = category_totals.groupby(level=0).idxmax()
            merchant_winners = merchant_totals.groupby(level=0).idxmax()
            for currency, category_key in category_winners.items():
                st.write(f"• **{category_key[1]}** is the top recorded category in {currency} ({_money(float(category_totals[category_key]), currency)}).")
            for currency, merchant_key in merchant_winners.items():
                st.write(f"• **{merchant_key[1]}** has the highest merchant total in {currency} ({_money(float(merchant_totals[merchant_key]), currency)}).")
            dated = valid.dropna(subset=["receipt_date"])
            if not dated.empty:
                current_month = date.today().strftime("%Y-%m")
                month_rows = dated.loc[dated["receipt_date"].dt.strftime("%Y-%m") == current_month]
                month_spend = month_rows.groupby("display_currency")["total"].sum()
                if not month_spend.empty:
                    summary = " · ".join(_money(float(value), currency) for currency, value in month_spend.items())
                    st.write(f"• This month: **{summary}** across your dated records.")
                week_start = pd.Timestamp(date.today() - pd.Timedelta(days=6))
                week_rows = dated.loc[dated["receipt_date"] >= week_start]
                week_spend = week_rows.groupby("display_currency")["total"].sum()
                if not week_spend.empty:
                    summary = " · ".join(_money(float(value), currency) for currency, value in week_spend.items())
                    st.write(f"• Last 7 days: **{summary}** across your dated records.")


def upload_page(records: list[dict[str, Any]]) -> None:
    st.markdown('<div class="eyebrow">From image to insight</div>', unsafe_allow_html=True)
    st.title("Upload receipts")
    st.caption("Images are processed locally. Review detected details before saving anything.")
    uploads = st.file_uploader(
        "Choose receipt images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="JPG, JPEG, and PNG. OCR may download its local English model the first time it runs.",
    )
    if not uploads:
        st.info("Choose one or more receipt images to begin.")
        return
    upload_data = {file.name: file.getvalue() for file in uploads}
    for name, image_data in upload_data.items():
        st.image(image_data, caption=name, width=320)

    if st.button("Process images with OCR", type="primary", use_container_width=True):
        if "processed_receipts" not in st.session_state:
            st.session_state.processed_receipts = {}
        progress = st.progress(0, text="Preparing receipt images…")
        for index, (name, image_data) in enumerate(upload_data.items()):
            try:
                result = analyze_receipt(image_data)
                classification_text = " ".join(
                    str(result.get(field) or "") for field in ("merchant", "ocr_text")
                )
                prediction = classify_expense(classification_text, _training_examples(records))
                st.session_state.processed_receipts[name] = {
                    **result,
                    **prediction,
                    "image_bytes": image_data,
                    "filename": name,
                }
            except Exception as exc:
                st.error(f"Could not process **{name}**: {exc}")
            progress.progress((index + 1) / len(upload_data), text=f"Processed {index + 1} of {len(upload_data)}")
        progress.empty()

    processed = st.session_state.get("processed_receipts", {})
    for name, image_data in upload_data.items():
        if name not in processed:
            continue
        result = processed[name]
        st.divider()
        st.subheader(f"Review: {name}")
        details_col, model_col = st.columns([1.5, 1])
        with details_col:
            st.markdown("**Raw OCR text**")
            st.text_area(
                "Unmodified OCR output (stored with this receipt)",
                value=result.get("ocr_text", ""),
                height=150,
                key=f"ocr-{name}",
            )
            with st.expander("Text used for field extraction"):
                st.text(result.get("extraction_text") or result.get("ocr_text", ""))
            confidence = result.get("ocr_confidence")
            st.caption(f"OCR confidence: {confidence:.1%}" if confidence is not None else "OCR confidence: Not available")
            quality = result.get("image_quality", {})
            if quality:
                st.caption(
                    "Image quality: "
                    f"{quality['width']:.0f}×{quality['height']:.0f}px · "
                    f"contrast {quality['contrast']:.1f} · sharpness {quality['sharpness']:.1f}"
                )
            total_confidence = result.get("total_confidence")
            if total_confidence is not None and total_confidence < 0.8:
                st.warning(
                    f"Payable-total confidence is {total_confidence:.0%}. Review the total and tax values before saving."
                )
        with model_col:
            st.markdown("**Model predictions**")
            st.write(f"Logistic Regression: **{result['category']}** · {result['confidence']:.1%}")
            st.write(f"Neural network (MLP): **{result['neural_category']}** · {result['neural_confidence']:.1%}")
            st.caption("Confidence scores are not independently evaluated accuracy. Corrected categories are reused for future training.")
            if result["confidence_warning"] or result["neural_confidence_warning"]:
                st.warning("Low model confidence. Review and correct the category before saving.")
        if result.get("warnings"):
            for warning in result["warnings"]:
                st.warning(warning)

        with st.form(f"review-form-{name}"):
            cols = st.columns(2)
            merchant = cols[0].text_input("Merchant", value=result.get("merchant") or "", key=f"merchant-{name}", placeholder="Not detected")
            receipt_date = cols[1].text_input("Receipt date (YYYY-MM-DD)", value=result.get("receipt_date") or "", key=f"date-{name}", placeholder="Not detected")
            subtotal = cols[0].text_input("Subtotal", value="" if result.get("subtotal") is None else str(result["subtotal"]), key=f"subtotal-{name}", placeholder="Not detected")
            tax = cols[1].text_input("Tax amount", value="" if result.get("tax") is None else str(result["tax"]), key=f"tax-{name}", placeholder="Not detected")
            total = cols[0].text_input("Total amount", value="" if result.get("total") is None else str(result["total"]), key=f"total-{name}", placeholder="Not detected")
            tax_percentage = cols[1].text_input("Tax percentage", value="" if result.get("tax_percentage") is None else str(result["tax_percentage"]), key=f"tax-percentage-{name}", placeholder="Not detected")
            currency = cols[0].selectbox(
                "Currency",
                ["Not detected", "USD", "EUR", "GBP", "INR", "CAD", "AUD"],
                index=(["Not detected", "USD", "EUR", "GBP", "INR", "CAD", "AUD"].index(result.get("currency")) if result.get("currency") in {"USD", "EUR", "GBP", "INR", "CAD", "AUD"} else 0),
                key=f"currency-{name}",
            )
            category = cols[1].selectbox(
                "Expense category",
                CATEGORIES,
                index=CATEGORIES.index(result["category"]) if result["category"] in CATEGORIES else CATEGORIES.index("Other"),
                key=f"category-{name}",
            )
            duplicate_id = find_duplicate_receipt(image_data)
            save_duplicate = False
            if duplicate_id is not None:
                st.warning(f"This image exactly matches saved receipt #{duplicate_id}.")
                save_duplicate = st.checkbox(
                    "Save it as a separate receipt anyway",
                    key=f"duplicate-{name}",
                )
            save_clicked = st.form_submit_button("Save reviewed receipt", type="primary")
        if save_clicked:
            try:
                if duplicate_id is not None and not save_duplicate:
                    st.error("Confirm the duplicate explicitly or remove this image.")
                    continue
                subtotal_value = _reviewed_amount(subtotal, "Subtotal")
                amount_value = _reviewed_amount(total, "Total amount")
                tax_value = _reviewed_amount(tax, "Tax amount")
                tax_percentage_value = _reviewed_tax_rate(tax_percentage)
                saved_date = _reviewed_date(receipt_date)
                updated_ocr = st.session_state.get(f"ocr-{name}", "")
                save_receipt(
                    {
                        **result,
                        "merchant": merchant.strip() or None,
                        "receipt_date": saved_date,
                        "subtotal": subtotal_value,
                        "total": amount_value,
                        "tax": tax_value,
                        "tax_percentage": tax_percentage_value,
                        "total_confidence": result.get("total_confidence"),
                        "currency": None if currency == "Not detected" else currency,
                        "category": category,
                        "ocr_text": updated_ocr,
                        "image_bytes": image_data,
                        "filename": name,
                    }
                )
                del st.session_state.processed_receipts[name]
                st.success(f"Saved **{name}**.")
                st.rerun()
            except (ValueError, TypeError) as exc:
                st.error(f"Please check the reviewed values: {exc}")


def history_page(records: list[dict[str, Any]]) -> None:
    st.markdown('<div class="eyebrow">Your saved records</div>', unsafe_allow_html=True)
    st.title("Receipt history")
    duplicates = get_duplicate_groups()
    if duplicates:
        groups = "; ".join(", ".join(f"#{receipt_id}" for receipt_id in group) for group in duplicates)
        st.warning(f"Exact-image duplicate groups: {groups}. No records were removed.")
    frame = _dataframe(records)
    if frame.empty:
        st.info("No receipts saved yet.")
        return
    filters = st.columns([2, 1, 1.3, 1, 1.7])
    query = filters[0].text_input("Search merchant or OCR text", placeholder="Search…")
    categories = ["All categories", *CATEGORIES]
    chosen_category = filters[1].selectbox("Category", categories)
    merchants = ["All merchants", *sorted({
        str(value) for value in frame["merchant"].dropna() if str(value).strip()
    })]
    chosen_merchant = filters[2].selectbox("Merchant", merchants)
    demo_filter = filters[3].selectbox("Receipt type", ["All receipts", "Your receipts", "Demo data"])
    selected_dates = filters[4].date_input("Date range", value=())
    filtered = frame.copy()
    if query.strip():
        needle = clean_text(query)
        filtered = filtered[
            filtered.apply(
                lambda row: needle in clean_text(
                    f"{row.get('merchant') or ''} {row.get('ocr_text') or ''} {row.get('filename') or ''}"
                ),
                axis=1,
            )
        ]
    if chosen_category != "All categories":
        filtered = filtered[filtered["category"] == chosen_category]
    if chosen_merchant != "All merchants":
        filtered = filtered[filtered["merchant"] == chosen_merchant]
    if isinstance(selected_dates, (list, tuple)) and selected_dates:
        start_date = selected_dates[0]
        end_date = selected_dates[-1]
        if start_date:
            filtered = filtered[filtered["receipt_date"].dt.date >= start_date]
        if end_date:
            filtered = filtered[filtered["receipt_date"].dt.date <= end_date]
    if demo_filter == "Your receipts":
        filtered = filtered[filtered["is_demo"] == 0]
    elif demo_filter == "Demo data":
        filtered = filtered[filtered["is_demo"] == 1]

    export_frame = filtered[["display_merchant", "display_date", "total", "tax", "currency", "category", "filename"]].rename(
        columns={
            "display_merchant": "merchant", "display_date": "receipt_date",
            "total": "total_amount", "tax": "tax_amount",
        }
    )
    export_col, pdf_col, _ = st.columns([1, 1, 3])
    export_col.download_button(
        "Download filtered CSV",
        data=export_receipts_csv(export_frame),
        file_name="receipt-expenses.csv",
        mime="text/csv",
        use_container_width=True,
    )
    try:
        pdf_col.download_button(
            "Download PDF report",
            data=export_receipts_pdf(filtered),
            file_name="receipt-expense-report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    except ImportError:
        pdf_col.caption("PDF export unavailable; CSV export is ready.")

    st.dataframe(
        filtered[["id", "display_merchant", "display_date", "total", "total_confidence", "currency", "category", "filename", "is_demo"]].rename(
            columns={
                "id": "ID", "display_merchant": "Merchant", "display_date": "Date",
                "total": "Amount", "currency": "Currency", "category": "Category",
                "filename": "Image", "is_demo": "Demo",
                "total_confidence": "Extraction confidence",
            }
        ),
        hide_index=True,
        use_container_width=True,
        column_config={"Demo": st.column_config.CheckboxColumn()},
    )
    st.subheader("Receipt details")
    options = {
        f"#{int(row.id)} · {row.display_merchant} · {row.display_date}": int(row.id)
        for _, row in filtered.iterrows()
    }
    selected_label = st.selectbox("Select a receipt", list(options))
    selected_id = options[selected_label]
    selected = next(row for row in records if int(row["id"]) == selected_id)
    left, right = st.columns(2)
    with left:
        st.write(f"**Merchant:** {selected.get('merchant') or 'Not detected'}")
        st.write(f"**Amount:** {_money(float(selected['total']), selected.get('currency')) if selected.get('total') is not None else 'Not detected'}")
        st.write(f"**Category:** {selected.get('category') or 'Other'}")
        st.write(f"**Date:** {selected.get('receipt_date') or 'Not detected'}")
        extraction_confidence = selected.get("total_confidence")
        st.write(
            "**Total extraction confidence:** "
            f"{extraction_confidence:.0%}" if extraction_confidence is not None
            else "**Total extraction confidence:** Not recorded"
        )
        if extraction_confidence is not None and extraction_confidence < 0.8:
            st.warning("This total needs review. Re-run OCR on the saved image or edit the receipt.")
        if selected.get("image_path") and Path(selected["image_path"]).is_file():
            st.image(selected["image_path"], caption=selected.get("filename") or "Receipt image", use_container_width=True)
        else:
            st.caption("No original image is stored for this record.")
    with right:
        st.markdown("**Extracted text**")
        st.text_area("OCR text", selected.get("ocr_text") or "", height=260, disabled=True, key=f"detail-ocr-{selected_id}")
        items = get_receipt_items(selected_id)
        if items:
            st.markdown("**Detected items**")
            st.dataframe(pd.DataFrame(items), hide_index=True, use_container_width=True)
    if selected.get("image_path") and Path(selected["image_path"]).is_file():
        if st.button("Re-run OCR on original image", key=f"reprocess-{selected_id}"):
            try:
                with st.spinner("Reprocessing the original receipt image…"):
                    st.session_state[f"reprocessed-{selected_id}"] = analyze_receipt(
                        Path(selected["image_path"]).read_bytes()
                    )
                st.rerun()
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not reprocess the saved image: {exc}")
    suggestion = st.session_state.get(f"reprocessed-{selected_id}")
    if suggestion:
        st.info("OCR suggestions are not applied automatically. Review them below before saving.")
        for warning in suggestion.get("warnings", []):
            st.warning(warning)
    edit_items_source = (
        suggestion.get("items", []) if suggestion else get_receipt_items(selected_id)
    )
    def default_text(key: str) -> Any:
        if suggestion and suggestion.get(key) is not None:
            return suggestion[key]
        return selected.get(key)

    with st.expander("Edit this receipt"):
        with st.form(f"edit-receipt-{selected_id}"):
            edit_merchant = st.text_input("Merchant", default_text("merchant") or "")
            edit_date = st.text_input("Receipt date (YYYY-MM-DD)", default_text("receipt_date") or "")
            subtotal_default = default_text("subtotal")
            tax_default = default_text("tax")
            total_default = default_text("total")
            tax_rate_default = default_text("tax_percentage")
            edit_subtotal = st.text_input("Subtotal", "" if subtotal_default is None else str(subtotal_default))
            edit_tax = st.text_input("Tax amount", "" if tax_default is None else str(tax_default))
            edit_total = st.text_input("Total amount", "" if total_default is None else str(total_default))
            edit_tax_rate = st.text_input(
                "Tax percentage", "" if tax_rate_default is None else str(tax_rate_default)
            )
            currency_default = default_text("currency")
            edit_currency = st.selectbox(
                "Currency",
                ["Not detected", "USD", "EUR", "GBP", "INR", "CAD", "AUD"],
                index=(
                    ["Not detected", "USD", "EUR", "GBP", "INR", "CAD", "AUD"].index(currency_default)
                    if currency_default in {"USD", "EUR", "GBP", "INR", "CAD", "AUD"}
                    else 0
                ),
            )
            category_default = default_text("category") or "Other"
            edit_category = st.selectbox(
                "Expense category",
                CATEGORIES,
                index=CATEGORIES.index(category_default),
            )
            edit_items = st.text_area(
                "Items (one per line: description | amount)",
                "\n".join(
                    f"{item['description']} | {item['amount'] if item['amount'] is not None else ''}"
                    for item in edit_items_source
                ),
            )
            edit_ocr = st.text_area(
                "Raw OCR text",
                suggestion.get("ocr_text", selected.get("ocr_text") or "")
                if suggestion else selected.get("ocr_text") or "",
            )
            edit_clicked = st.form_submit_button("Save receipt edits", type="primary")
        if edit_clicked:
            try:
                updated_items = []
                for item_line in edit_items.splitlines():
                    if not item_line.strip():
                        continue
                    description, separator, item_amount = item_line.partition("|")
                    if not separator or not description.strip():
                        raise ValueError("Each item must use: description | amount")
                    updated_items.append({
                        "description": description.strip(),
                        "amount": _reviewed_amount(item_amount, "Item amount"),
                    })
                update_receipt(
                    selected_id,
                    {
                        "merchant": edit_merchant.strip() or None,
                        "receipt_date": _reviewed_date(edit_date),
                        "subtotal": _reviewed_amount(edit_subtotal, "Subtotal"),
                        "tax": _reviewed_amount(edit_tax, "Tax amount"),
                        "total": _reviewed_amount(edit_total, "Total amount"),
                        "tax_percentage": _reviewed_tax_rate(edit_tax_rate),
                        "currency": None if edit_currency == "Not detected" else edit_currency,
                        "category": edit_category,
                        "total_confidence": 1.0,
                        "ocr_text": edit_ocr,
                        "extraction_text": (
                            suggestion.get("extraction_text", edit_ocr)
                            if suggestion else selected.get("extraction_text") or edit_ocr
                        ),
                        "ocr_confidence": (
                            suggestion.get("ocr_confidence")
                            if suggestion else selected.get("ocr_confidence")
                        ),
                        "items": updated_items,
                    },
                )
                st.session_state.pop(f"reprocessed-{selected_id}", None)
                st.success("Receipt updated.")
                st.rerun()
            except (ValueError, TypeError, InvalidOperation) as exc:
                st.error(f"Please check the edited values: {exc}")
    if st.button("Delete selected receipt", type="secondary"):
        delete_receipt(selected_id)
        st.success("Receipt deleted.")
        st.rerun()


def analytics_page(records: list[dict[str, Any]]) -> None:
    st.markdown('<div class="eyebrow">Patterns and trends</div>', unsafe_allow_html=True)
    st.title("Analytics")
    frame = _dataframe(records)
    if frame.empty or frame["total"].dropna().empty:
        st.info("Add receipts with detected or reviewed amounts to explore analytics.")
        return
    valid = _currency_frame(frame.dropna(subset=["total"]))
    top = pd.concat(
        [group.nlargest(10, "total") for _, group in valid.groupby("display_currency")],
        ignore_index=True,
    ).sort_values("total")
    first, second = st.columns(2)
    with first:
        st.subheader("Monthly spending trend")
        dated = valid.dropna(subset=["receipt_date"]).copy()
        if not dated.empty:
            dated["month"] = dated["receipt_date"].dt.to_period("M").astype(str)
            monthly = dated.groupby(["month", "display_currency"], as_index=False)["total"].sum()
            fig = px.bar(monthly, x="month", y="total", color="display_currency", labels={"month": "", "total": "Amount", "display_currency": "Currency"}, text_auto=".2s")
            st.plotly_chart(_chart_layout(fig), use_container_width=True)
        else:
            _show_empty_chart("Add receipt dates to see monthly trends.")
    with second:
        st.subheader("Category breakdown")
        categories = valid.groupby(["category", "display_currency"], as_index=False)["total"].sum().sort_values("total", ascending=False)
        fig = px.bar(categories, x="total", y="category", color="display_currency", orientation="h", labels={"total": "Amount", "category": "", "display_currency": "Currency"})
        st.plotly_chart(_chart_layout(fig), use_container_width=True)

    third, fourth = st.columns(2)
    with third:
        st.subheader("Merchant spending")
        merchants = valid.assign(merchant=valid["display_merchant"]).groupby(
            ["merchant", "display_currency"], as_index=False
        )["total"].sum()
        merchants = pd.concat(
            [group.nlargest(10, "total") for _, group in merchants.groupby("display_currency")],
            ignore_index=True,
        )
        fig = px.bar(merchants.sort_values("total"), x="total", y="merchant", color="display_currency", orientation="h", labels={"total": "Amount", "merchant": "", "display_currency": "Currency"})
        st.plotly_chart(_chart_layout(fig), use_container_width=True)
    with fourth:
        st.subheader("Top 10 expenses")
        fig = px.bar(
            top,
            x="total",
            y="display_merchant",
            orientation="h",
            color="category",
            hover_data=["display_date", "display_currency"],
            labels={"total": "Amount", "display_merchant": "Merchant", "display_date": "Date", "display_currency": "Currency"},
        )
        st.plotly_chart(_chart_layout(fig), use_container_width=True)

    fifth, sixth = st.columns(2)
    with fifth:
        st.subheader("Daily spending")
        daily = valid.dropna(subset=["receipt_date"]).groupby(
            ["receipt_date", "display_currency"], as_index=False
        )["total"].sum()
        if not daily.empty:
            fig = px.line(daily, x="receipt_date", y="total", color="display_currency", markers=True, labels={"receipt_date": "Date", "total": "Amount", "display_currency": "Currency"})
            st.plotly_chart(_chart_layout(fig), use_container_width=True)
        else:
            _show_empty_chart("Add receipt dates to see daily spending.")
    with sixth:
        st.subheader("Expense distribution")
        fig = px.histogram(valid, x="total", color="display_currency", nbins=16, labels={"total": "Receipt amount", "count": "Receipts", "display_currency": "Currency"})
        st.plotly_chart(_chart_layout(fig), use_container_width=True)

    st.subheader("Monthly comparison")
    dated = valid.dropna(subset=["receipt_date"]).copy()
    if dated.empty:
        _show_empty_chart("Add receipt dates to compare months.")
    else:
        dated["month"] = dated["receipt_date"].dt.to_period("M").astype(str)
        comparison = dated.groupby(["month", "display_currency"], as_index=False).agg(
            spending=("total", "sum"),
            receipts=("id", "count"),
            average=("total", "mean"),
        )
        st.dataframe(comparison.sort_values("month", ascending=False), hide_index=True, use_container_width=True)


def assistant_page(records: list[dict[str, Any]]) -> None:
    st.markdown('<div class="eyebrow">Answers from your own receipts</div>', unsafe_allow_html=True)
    st.title("AI expense assistant")
    st.caption("Local TF-IDF retrieval finds relevant saved receipts. Answers and evidence are based only on your records.")
    suggestions = [
        "How much did I spend on food?",
        "What are my highest expenses?",
        "Which merchant received the most money?",
        "Show my recent expenses",
    ]
    buttons = st.columns(4)
    selected_question = None
    for index, question in enumerate(suggestions):
        if buttons[index].button(question, key=f"suggest-{index}", use_container_width=True):
            selected_question = question
    with st.form("assistant-question"):
        typed_question = st.text_input("Ask about your spending", placeholder="e.g. How much did I spend last month?")
        submitted = st.form_submit_button("Ask", type="primary")
    question = selected_question or (typed_question if submitted else "")
    if question:
        result = answer_question(question, records)
        st.markdown(f"**You asked:** {question}")
        st.success(result["answer"])
        if result["receipts"]:
            st.markdown("**Supporting receipts retrieved from your database**")
            evidence = pd.DataFrame([
                {
                    "ID": row.get("id"),
                    "Merchant": row.get("merchant") or "Not detected",
                    "Date": row.get("receipt_date") or "Not detected",
                    "Amount": row.get("total"),
                    "Category": row.get("category"),
                    "Relevance": f"{row.get('retrieval_score', 0):.0%}",
                }
                for row in result["receipts"]
            ])
            st.dataframe(evidence, hide_index=True, use_container_width=True)
    if not records:
        st.info("The assistant has no receipts to search yet.")


def _sample_records() -> list[dict[str, Any]]:
    today = date.today()
    samples = [
        ("Harbor Cafe", "Food", "coffee breakfast croissant", 14.80, 1.12, 0),
        ("Green Market", "Groceries", "produce milk bread eggs groceries", 63.42, 4.77, 2),
        ("Metro Transit", "Transport", "monthly transit pass", 32.00, 0.00, 5),
        ("Northside Pharmacy", "Healthcare", "prescription vitamins pharmacy", 21.35, 1.60, 9),
        ("City Books", "Education", "notebook study guide bookstore", 28.95, 2.17, 15),
        ("Sunset Cinema", "Entertainment", "movie tickets refreshments", 37.50, 2.81, 21),
        ("Cloudline Mobile", "Bills", "wireless monthly service bill", 49.00, 0.00, 33),
        ("Trailside Outfitters", "Shopping", "walking shoes outdoor gear", 89.99, 6.75, 43),
        ("North Bay Hotel", "Travel", "hotel room travel stay", 156.00, 11.70, 57),
        ("Daily Table", "Food", "lunch sandwich salad", 18.25, 1.37, 68),
    ]
    results = []
    for merchant, category, text, amount, tax, days_ago in samples:
        record_date = today.fromordinal(today.toordinal() - days_ago)
        results.append({
            "merchant": merchant,
            "receipt_date": record_date.isoformat(),
            "total": amount,
            "tax": tax,
            "currency": "USD",
            "category": category,
            "filename": f"DEMO DATA - {merchant}",
            "ocr_text": f"DEMO DATA\n{merchant}\n{text}\nTax {tax:.2f}\nTotal {amount:.2f}",
            "is_demo": True,
        })
    return results


def settings_page() -> None:
    st.markdown('<div class="eyebrow">Your data, your device</div>', unsafe_allow_html=True)
    st.title("Settings")
    st.write("Receipt images, OCR text, and expense records are stored locally in SQLite.")
    st.code(f"Database: {DATABASE_PATH}\nImage storage: {UPLOAD_DIR}", language="text")
    st.subheader("Expense classifiers")
    st.caption(
        "TF-IDF + Logistic Regression and a CPU-friendly MLP neural network are trained locally. "
        "The saved model artifact contains built-in training examples, not receipt OCR text."
    )
    st.code(f"Model file: {MODEL_PATH}", language="text")
    if st.button("Evaluate classifiers on held-out examples"):
        with st.spinner("Training and evaluating classifiers…"):
            reports = evaluate_classifiers()
        st.caption(
            "Metrics below are measured on a held-out split of built-in reference examples; "
            "they are not measured accuracy on your receipts."
        )
        for model_name, report in reports.items():
            st.markdown(f"**{model_name.replace('_', ' ').title()}** · {report['test_samples']} test examples")
            st.dataframe(
                {
                    "Metric": ["Precision (macro)", "Recall (macro)", "F1 (macro)"],
                    "Score": [report["precision"], report["recall"], report["f1"]],
                },
                hide_index=True,
                use_container_width=True,
            )
            st.markdown("Confusion matrix (rows = actual, columns = predicted)")
            st.dataframe(
                pd.DataFrame(
                    report["confusion_matrix"],
                    index=report["labels"],
                    columns=report["labels"],
                ),
                use_container_width=True,
            )
    st.subheader("Demo data")
    st.markdown(
        '<div class="demo-note"><strong>DEMO DATA</strong> is synthetic and clearly labeled. It is not OCR output from real receipts. You can remove it at any time.</div>',
        unsafe_allow_html=True,
    )
    if st.button("Load clearly labeled demo data", type="primary"):
        existing_demo = [row for row in get_receipts() if row.get("is_demo")]
        if existing_demo:
            st.info("Demo data is already loaded.")
        else:
            for sample in _sample_records():
                save_receipt(sample)
            st.success("Loaded 10 clearly labeled DEMO DATA records.")
            st.rerun()
    if st.button("Delete demo data"):
        count = delete_demo_receipts()
        st.success(f"Deleted {count} demo receipt(s).")
        st.rerun()
    st.divider()
    st.subheader("Delete all saved receipts")
    st.warning("This permanently removes all receipt records and locally stored receipt images.")
    if st.button("Delete all receipts", type="secondary"):
        st.session_state.confirm_delete_all = True
    if st.session_state.get("confirm_delete_all"):
        st.error("Confirm permanent deletion?")
        confirm, cancel = st.columns(2)
        if confirm.button("Yes, delete everything", type="primary"):
            count = delete_all_receipts()
            st.session_state.confirm_delete_all = False
            st.success(f"Deleted {count} receipt(s).")
            st.rerun()
        if cancel.button("Cancel"):
            st.session_state.confirm_delete_all = False
            st.rerun()


PAGES = {
    "Dashboard": dashboard_page,
    "Upload Receipts": upload_page,
    "Receipt History": history_page,
    "Analytics": analytics_page,
    "AI Expense Assistant": assistant_page,
}

with st.sidebar:
    st.markdown("## 🧾 Smart Receipt")
    st.caption("Private, local expense tracking")
    page = st.radio(
        "Navigation",
        [*PAGES, "Settings"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"**{len(_records())}** saved receipt(s)")
    st.caption("OCR, classifiers, and receipt data stay on this device.")

records = _records()
if any(row.get("is_demo") for row in records):
    st.markdown(
        '<div class="demo-note"><strong>DEMO DATA loaded.</strong> Synthetic example receipts are included in totals and charts until deleted in Settings.</div>',
        unsafe_allow_html=True,
    )

if page == "Settings":
    settings_page()
else:
    PAGES[page](records)

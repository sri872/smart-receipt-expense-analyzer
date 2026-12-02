# Smart Receipt & Expense Analyzer

A local Streamlit app for reviewing receipt OCR, categorizing expenses, visualizing spending, and asking questions grounded in your saved receipts.

## Features

- Upload and review multiple JPG/JPEG/PNG receipts before saving.
- Dashboard, weekly/monthly analytics, searchable receipt history, and CSV/PDF exports.
- Editable receipt fields, item lines, category, currency, and OCR text.
- SQLite persistence, schema migrations, exact-image duplicate detection, and receipt deletion/editing.
- Local expense assistant that retrieves saved receipts and grounds answers in their recorded values.

## Technology stack

- Python 3.10+
- Streamlit for the web interface
- OpenCV, NumPy, and Pillow for image decoding, quality assessment, orientation handling, and preprocessing
- EasyOCR for local text recognition
- pandas and scikit-learn for tabular data, TF-IDF, Logistic Regression, and the MLP neural network
- SQLite for local receipt persistence
- Plotly for charts
- ReportLab for PDF exports

## CV, OCR, NLP, ML, DL, and RAG

- **Computer vision (CV):** EXIF orientation correction, perspective and deskew correction, grayscale conversion, contrast enhancement, denoising, thresholding, and image-quality diagnostics.
- **OCR:** EasyOCR recognizes receipt text and confidence values. Raw OCR is preserved independently from the refined extraction text; targeted crop recognition helps resolve currency-symbol/amount confusion.
- **NLP and extraction:** Receipt text is normalized and parsed for merchant, date, line items, prices, tax, currency, and totals. Amounts use decimal arithmetic. Uncertain or missing totals are surfaced for review rather than silently corrected or invented.
- **Traditional ML:** A TF-IDF + Logistic Regression pipeline classifies expenses into the supported categories and can use reviewed category corrections during training.
- **Deep learning:** A small CPU-friendly scikit-learn `MLPClassifier` is trained and persisted separately from Logistic Regression. Both models have prediction and held-out evaluation support.
- **RAG assistant:** TF-IDF ranks locally saved receipt text for relevant context; structured questions use SQLite receipt fields and currency-aware arithmetic. Answers return supporting receipt references and do not call a hosted LLM.

The built-in classifier evaluation uses a small set of hand-authored examples. Its metrics are not a measure of accuracy on real-world receipts.

## Run locally

Python 3.10+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run.sh
```

Open [http://localhost:8502](http://localhost:8502). If that port is in use, set `PORT` before running `./run.sh`. The script binds Streamlit to all interfaces; do not expose it to an untrusted network.

On the first OCR request, EasyOCR may download its pretrained English recognition model. OCR and all subsequent processing run locally; no paid API or API key is used. Sample/demo records are synthetic, are explicitly marked, and are not represented as OCR output.

## Data locations

By default, SQLite is stored at `data/expenses.db` and receipt images at `data/uploads/`. Override them with `RECEIPT_DB_PATH`, `RECEIPT_UPLOAD_DIR`, and `RECEIPT_DATA_DIR`.

Local data, receipt images, and generated classifier models are excluded from Git. The app does not currently encrypt its database or provide user authentication; keep the local data private and use the app only on a trusted network.

## Screenshots

No screenshots are included yet. Add only sanitized UI screenshots here; do not include receipt images, OCR text, merchant transaction details, or other personal data.

## Limitations

- OCR quality depends on image quality, receipt layout, and supported language/model availability.
- The default classifiers are trained on a small built-in text corpus; their predictions and confidence values are not production accuracy guarantees.
- The assistant is local TF-IDF retrieval plus structured receipt queries, not a general-purpose generative language model.
- Spending totals are kept separate by currency; no exchange-rate conversion is performed.
- The application has no authentication or database encryption. Keep it on a trusted network and protect the local data directory.

## Tests

```bash
python -m pytest -q
```

Tests cover SQLite persistence/migrations/editing/duplicate checks, EXIF rotation, CSV/PDF exports, receipt parsing, both classifiers and held-out evaluation, and RAG retrieval/answers. A real-image Domino's regression test runs when its private local image is present; receipt images are intentionally not included in this repository. EasyOCR loads its pretrained model lazily when an image is processed.

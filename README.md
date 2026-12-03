# Smart Receipt & Expense Analyzer

A local-first Streamlit app for reviewing receipt OCR, categorizing expenses, visualizing spending, and asking questions grounded in saved receipts.

## Features

- Upload and review JPG/JPEG/PNG images and PDF receipts before saving. PDFs use embedded text when available and the local OCR pipeline for scanned pages; multi-page PDFs are supported and the original file is retained.
- Dashboard, weekly/monthly analytics, searchable receipt history, and CSV/PDF exports.
- Editable receipt fields, item lines, category, currency, and OCR text.
- SQLite persistence, schema migrations, exact-image duplicate detection, and receipt deletion/editing.
- Local expense assistant that retrieves saved receipts and grounds answers in their recorded values.
- Monthly category/overall budgets, with spending, remaining and over-budget totals kept separate by currency.
- Monthly spending estimates when at least three complete months of history exist for a currency.
- Optional Frankfurter rate lookup with a timestamped SQLite cache and stale-cache offline fallback; conversion estimates never change saved receipts.
- In-app AES-GCM authenticated, encrypted backup downloads; staged restore validates archive limits, checksums, SQLite integrity and foreign keys before replacement.
- Local account setup and sign-in, persistent login throttling, and 30-minute idle session expiry.
- Review-only anomaly and receipt-integrity indicators, plus product price comparisons where product names, package sizes, dates and currencies are comparable.

## Technology stack

- Python 3.12 (3.12.3 used for current verification)
- Streamlit for the web interface
- OpenCV, NumPy, and Pillow for image decoding, quality assessment, orientation handling, and preprocessing
- EasyOCR for local text recognition
- pandas and scikit-learn for tabular data, word/character TF-IDF, Logistic Regression, Linear SVM, ComplementNB, and MLP evaluation
- SQLite for local receipt persistence
- Plotly for charts
- ReportLab for PDF exports
- PyMuPDF for PDF text extraction and page rendering
- `cryptography` AES-GCM for encrypted backup archives

## CV, OCR, NLP, ML, DL, and RAG

- **Computer vision (CV):** EXIF orientation correction, perspective and deskew correction, grayscale conversion, contrast enhancement, denoising, thresholding, and image-quality diagnostics.
- **OCR:** EasyOCR recognizes receipt text and confidence values. Raw OCR is preserved independently from the refined extraction text; targeted crop recognition helps resolve currency-symbol/amount confusion.
- **NLP and extraction:** Receipt text is normalized and parsed for merchant, date, line items, prices, tax, currency, and totals. Amounts use decimal arithmetic. Uncertain or missing totals are surfaced for review rather than silently corrected or invented.
- **Traditional ML:** The active classifier uses combined word and character TF-IDF features with a Linear SVM. Reviewed category corrections are stored separately from expenses and can be used as training feedback.
- **Classifier comparison:** MLP, Logistic Regression, Linear SVM and ComplementNB are compared with word, character and combined TF-IDF features. Thirty hyperparameter/configuration candidates are selected using validation macro F1. The selected Linear SVM is persisted as primary; Logistic Regression remains the comparison model.
- **RAG assistant:** TF-IDF ranks locally saved receipt text for relevant context; structured questions use SQLite receipt fields and currency-aware arithmetic. Answers return supporting receipt references and do not call a hosted LLM.

The built-in corpus contains 752 hand-authored synthetic examples across 14 classes. The split is by original example before 33 training-only keyword examples are added: 525 training sources, 76 validation sources, and 151 untouched test sources. No augmentation is applied. The selected combined word/character TF-IDF Linear SVM (C=0.5) scored macro precision 0.916, macro recall 0.878, macro F1 0.884, and weighted F1 0.904 on the untouched test partition after selection by validation macro F1 (0.809). These results measure performance on this synthetic corpus only, not accuracy on real receipts. The corpus is imbalanced (26 Groceries versus 90 Personal Care examples). Runtime evidence scores are not calibrated probabilities; low evidence and model disagreement are flagged for review.

## Run locally

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run.sh
```

Open [http://localhost:8502](http://localhost:8502). If that port is in use, set `PORT` before running `./run.sh`. The launcher binds to `127.0.0.1` by default; `STREAMLIT_ADDRESS` can override the bind address.

On the first OCR request, EasyOCR may download its pretrained English recognition model. OCR and all subsequent processing run locally; no paid API or API key is used. Sample/demo records are synthetic, are explicitly marked, and are not represented as OCR output.

## Data locations

By default, SQLite is stored at `data/expenses.db` and receipt images at `data/uploads/`. Override them with `RECEIPT_DB_PATH`, `RECEIPT_UPLOAD_DIR`, and `RECEIPT_DATA_DIR`.

Local data, receipt images, generated classifier models, and backups are excluded from Git. The app provides a single local account using salted scrypt password hashing, persistent five-failure/15-minute lockout, and 30-minute idle session expiry. New downloadable `.srb` backup files are encrypted with AES-256-GCM and a scrypt-derived key; the app does not store the passphrase. Legacy ZIP backups and the automatic pre-model-promotion restore point are plaintext archives; keep them on the protected local device and do not transfer them as confidential backups. The live SQLite database and receipt images are plaintext; new files are created owner-only where supported. Check and restrict permissions when using an existing or custom data directory. SQLite is not encrypted by this application. Use macOS FileVault or equivalent device encryption for local database, images, and plaintext recovery archives.

## Screenshots

No screenshots are included. UI screenshots are intentionally excluded from this repository unless separately reviewed and approved for public distribution.

## Limitations

- OCR quality depends on image quality, receipt layout, and supported language/model availability.
- The default classifiers are trained on a small built-in text corpus; their predictions and confidence values are not production accuracy guarantees.
- The assistant is local TF-IDF retrieval plus structured receipt queries, not a general-purpose generative language model.
- Spending totals and budgets are kept separate by currency. Exchange conversion is an optional reference-rate estimate and never rewrites the source amount.
- Forecasts require three complete months per currency and show a descriptive range, not a confidence interval. Where four consecutive recorded months exist, Analytics also reports a historical one-month walk-forward mean absolute error (MAE). Missing months, seasonality and irregular spending are not modeled, and a short backtest is not a guarantee of future accuracy.
- Restore requires explicit confirmation, authenticates encrypted backup files, validates checksums, archive sizes/paths, SQLite integrity and foreign keys, stages files, and retains a pre-restore safety copy.
- Classifier evidence scores are uncalibrated; low evidence and model disagreement are flagged for review.
- The live SQLite database and receipt images are not encrypted by the application. Encrypted downloadable backup files do not change this limitation.
- Sentence Transformer embeddings and hosted generative AI are not implemented; the assistant uses local TF-IDF retrieval and structured SQLite queries.
- Language selection is configurable, but non-English OCR accuracy has not been verified.
- Anomaly analysis and product price trends require sufficient historical transaction and matching item data; the application abstains when that history is insufficient.
- Full browser automation was not run; UI workflows were exercised with Streamlit AppTest.

## Tests

```bash
python -m pytest -q
```

The test suite includes synthetic receipt image and PDF fixtures generated by the tests; it does not require personal files from `data/uploads/`. OCR regression tests use the local EasyOCR model, which may need to be downloaded on the first OCR run. The model is managed by EasyOCR and is not included in the repository.

Test counts are not a fixed project property and are intentionally not advertised here. Run the command above in the current checkout to see fresh pass, failure, and skip counts. Test results depend on Python/dependency versions and whether the EasyOCR model is available.

## Security documentation

See [Security and Data Protection](docs/SECURITY_AND_DATA_PROTECTION.md) for backup encryption, passphrase recovery/rotation, restore safeguards, and the remaining live-database encryption limitation.

# Smart Receipt & Expense Analyzer

A Python-based, local-first expense management application that converts receipt images and PDFs into structured financial records using Computer Vision, Optical Character Recognition (OCR), Machine Learning (ML), Natural Language Processing (NLP), and Retrieval-Augmented Generation (RAG).

The application helps users scan receipts, extract financial information, organize expenses, track budgets, analyze spending patterns, and ask questions about their saved financial records.

## Project Overview

Smart Receipt & Expense Analyzer reduces manual expense tracking by processing receipt images and PDF documents.

Users can upload receipts, review extracted information, correct recognition errors, save records locally, and view their financial information through an interactive Streamlit dashboard.

The application prioritizes local processing, data privacy, transparent calculations, and simple expense management.

## Key Features

### 1. Dashboard
- View total receipts and recorded expenses.
- Monitor overall spending.
- View expense summaries and category breakdowns.
- Access important financial information through charts and visualizations.

### 2. Upload Receipts
- Upload JPG, JPEG, PNG, and PDF receipts.
- Process receipt images using OpenCV.
- Extract text using EasyOCR.
- Extract merchant names, dates, amounts, taxes, currencies, and purchased items where recognizable.
- Review and correct extracted information before saving.
- Detect potential duplicate receipts.
- Support multi-page PDF processing.

### 3. Receipt History
- View previously saved receipts.
- Search and filter receipt records.
- View individual receipt details.
- Edit receipt information and purchased items.
- Delete unwanted receipt records.
- Maintain locally stored receipt history.

### 4. Expense Analytics
- View total spending.
- Analyze category-wise expenses.
- Explore merchant-wise spending.
- View weekly and monthly spending trends.
- Visualize expense information through charts.
- Keep different currencies separate during financial calculations.

### 5. Budget Management
- Create monthly budgets.
- Set overall or category-specific spending limits.
- Track actual spending against budgets.
- Calculate remaining budget.
- Identify when spending exceeds a configured limit.
- Edit and delete saved budgets.
- Maintain separate budget calculations for different currencies.

### 6. AI Expense Assistant
- Ask questions about saved receipts and expenses.
- Retrieve relevant receipt information.
- Answer supported questions about spending, merchants, and categories.
- Use structured SQLite queries for financial calculations.
- Provide answers grounded in locally stored receipt records.

The assistant uses local retrieval and structured database queries rather than requiring a hosted generative AI service.

### 7. Data Export and Backup
- Export expense information to CSV.
- Generate PDF expense reports.
- Create encrypted downloadable backups.
- Restore supported backups with validation safeguards.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| User Interface | Streamlit |
| Computer Vision | OpenCV |
| OCR | EasyOCR |
| Image Processing | Pillow, NumPy |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, text preprocessing |
| Deep Learning | Multi-Layer Perceptron (MLP) |
| RAG | TF-IDF retrieval and structured SQLite queries |
| Database | SQLite |
| Visualization | Plotly |
| PDF Processing | PyMuPDF |
| PDF Generation | ReportLab |
| Backup Encryption | Cryptography, AES-GCM |
| Testing | Pytest |
| Version Control | Git and GitHub |

## AI and Data Processing Modules

### Computer Vision (CV)
OpenCV is used for receipt image processing and enhancement.

Implemented processing includes:
- Image orientation correction.
- Grayscale conversion.
- Contrast enhancement.
- Image denoising.
- Thresholding.
- Deskew and perspective correction.
- Image-quality assessment.

### Optical Character Recognition (OCR)
EasyOCR is used to recognize text from receipt images.

The OCR pipeline supports:
- Text extraction.
- Recognition confidence values.
- Receipt information extraction.
- Financial field validation.
- Review and correction of uncertain results.

OCR accuracy depends on image quality, receipt layout, and supported language availability.

### Natural Language Processing (NLP)
NLP techniques process receipt text and transaction descriptions.

Applications include:
- Text cleaning and normalization.
- Merchant and item information extraction.
- Keyword processing.
- TF-IDF feature extraction.
- Expense description processing.

### Machine Learning (ML)
Scikit-learn is used for automatic expense categorization.

The project includes:
- Logistic Regression.
- Linear Support Vector Machine (Linear SVM).
- Complement Naive Bayes.
- TF-IDF word and character features.
- Model evaluation and category prediction.

Low-confidence or uncertain predictions can be reviewed rather than automatically treated as correct.

### Deep Learning (DL)
The project includes a Multi-Layer Perceptron (MLP) classifier as part of its model comparison and evaluation workflow.

### Retrieval-Augmented Generation (RAG)
The local expense assistant uses retrieval techniques to find relevant saved receipt information.

Its workflow includes:
1. Receive a user's expense-related question.
2. Retrieve relevant receipt information using TF-IDF.
3. Use structured SQLite queries for supported financial questions.
4. Calculate answers using stored financial records.
5. Return answers grounded in available receipt information.

The assistant does not require a hosted LLM or paid API.

## System Architecture

```text
                 USER
                   |
                   v
           STREAMLIT INTERFACE
                   |
          +--------+---------+
          |                  |
          v                  v
     DASHBOARD          UPLOAD RECEIPTS
                             |
                             v
                     RECEIPT IMAGE/PDF
                             |
                             v
                    COMPUTER VISION
                         OpenCV
                             |
                             v
                    OCR EXTRACTION
                        EasyOCR
                             |
                             v
                  INFORMATION EXTRACTION
                             |
                             v
                    NLP AND VALIDATION
                             |
                             v
                   EXPENSE CLASSIFICATION
                      Scikit-learn
                             |
                             v
                     SQLITE DATABASE
                             |
             +---------------+---------------+
             |               |               |
             v               v               v
         ANALYTICS         BUDGETS       RECEIPT HISTORY
             |
             v
       FINANCIAL REPORTS

                 LOCAL RAG
                     |
                     v
             AI EXPENSE ASSISTANT
```

## Installation and Setup

### Requirements
- Python 3.12 recommended.
- Git.
- pip.
- macOS, Linux, or Windows.
- Internet access for initial dependency installation and optional online services.

### 1. Clone the Repository

```bash
git clone https://github.com/sri872/smart-receipt-expense-analyzer.git
```

### 2. Open the Project Directory

```bash
cd smart-receipt-expense-analyzer
```

### 3. Create a Virtual Environment

```bash
python3.12 -m venv .venv
```

### 4. Activate the Environment

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Application

```bash
chmod +x run.sh
./run.sh
```

Open the application in your browser:

http://127.0.0.1:8502

The launcher uses the local loopback address `127.0.0.1` and defaults to port `8502`. If the port is already occupied, configure a different port using the supported `PORT` environment variable.

No username or password is required.

## Data Storage

The application uses SQLite for local data storage.

Default locations:

```text
data/
├── expenses.db
├── uploads/
└── models/
```

The application supports configurable data paths through environment variables:

- `RECEIPT_DB_PATH`
- `RECEIPT_UPLOAD_DIR`
- `RECEIPT_DATA_DIR`

Receipt images, databases, generated models, and personal financial records should not be committed to the public GitHub repository.

## Privacy and Security

The application is designed for local-first expense management.

- Receipt processing is performed locally.
- Financial records are stored in SQLite.
- Receipt images are stored locally.
- The expense assistant uses local retrieval and database queries.
- Encrypted downloadable backups use AES-GCM encryption.
- Backup restoration includes validation and integrity checks.
- External currency-rate services are optional.

The live SQLite database and receipt images are not encrypted by the application. Users should protect their devices and maintain secure backups.

## Testing

The project uses Pytest for automated testing.

Run the complete test suite:

```bash
python -m pytest -v
```

For a concise test summary:

```bash
python -m pytest -q
```

Testing covers receipt processing, OCR, expense classification, database operations, duplicate detection, analytics, budgets, retrieval, exports, and other application functionality.

Test results may vary depending on the installed dependencies and availability of the local OCR model.

## Limitations

- OCR accuracy depends on receipt image quality and layout.
- Some extracted receipt information may require manual correction.
- Expense classification depends on the available training data.
- Model evidence scores are not calibrated probabilities.
- The expense assistant is limited to supported queries and stored receipt information.
- Currency conversion depends on available exchange-rate data.
- The application is intended for expense management and educational demonstration, not as a replacement for professional accounting or tax software.

## Project Status

**Project:** Smart Receipt & Expense Analyzer

**Repository:** https://github.com/sri872/smart-receipt-expense-analyzer

**Application:** Python and Streamlit

**Architecture:** Modular, local-first expense management system.

The application provides receipt processing, OCR extraction, expense classification, receipt history, analytics, budget management, local expense question answering, and data export.

## Author

**Developed as a Computer Science and Engineering project.**

GitHub: https://github.com/sri872

---

*Smart Receipt & Expense Analyzer — Turning receipt images into organized and understandable expense information.*

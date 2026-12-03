# Smart Receipt & Expense Analyzer

An intelligent receipt management and expense analysis application built with **Computer Vision, Optical Character Recognition (OCR), Machine Learning, Natural Language Processing (NLP), and Retrieval-Augmented Generation (RAG)**.

The application is designed to extract information from receipt images, organize expenses, classify transactions, analyze spending patterns, and answer questions using locally stored receipt data.

---

## Project Overview

**Smart Receipt & Expense Analyzer** simplifies expense tracking by converting receipt images into structured financial records.

Instead of manually entering every transaction, users can upload a receipt image and let the application process it using image processing and OCR. Extracted information can then be reviewed, classified, stored, analyzed, and retrieved through the application's dashboard and assistant.

The project follows a **hybrid architecture**:

- Local processing for receipt images, OCR, machine learning, and database operations.
- Internet connectivity for currency exchange rates when enabled.
- Optional AI integration for enhanced natural-language responses, subject to user consent.

## Key Features

### 1. Receipt Image Processing

- Upload receipt images.
- Image preprocessing using OpenCV.
- Image enhancement for improved text recognition.
- Receipt text extraction using EasyOCR.
- Extraction of merchant, date, amounts, currency, and purchased items where recognizable.
- Review and correction of extracted information.

### 2. Optical Character Recognition (OCR)

- Extract text from receipt images.
- Process common receipt layouts.
- Identify important financial information.
- Handle common OCR recognition errors through validation and correction.
- Preserve extracted text and structured receipt information for further processing.

OCR accuracy depends on image quality, receipt layout, language support, and text clarity.

### 3. Machine Learning-Based Expense Classification

The application uses machine learning to categorize expenses based on transaction information.

Models include:

- Logistic Regression
- Multi-Layer Perceptron (MLP)
- TF-IDF text feature extraction

The classification system can help organize expenses into categories such as food, groceries, transportation, shopping, and other spending groups.

Predictions are intended to assist expense organization and should be reviewed when confidence is low.

### 4. Natural Language Processing (NLP)

NLP techniques help process extracted receipt text and transaction descriptions.

Applications include:

- Text cleaning and normalization.
- Keyword and merchant information extraction.
- Expense description processing.
- Feature extraction for machine learning.
- Natural-language retrieval of stored expense information.

### 5. Retrieval-Augmented Generation (RAG)

The project includes a receipt-focused retrieval system that uses locally stored financial information.

The retrieval workflow is designed to:

1. Retrieve relevant receipt records.
2. Search transaction descriptions and extracted information.
3. Execute structured database queries when appropriate.
4. Generate answers grounded in available receipt data.

The existing local retrieval implementation uses TF-IDF and structured SQLite queries. Optional generative AI integration is a planned extension and must remain disabled unless explicitly configured by the user.

### 6. Expense Dashboard and Analytics

The dashboard provides an overview of recorded expenses.

Planned and existing analytical capabilities include:

- Total recorded expenses.
- Expense category breakdown.
- Merchant-wise spending.
- Spending trends.
- Transaction history.
- Currency-aware expense summaries.
- Visual analytics and charts.

### 7. Currency Management

The application is designed to support multiple currencies.

The hybrid upgrade plans to introduce:

- Internet-based exchange-rate retrieval.
- Exchange-rate caching.
- Exchange-rate source and retrieval timestamps.
- INR as a configurable reporting currency.
- Preservation of original transaction amounts and currencies.

**Important:** Currency conversion must use an available, timestamped exchange rate. The application must not silently treat different currencies as equivalent or invent missing exchange rates.

### 8. Expense Management

- Store receipt records locally.
- Review and edit extracted information.
- Maintain transaction history.
- Detect potential duplicate receipts.
- Organize expenses by category and merchant.
- Export financial records.

### 9. Data Export

Supported export functionality includes:

- CSV reports.
- PDF reports.

Exports help users review and maintain records outside the application.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| User Interface | Streamlit |
| Computer Vision | OpenCV |
| OCR | EasyOCR |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, text preprocessing |
| Deep Learning | MLP-based classifier |
| Retrieval | TF-IDF, structured retrieval |
| Database | SQLite |
| Visualization | Plotly |
| PDF Generation | ReportLab |
| Testing | Pytest |
| Version Control | Git and GitHub |

## System Architecture

The application follows a modular architecture.

```text
                 USER
                   |
                   v
          STREAMLIT INTERFACE
                   |
                   v
          RECEIPT IMAGE UPLOAD
                   |
                   v
          COMPUTER VISION
                OpenCV
                   |
                   v
          OPTICAL CHARACTER
             RECOGNITION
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
          Logistic Regression
                  MLP
                   |
                   v
          LOCAL SQLITE DATABASE
                   |
          +--------+--------+
          |                 |
          v                 v
     ANALYTICS          LOCAL RAG
          |                 |
          v                 v
     DASHBOARD        EXPENSE ASSISTANT
          |
          v
     CSV / PDF EXPORTS

       OPTIONAL HYBRID SERVICES
          |
          +--> Exchange-rate API
          |
          +--> Optional AI provider
```

Local receipt processing and database operations form the core of the application. External services are optional integrations and must not be required for basic receipt management.

## Project Structure

```text
SMART-RECEIPT-EXPENSE-ANALYZER/
│
├── app.py
├── run.sh
├── requirements.txt
├── README.md
├── .gitignore
│
├── receipt_analyzer/
│   ├── processing.py
│   ├── classifier.py
│   ├── rag.py
│   ├── database.py
│   └── exports.py
│
├── tests/
│   └── test_*.py
│
└── data/
    ├── receipts/
    ├── database/
    └── models/
```

The `data/` directory contains local application data and should not be committed to the public repository.

Additional modules and directories may be introduced as the hybrid architecture is implemented.

## Installation and Setup

### Requirements

- macOS, Linux, or Windows.
- Python 3.12 recommended.
- pip.
- Git.
- Internet connection for initial dependency installation and optional online services.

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

### 4. Activate the Virtual Environment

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

Alternatively:

```bash
python -m streamlit run app.py
```

Open the local address displayed by Streamlit in your browser. The default application port is **8502** when launched using the project script.

---

## Testing

The project uses Pytest for automated testing.

Run the complete test suite:

```bash
python -m pytest -v
```

Run tests with a concise summary:

```bash
python -m pytest -q
```

Tests should cover:

- Receipt image processing.
- OCR extraction and validation.
- Expense classification.
- Database operations.
- Duplicate detection.
- Retrieval and question answering.
- Currency conversion and rate caching.
- Export functionality.
- Security controls and database migrations.

Only verified test results should be reported as project achievements.

## Privacy and Security

The project is designed around local-first data processing.

Security principles include:

- Keep receipt images and financial records locally by default.
- Do not commit private receipts, databases, model artifacts, credentials, or API keys to GitHub.
- Store API credentials in environment variables or an appropriate secret store.
- Require explicit consent before sending receipt-related information to an external AI service.
- Send only the minimum information necessary to an external service.
- Protect access to stored financial information.
- Back up important local data before database migrations.

Database encryption, authentication, and additional access controls should be described as implemented only after their functionality has been verified.

## Hybrid Architecture

The hybrid approach separates local processing from optional online services.

| Component | Processing |
|---|---|
| Receipt image processing | Local |
| OCR | Local |
| Machine learning | Local |
| Expense database | Local |
| Basic retrieval | Local |
| Dashboard and analytics | Local |
| Currency exchange rates | Online when enabled |
| Generative AI | Optional, with user consent |

This design aims to preserve local functionality while allowing selected online capabilities.

## Limitations

- OCR accuracy depends on receipt quality, image resolution, layout, and language.
- Some receipts may require manual correction.
- Machine learning predictions depend on training data and may not always be correct.
- Small training datasets cannot establish production-level classification accuracy.
- Local retrieval is limited to available receipt records and implemented query capabilities.
- Currency conversion depends on the availability and reliability of exchange-rate services.
- Optional external AI services may require an internet connection and API credentials.
- The application is an expense-management and educational project, not an accounting or tax-compliance system.

## Future Enhancements

Potential improvements include:

- More robust multilingual receipt processing.
- Better merchant and line-item extraction.
- Expanded and properly evaluated expense-classification datasets.
- Improved semantic retrieval.
- Optional AI-powered financial question answering.
- Reliable historical exchange-rate support.
- Stronger authentication and data protection.
- Additional analytical reports and export formats.

These enhancements should be marked complete only after implementation and testing.

## Project Status

**Project:** Smart Receipt & Expense Analyzer

**Repository:** [GitHub Repository](https://github.com/sri872/smart-receipt-expense-analyzer)

**Development approach:** Python-based, modular, local-first hybrid architecture.

The existing application provides receipt processing, expense classification, local storage, retrieval, analytics, and export functionality. Additional hybrid capabilities are subject to implementation and verification.

## Author

**Developed as a Computer Science and Engineering project.**

GitHub: [sri872](https://github.com/sri872)

---

*Smart Receipt & Expense Analyzer — Turning receipt images into organized and understandable expense information.*

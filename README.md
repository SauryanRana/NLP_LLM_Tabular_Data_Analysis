# NLP + LLM for Tabular Data Analysis

**Financial Report Question Answering over Structured Data**

This project builds an end-to-end pipeline for extracting, structuring,
and querying financial data from a corporate annual report using NLP
techniques and Large Language Models (LLMs).

------------------------------------------------------------------------

## 📌 Project Overview

The goal of this project is to:

-   Extract structured financial tables from a corporate annual report
    (PDF)
-   Convert them into clean tabular datasets (CSV / Parquet)
-   Build a minimal LLM-powered Tabular QA engine
-   Evaluate model-generated answers against a golden dataset
-   Provide a reproducible and modular pipeline

------------------------------------------------------------------------

## 📂 Repository Structure

    .
    ├── data/
    │   ├── raw/
    │   │   └── entire-merck-ar24.pdf
    │   └── processed/
    │       ├── balance_sheet.csv
    │       ├── income_statement.csv
    │       ├── key_figures.csv
    │       └── *.parquet
    │
    ├── notebooks/
    │   ├── extract_balance_sheet.ipynb
    │   ├── extract_income_statement.ipynb
    │   ├── 02_extract_key_figures.ipynb
    │   └── 03_minimal_tabular_qa.ipynb
    │
    ├── src/
    │   ├── main.py
    │   ├── qa_engine.py
    │   ├── router.py
    │   ├── tables.py
    │   ├── llm_client.py
    │   ├── code_executor.py
    │   └── evaluate.py
    │
    ├── eval/
    │   ├── golden.csv
    │   └── results.csv
    │
    ├── NLP_report.pdf
    ├── LLM_Tabular_QA_Merck_Presentation.pdf
    └── README.md

------------------------------------------------------------------------

## ⚙️ System Architecture

### 1. Data Extraction Layer

-   Extract financial tables from PDF
-   Clean and normalize financial values
-   Export structured datasets

### 2. Tabular QA Engine

-   Natural language question input
-   Router determines relevant table
-   LLM generates executable code (e.g., pandas queries)
-   Code executor runs computation safely
-   Returns numeric or textual answer

### 3. Evaluation Layer

-   Compare model answers to golden references
-   Store results
-   Measure accuracy

------------------------------------------------------------------------

## 🚀 Setup Instructions

### Clone Repository

``` bash
git clone <your-repo-url>
cd NLP_LLM_Tabular_Data_Analysis-main
```

### Install Dependencies

``` bash
pip install -r requirements.txt
```

If no requirements file exists:

``` bash
pip install pandas numpy openai python-dotenv
```

### Set Environment Variables

Create a `.env` file:

    OPENAI_API_KEY=your_api_key_here

------------------------------------------------------------------------

## ▶️ Running the QA System

``` bash
python -m src.main
```

Or programmatically:

``` python
from src.qa_engine import QAEngine

engine = QAEngine()
answer = engine.ask("What was total revenue in 2024?")
print(answer)
```

------------------------------------------------------------------------

## 📊 Evaluation

Golden dataset:

    eval/golden.csv

Run evaluation:

``` bash
python -m src.evaluate
```

Results stored in:

    eval/results.csv

------------------------------------------------------------------------

## ⚠️ Limitations

-   Dependent on LLM code generation reliability
-   Sensitive to column naming mismatches
-   Limited to extracted financial tables
-   No full document retrieval system (RAG not implemented)

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Add Retrieval-Augmented Generation (RAG)
-   Improve table schema normalization
-   Add semantic column matching
-   Expand to multi-document financial comparison
-   Improve robustness of code execution sandbox

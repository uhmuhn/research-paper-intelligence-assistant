# Research Paper Intelligence Assistant (RAG)

An AI-powered research assistant that helps users explore, understand, and compare machine learning research papers using Retrieval-Augmented Generation (RAG).

## Overview

Reading multiple research papers and locating relevant findings can be time-consuming. This project addresses that problem by allowing users to upload research papers in PDF format and ask natural-language questions.

The application retrieves relevant passages from the uploaded documents and uses a Large Language Model (LLM) to generate evidence-grounded answers with research paper citations and page references.

## Key Features

- **Multi-PDF Upload:** Upload and process multiple research papers.
- **Incremental Document Ingestion:** Add new research papers without rebuilding the existing vector database.
- **Semantic Search:** Retrieve relevant research passages based on the meaning of a question.
- **Research Question Library:** Explore suggested questions across multiple machine learning topics and difficulty levels.
- **Cross-Paper Comparison:** Compare concepts, methods, and findings across different research papers.
- **Citation-Based Answers:** Display supporting research passages with paper titles and page references.
- **Evidence-Based Responses:** Restrict answers to retrieved research evidence.
- **Insufficient Evidence Detection:** Acknowledge when the available research passages cannot answer a question.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Embedding Model | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Database | ChromaDB |
| Large Language Model | Groq API (openai/gpt-oss-20b) |
| Environment Management | Python venv |

## Project Architecture

1. Research papers are uploaded in PDF format.
2. Text and metadata are extracted from the documents.
3. Extracted text is divided into smaller chunks.
4. Sentence Transformers converts chunks into numerical embeddings.
5. Embeddings and document metadata are stored in ChromaDB.
6. User questions are converted into embeddings.
7. Relevant research passages are retrieved through semantic search.
8. Groq generates an answer using the retrieved evidence.
9. Citation validation identifies the supporting passages.
10. Streamlit displays the answer and its supporting research evidence.

## Project Structure

```text
Project_6_Research_Paper_Intelligence_Assistant/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_document_processing.ipynb
│
├── src/
│   ├── app.py
│   └── llm.py
│
├── vector_db/
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd Project_6_Research_Paper_Intelligence_Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Launch the application

```bash
python -m streamlit run src/app.py
```

Open the local Streamlit URL displayed in the terminal.

## Usage

1. Launch the application.
2. Explore the suggested research questions or enter your own question.
3. Upload additional research papers when needed.
4. Ask questions about individual papers or compare findings across papers.
5. Review the generated answer and expand the supporting research evidence to inspect the original passages and page references.

## Research Domain

The initial research collection focuses on:

- Random Forests
- Decision Trees
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- Explainable AI
- LIME and SHAP

## Future Improvements

- Hybrid semantic and keyword-based retrieval.
- More advanced citation and factual consistency validation.
- Improved document filtering and retrieval.
- Support for additional research domains.
- More detailed document summaries and comparisons.

## Author

Developed as a Data Science and Machine Learning portfolio project.

**Note:** A valid Groq API key is required to generate AI-powered responses. API keys and private environment files should never be committed to the repository.
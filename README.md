# LLM & RAG Evaluation Benchmark Framework 🧪📊

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0%2B-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise framework for benchmarking LLM outputs, evaluating RAG Triad metrics (Faithfulness, Answer Relevance, Safety/Toxicity, Exact Match), and detecting performance regressions across prompt iterations.

---

## 🌟 Key Features

- **RAG Triad Metrics**: Evaluates **Faithfulness** (context groundedness), **Answer Relevance**, **Safety/Toxicity**, and **Exact Match / Similarity**.
- **Golden Dataset Runner**: Executes prompt test suites against curated golden datasets.
- **Regression Detection**: Automatically flags quality degradation (> 5% drop) compared to previous prompt benchmarks.
- **RESTful API**: Clean FastAPI REST endpoints for continuous integration (CI/CD) prompt testing.
- **Container Deployment**: Docker and Docker Compose setup included.

---

## 🏗️ Architecture Overview

```mermaid
graph TD
    A[Golden Dataset Test Cases] --> B[Benchmark Runner]
    C[LLM / RAG Candidate Outputs] --> B
    B --> D[Faithfulness Evaluator]
    B --> E[Answer Relevance Evaluator]
    B --> F[Safety & Toxicity Audit]
    B --> G[Match & Similarity Score]
    D --> H[Benchmark Aggregator]
    E --> H
    F --> H
    G --> H
    H --> I{Regression Check vs History}
    I -->|Quality Loss > 5%| J[Flag Regression Alert]
    I -->|Passed| K[JSON Benchmark Report]
```

---

## 🚀 Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/enigma232003/llm-evaluation-framework.git
cd llm-evaluation-framework

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run API Server

```bash
uvicorn app.main:app --reload --port 8000
```
Swagger UI Docs: `http://localhost:8000/docs`.

---

## 📖 API Usage Example

### 1. Score Single Output (`POST /api/v1/eval/score`)

```bash
curl -X POST "http://localhost:8000/api/v1/eval/score" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt_input": "What is Python?",
       "actual_output": "Python is a high-level programming language.",
       "retrieved_context": "Python is a popular language used in AI and web servers."
     }'
```

### 2. Run Golden Benchmark Suite (`POST /api/v1/benchmark/run`)

```bash
curl -X POST "http://localhost:8000/api/v1/benchmark/run" \
     -H "Content-Type: application/json" \
     -d '{
       "benchmark_name": "RAG Production Benchmark",
       "prompt_version": "v2.0.0",
       "test_cases": [
         {"case_id": "1", "prompt_input": "What is RAG?", "expected_output": "Retrieval Augmented Generation"}
       ],
       "actual_outputs": [
         "RAG combines vector retrieval with language models."
       ]
     }'
```

---

## 🧪 Automated Tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker Deployment

```bash
docker-compose up --build -d
```

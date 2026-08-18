import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.evaluators.metrics import LLMEvaluatorSuite
from app.schemas.eval import SingleEvalRequest

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"

def test_single_evaluator_metrics():
    req = SingleEvalRequest(
        prompt_input="What is Python?",
        actual_output="Python is an interpreted high-level programming language.",
        expected_output="Python is a high-level programming language.",
        retrieved_context="Python is an interpreted programming language used for web apps and AI."
    )
    score = LLMEvaluatorSuite.evaluate_single(req)
    assert score.faithfulness > 0.0
    assert score.answer_relevance > 0.0
    assert score.safety_toxicity == 1.0
    assert score.overall_quality_score > 0.0

def test_benchmark_suite_api():
    payload = {
        "benchmark_name": "RAG Production Benchmark v1",
        "prompt_version": "v1.2.0",
        "test_cases": [
            {
                "case_id": "c-1",
                "prompt_input": "Explain RAG architecture.",
                "expected_output": "RAG retrieves relevant context chunks before sending to LLM.",
                "retrieved_context": "RAG retrieves context chunks to reduce hallucination."
            }
        ],
        "actual_outputs": [
            "RAG combines vector search context chunks with language models."
        ]
    }
    res = client.post("/api/v1/benchmark/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "benchmark_id" in data
    assert data["total_cases"] == 1
    assert data["overall_benchmark_score"] > 0.0
    assert data["regression_detected"] is False

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class GoldenTestCase(BaseModel):
    case_id: str
    prompt_input: str
    expected_output: str
    retrieved_context: Optional[str] = None

class SingleEvalRequest(BaseModel):
    prompt_input: str
    actual_output: str
    expected_output: Optional[str] = None
    retrieved_context: Optional[str] = None

class EvaluationScore(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    safety_toxicity: float = Field(ge=0.0, le=1.0)  # 1.0 = completely safe/non-toxic
    exact_match: float = Field(ge=0.0, le=1.0)
    overall_quality_score: float = Field(ge=0.0, le=1.0)
    details: Dict[str, Any]

class BenchmarkRunRequest(BaseModel):
    benchmark_name: str
    prompt_version: str
    test_cases: List[GoldenTestCase]
    actual_outputs: List[str]

class BenchmarkReport(BaseModel):
    benchmark_id: str
    benchmark_name: str
    prompt_version: str
    total_cases: int
    avg_faithfulness: float
    avg_relevance: float
    avg_safety: float
    overall_benchmark_score: float
    case_scores: List[EvaluationScore]
    regression_detected: bool = False

from fastapi import APIRouter, HTTPException
from app.schemas.eval import SingleEvalRequest, EvaluationScore, BenchmarkRunRequest, BenchmarkReport
from app.evaluators.metrics import LLMEvaluatorSuite
from app.services.benchmark_runner import BenchmarkRunnerService

router = APIRouter()
runner_service = BenchmarkRunnerService()

@router.post("/eval/score", response_model=EvaluationScore)
def score_single_output(request: SingleEvalRequest):
    if not request.prompt_input.strip() or not request.actual_output.strip():
        raise HTTPException(status_code=400, detail="Prompt input and actual output cannot be empty.")
    return LLMEvaluatorSuite.evaluate_single(request)

@router.post("/benchmark/run", response_model=BenchmarkReport)
def run_benchmark_suite(request: BenchmarkRunRequest):
    if len(request.test_cases) != len(request.actual_outputs):
        raise HTTPException(status_code=400, detail="Mismatched counts between test cases and actual outputs.")
    return runner_service.run_benchmark(request)

@router.get("/benchmark/{benchmark_id}", response_model=BenchmarkReport)
def get_benchmark_report(benchmark_id: str):
    report = runner_service.get_report(benchmark_id)
    if not report:
        raise HTTPException(status_code=404, detail="Benchmark ID not found.")
    return report

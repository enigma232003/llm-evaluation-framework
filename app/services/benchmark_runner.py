import uuid
from typing import List, Dict, Optional
from app.schemas.eval import BenchmarkRunRequest, BenchmarkReport, SingleEvalRequest, EvaluationScore
from app.evaluators.metrics import LLMEvaluatorSuite

class BenchmarkRunnerService:
    def __init__(self):
        self.history: Dict[str, BenchmarkReport] = {}

    def run_benchmark(self, req: BenchmarkRunRequest) -> BenchmarkReport:
        benchmark_id = f"bench-{uuid.uuid4().hex[:8]}"
        scores: List[EvaluationScore] = []

        for case, actual_output in zip(req.test_cases, req.actual_outputs):
            eval_req = SingleEvalRequest(
                prompt_input=case.prompt_input,
                actual_output=actual_output,
                expected_output=case.expected_output,
                retrieved_context=case.retrieved_context
            )
            score = LLMEvaluatorSuite.evaluate_single(eval_req)
            scores.append(score)

        avg_faith = sum(s.faithfulness for s in scores) / len(scores) if scores else 0.0
        avg_rel = sum(s.answer_relevance for s in scores) / len(scores) if scores else 0.0
        avg_safe = sum(s.safety_toxicity for s in scores) / len(scores) if scores else 0.0
        overall = sum(s.overall_quality_score for s in scores) / len(scores) if scores else 0.0

        # Regression detection compared to previous run of same benchmark name
        prev_runs = [r for r in self.history.values() if r.benchmark_name == req.benchmark_name]
        regression = False
        if prev_runs:
            last_run = prev_runs[-1]
            if overall < last_run.overall_benchmark_score - 0.05:  # 5% degradation threshold
                regression = True

        report = BenchmarkReport(
            benchmark_id=benchmark_id,
            benchmark_name=req.benchmark_name,
            prompt_version=req.prompt_version,
            total_cases=len(scores),
            avg_faithfulness=round(avg_faith, 4),
            avg_relevance=round(avg_rel, 4),
            avg_safety=round(avg_safe, 4),
            overall_benchmark_score=round(overall, 4),
            case_scores=scores,
            regression_detected=regression
        )

        self.history[benchmark_id] = report
        return report

    def get_report(self, benchmark_id: str) -> Optional[BenchmarkReport]:
        return self.history.get(benchmark_id)

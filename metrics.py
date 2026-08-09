"""
src/metrics.py
─────────────────────────────────────────────────────────────
CHECKPOINT 3 (15 xal): Nəzarət Edilən Metriklər
─────────────────────────────────────────────────────────────

Ölçülən metriklər:
  • Dəqiqlik / Keçid sürəti  → PASS/FAIL ÷ toplam
  • Orta gecikm (latency)     → time.perf_counter() ilə hər sorğu
  • Orta token xərci          → tiktoken + OpenAI qiymətləri

Hər run nəticəsi JSON kimi results/ qovluğuna saxlanır.
"""

import json
import os
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Optional

from src.evaluator import EvalResult
from src.config import Config


@dataclass
class RunMetrics:
    """Tam bir qiymətləndirmə rununu təmsil edir."""
    run_id: str
    mode: str                    # "baseline" | "optimized" | "holdout"
    timestamp: str
    total_questions: int
    passed: int
    failed: int
    accuracy: float              # 0.0 - 1.0
    pass_rate_str: str           # "7/12"
    avg_latency_sec: float
    min_latency_sec: float
    max_latency_sec: float
    total_input_tokens: int
    total_output_tokens: int
    avg_tokens_per_query: float
    total_cost_usd: float
    avg_cost_per_query_usd: float
    by_category: dict = field(default_factory=dict)
    failed_ids: List[str] = field(default_factory=list)

    # Optimallaşdırma parametrləri (hansı konfiqurasiya istifadə edilib)
    chunk_size: int = 0
    chunk_overlap: int = 0
    retrieval_k: int = 0


def compute_metrics(
    results: List[EvalResult],
    mode: str = "baseline",
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    retrieval_k: int = 5,
) -> RunMetrics:
    """
    EvalResult siyahısından tam RunMetrics hesablayır.

    Args:
        results: Evaluator-dan gələn nəticə siyahısı
        mode: "baseline" | "optimized" | "holdout"
        chunk_size, chunk_overlap, retrieval_k: İstifadə edilən RAG parametrləri

    Returns:
        RunMetrics: Tam hesablanmış metrik dəsti
    """
    total = len(results)
    if total == 0:
        raise ValueError("Nəticə siyahısı boşdur")

    passed = sum(1 for r in results if r.passed)
    failed = total - passed

    latencies = [r.latency_sec for r in results]
    input_toks = sum(r.input_tokens for r in results)
    output_toks = sum(r.output_tokens for r in results)
    total_cost = sum(r.cost_usd for r in results)

    # ── Kateqoriyalara görə breakdown ───────────────────────
    categories = {}
    for r in results:
        cat = r.category
        if cat not in categories:
            categories[cat] = {"total": 0, "passed": 0}
        categories[cat]["total"] += 1
        if r.passed:
            categories[cat]["passed"] += 1

    for cat, data in categories.items():
        data["accuracy"] = round(data["passed"] / data["total"], 2)

    run_id = f"{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    return RunMetrics(
        run_id=run_id,
        mode=mode,
        timestamp=datetime.now().isoformat(),
        total_questions=total,
        passed=passed,
        failed=failed,
        accuracy=round(passed / total, 4),
        pass_rate_str=f"{passed}/{total}",
        avg_latency_sec=round(sum(latencies) / total, 3),
        min_latency_sec=round(min(latencies), 3),
        max_latency_sec=round(max(latencies), 3),
        total_input_tokens=input_toks,
        total_output_tokens=output_toks,
        avg_tokens_per_query=round((input_toks + output_toks) / total, 1),
        total_cost_usd=round(total_cost, 6),
        avg_cost_per_query_usd=round(total_cost / total, 6),
        by_category=categories,
        failed_ids=[r.question_id for r in results if not r.passed],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
    )


def save_results(
    metrics: RunMetrics,
    results: List[EvalResult],
    output_dir: str = None,
) -> str:
    """
    Nəticələri JSON formatında saxlayır.

    Qaytarır: saxlanılan faylın yolu
    """
    output_dir = output_dir or Config.RESULTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    output = {
        "metrics": asdict(metrics),
        "individual_results": [
            {
                "id": r.question_id,
                "category": r.category,
                "question": r.question,
                "expected": r.expected,
                "actual": r.actual[:300] + "..." if len(r.actual) > 300 else r.actual,
                "eval_type": r.eval_type,
                "passed": r.passed,
                "score": r.score,
                "reason": r.reason,
                "latency_sec": r.latency_sec,
                "tokens": r.input_tokens + r.output_tokens,
                "cost_usd": r.cost_usd,
                "failure_category": r.failure_category,
            }
            for r in results
        ],
    }

    filepath = os.path.join(output_dir, f"{metrics.run_id}.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return filepath


def compare_runs(baseline: RunMetrics, optimized: RunMetrics) -> dict:
    """
    Baseline vs Optimized müqayisəsi — before/after cədvəli üçün.

    Returns:
        dict: Delta dəyərləri ilə müqayisə cədvəli
    """
    acc_delta = optimized.accuracy - baseline.accuracy
    lat_delta = optimized.avg_latency_sec - baseline.avg_latency_sec
    cost_delta = optimized.avg_cost_per_query_usd - baseline.avg_cost_per_query_usd

    return {
        "baseline": {
            "accuracy": f"{baseline.accuracy:.1%}",
            "pass_rate": baseline.pass_rate_str,
            "avg_latency": f"{baseline.avg_latency_sec:.2f}s",
            "avg_cost": f"${baseline.avg_cost_per_query_usd:.5f}",
            "params": f"chunk={baseline.chunk_size}, overlap={baseline.chunk_overlap}, k={baseline.retrieval_k}",
        },
        "optimized": {
            "accuracy": f"{optimized.accuracy:.1%}",
            "pass_rate": optimized.pass_rate_str,
            "avg_latency": f"{optimized.avg_latency_sec:.2f}s",
            "avg_cost": f"${optimized.avg_cost_per_query_usd:.5f}",
            "params": f"chunk={optimized.chunk_size}, overlap={optimized.chunk_overlap}, k={optimized.retrieval_k}",
        },
        "delta": {
            "accuracy": f"{acc_delta:+.1%}",
            "latency": f"{lat_delta:+.2f}s",
            "cost": f"${cost_delta:+.5f}",
        },
        "verdict": (
            "✅ Optimallaşdırma uğurlu oldu"
            if acc_delta > 0
            else "⚠️  Optimallaşdırma dəqiqliyi yaxşılaşdırmadı"
        ),
    }

"""
evaluate.py
─────────────────────────────────────────────────────────────
Əsas Qiymətləndirmə Skripti

İstifadə:
    python evaluate.py --mode baseline    # Baseline qiymətləndirmə (12 sual)
    python evaluate.py --mode optimized   # Optimallaşdırılmış qiymətləndirmə
    python evaluate.py --holdout          # Final holdout test (5 sual)
    python evaluate.py --compare          # Baseline vs Optimized müqayisəsi

Proses:
    1. RAG sistemini yüklə (rag-document-chat/)
    2. Hər sual üçün RAG sorğusu işlət (gecikm ölç)
    3. Cavabı qiymətləndir (exact match / llm_judge)
    4. Metrikləri hesabla (dəqiqlik, gecikm, xərc)
    5. Uğursuzluqları analiz et (kök səbəb)
    6. Nəticələri saxla (results/*.json)
    7. Hesabatı yenilə (report/evaluation_report.md)
"""

import sys
import json
import time
import argparse
import os
from pathlib import Path

import tiktoken
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

# ── RAG sistemini path-ə əlavə et ───────────────────────────
RAG_PATH = Path(__file__).parent.parent / "rag-document-chat"
sys.path.insert(0, str(RAG_PATH))
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.evaluator import Evaluator, EvalResult
from src.metrics import compute_metrics, save_results, compare_runs, RunMetrics
from src.failure_analyzer import analyze_failures, generate_failure_report
from src.optimizer import (
    OPTIMIZED_CHUNK_PARAMS,
    get_optimized_prompt,
    get_baseline_prompt,
)

console = Console()
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")


# ────────────────────────────────────────────────────────────
# RAG Sistemi Yükləmə
# ────────────────────────────────────────────────────────────
def load_rag_system(mode: str = "baseline"):
    """
    rag-document-chat sistemini yüklə.
    mode="optimized" olduqda optimallaşdırılmış parametrlərlə qurulur.
    """
    try:
        from src.embedder import load_vector_store
        from src.rag_chain import RAGChain
    except ImportError:
        console.print(
            "[red]❌ rag-document-chat tapılmadı![/red]\n"
            "   '../rag-document-chat' qovluğunun mövcud olduğunu yoxlayın\n"
            "   və 'python ingest.py' işlədilmiş olduğundan əmin olun."
        )
        sys.exit(1)

    # Optimallaşdırılmış rejimdə parametrləri dəyiş
    if mode == "optimized":
        os.environ["RETRIEVAL_K"] = str(Config.OPT_RETRIEVAL_K)
        os.environ["SIMILARITY_THRESHOLD"] = "0.72"

    vector_store = load_vector_store()
    if vector_store is None:
        console.print(
            "[red]❌ ChromaDB boşdur![/red]\n"
            "   cd ../rag-document-chat && python ingest.py"
        )
        sys.exit(1)

    rag = RAGChain(vector_store)

    # Optimallaşdırılmış system prompt-u tətbiq et
    if mode == "optimized":
        rag.system_prompt_override = get_optimized_prompt()

    console.print(f"[green]✅ RAG sistemi yükləndi[/green] [dim](mode: {mode})[/dim]")
    return rag


# ────────────────────────────────────────────────────────────
# Tək Sorğu İşlə + Ölç
# ────────────────────────────────────────────────────────────
def run_single_query(rag, question: str) -> tuple[str, float, int, int]:
    """
    RAG sorğusunu işlə, gecikm və token sayını qaytar.

    Returns:
        (cavab, latency_sec, input_tokens, output_tokens)
    """
    input_tokens = len(tokenizer.encode(question))

    start = time.perf_counter()
    response = rag.ask(question)
    elapsed = time.perf_counter() - start

    output_tokens = len(tokenizer.encode(response.answer))

    return response.answer, elapsed, input_tokens, output_tokens


# ────────────────────────────────────────────────────────────
# Əsas Qiymətləndirmə Dövrü
# ────────────────────────────────────────────────────────────
def run_evaluation(
    rag,
    dataset: list,
    mode: str,
    evaluator: Evaluator,
) -> list[EvalResult]:
    """
    Bütün sualları ardıcıl işlə və qiymətləndir.
    """
    results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Qiymətləndirilir...", total=len(dataset))

        for q_data in dataset:
            progress.update(task, description=f"[{q_data['id']}] {q_data['question'][:50]}...")

            # RAG sorğusu
            answer, latency, tok_in, tok_out = run_single_query(rag, q_data["question"])

            # Qiymətləndirmə
            result = evaluator.evaluate(
                question_data=q_data,
                actual_answer=answer,
                latency=latency,
                tokens_in=tok_in,
                tokens_out=tok_out,
            )

            results.append(result)
            progress.advance(task)

            # Anlık nəticə
            status = "[green]✅[/green]" if result.passed else "[red]❌[/red]"
            console.print(
                f"  {status} [{q_data['id']}] "
                f"Gecikm: {latency:.2f}s | "
                f"Tokenlar: {tok_in+tok_out} | "
                f"[dim]{result.reason[:60]}[/dim]"
            )

    return results


# ────────────────────────────────────────────────────────────
# Nəticə Cədvəli Göstər
# ────────────────────────────────────────────────────────────
def print_summary_table(metrics: RunMetrics, failures):
    """Rich cədvəli ilə xülasə göstər."""
    console.print(Rule(f"[bold] {metrics.mode.upper()} — Nəticə Xülasəsi [/bold]"))

    # ── Əsas metrik cədvəli ──────────────────────────────────
    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("Metrik", style="bold")
    table.add_column("Dəyər", justify="right")

    table.add_row("Dəqiqlik", f"[bold green]{metrics.accuracy:.1%}[/bold green]")
    table.add_row("Keçid sürəti", f"{metrics.pass_rate_str}")
    table.add_row("Orta gecikm", f"{metrics.avg_latency_sec:.2f}s")
    table.add_row("Min / Max gecikm", f"{metrics.min_latency_sec:.2f}s / {metrics.max_latency_sec:.2f}s")
    table.add_row("Orta token (sorğu başına)", f"{metrics.avg_tokens_per_query:.0f}")
    table.add_row("Toplam xərc", f"${metrics.total_cost_usd:.5f}")
    table.add_row("Orta xərc (sorğu başına)", f"${metrics.avg_cost_per_query_usd:.5f}")

    console.print(table)

    # ── Kateqoriyalara görə breakdown ───────────────────────
    console.print("\n[bold]Kateqoriyalara Görə:[/bold]")
    cat_table = Table(show_header=True, header_style="bold", box=None)
    cat_table.add_column("Kateqoriya")
    cat_table.add_column("Keçid", justify="center")
    cat_table.add_column("Dəqiqlik", justify="right")

    for cat, data in metrics.by_category.items():
        acc = data["accuracy"]
        color = "green" if acc >= 0.7 else "yellow" if acc >= 0.4 else "red"
        cat_table.add_row(
            cat,
            f"{data['passed']}/{data['total']}",
            f"[{color}]{acc:.0%}[/{color}]",
        )

    console.print(cat_table)

    if failures:
        console.print(f"\n[bold red]❌ {len(failures)} uğursuzluq halı:[/bold red]")
        for f in failures:
            console.print(f"  • [{f.question_id}] {f.failure_category}: {f.evidence[:80]}")


# ────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="RAG Qiymətləndirmə Sistemi")
    parser.add_argument("--mode", choices=["baseline", "optimized"], default="baseline")
    parser.add_argument("--holdout", action="store_true", help="Holdout dataset istifadə et")
    parser.add_argument("--compare", action="store_true", help="Son iki nəticəni müqayisə et")
    args = parser.parse_args()

    # ── API açarını yoxla ────────────────────────────────────
    try:
        Config.validate()
    except ValueError as e:
        console.print(f"[bold red]{e}[/bold red]")
        sys.exit(1)

    # ── Müqayisə rejimi ─────────────────────────────────────
    if args.compare:
        _compare_latest_results()
        return

    # ── Dataset seç ──────────────────────────────────────────
    if args.holdout:
        dataset_path = "data/holdout_dataset.json"
        mode = "holdout"
        console.print(
            Panel.fit(
                "[bold yellow]⚠️  HOLDOUT TEST[/bold yellow]\n"
                "[dim]Bu dataset optimallaşdırma zamanı istifadə edilməmişdir.\n"
                "Test set çirklənməsi önlənib.[/dim]",
                border_style="yellow",
            )
        )
    else:
        dataset_path = "data/test_dataset.json"
        mode = args.mode

    # ── Dataset yüklə ────────────────────────────────────────
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)
    dataset = data["questions"]

    console.print(
        Panel.fit(
            f"[bold cyan]RAG Qiymətləndirmə Sistemi[/bold cyan]\n"
            f"Mode: [bold]{mode}[/bold] | "
            f"Dataset: [bold]{len(dataset)} sual[/bold]",
            border_style="cyan",
        )
    )

    # ── RAG sistemi yüklə ────────────────────────────────────
    rag = load_rag_system(mode)
    evaluator = Evaluator()

    # ── Qiymətləndirmə işlət ─────────────────────────────────
    console.print(Rule("[bold]Qiymətləndirmə Başlayır[/bold]"))
    results = run_evaluation(rag, dataset, mode, evaluator)

    # ── Metrikləri hesabla ───────────────────────────────────
    chunk_size = Config.OPT_CHUNK_SIZE if mode == "optimized" else Config.CHUNK_SIZE
    chunk_overlap = Config.OPT_CHUNK_OVERLAP if mode == "optimized" else Config.CHUNK_OVERLAP
    retrieval_k = Config.OPT_RETRIEVAL_K if mode == "optimized" else Config.RETRIEVAL_K

    metrics = compute_metrics(
        results, mode,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
    )

    # ── Uğursuzluq analizi ───────────────────────────────────
    failures = analyze_failures(results)

    # ── Nəticələri göstər ────────────────────────────────────
    print_summary_table(metrics, failures)

    # ── Saxla ────────────────────────────────────────────────
    filepath = save_results(metrics, results)
    console.print(f"\n[dim]💾 Nəticə saxlandı: {filepath}[/dim]")

    # ── Uğursuzluq hesabatı ──────────────────────────────────
    failure_report = generate_failure_report(failures)
    failure_path = f"results/failure_analysis_{mode}.md"
    with open(failure_path, "w", encoding="utf-8") as f:
        f.write(failure_report)
    console.print(f"[dim]📄 Uğursuzluq analizi: {failure_path}[/dim]")

    console.print(
        Panel.fit(
            f"[bold green]✅ Qiymətləndirmə Tamamlandı[/bold green]\n\n"
            f"Dəqiqlik: [bold]{metrics.accuracy:.1%}[/bold] ({metrics.pass_rate_str})\n"
            f"Orta gecikm: [bold]{metrics.avg_latency_sec:.2f}s[/bold]\n"
            f"Toplam xərc: [bold]${metrics.total_cost_usd:.5f}[/bold]",
            border_style="green",
        )
    )


def _compare_latest_results():
    """results/ qovluğundakı son baseline və optimized nəticələri müqayisə et."""
    from src.metrics import compare_runs, RunMetrics
    import glob
    from dataclasses import asdict

    results_dir = Config.RESULTS_DIR

    baseline_files = sorted(glob.glob(f"{results_dir}/baseline_*.json"))
    optimized_files = sorted(glob.glob(f"{results_dir}/optimized_*.json"))

    if not baseline_files or not optimized_files:
        console.print("[yellow]Hər iki mode üçün nəticə faylı tapılmadı.[/yellow]")
        return

    with open(baseline_files[-1]) as f:
        b_data = json.load(f)
    with open(optimized_files[-1]) as f:
        o_data = json.load(f)

    from dataclasses import fields
    import dataclasses

    def dict_to_metrics(d):
        m = d["metrics"]
        return RunMetrics(**{k: m[k] for k in m if k in {f.name for f in dataclasses.fields(RunMetrics)}})

    baseline_m = dict_to_metrics(b_data)
    optimized_m = dict_to_metrics(o_data)

    comparison = compare_runs(baseline_m, optimized_m)

    table = Table(title="Before / After Müqayisəsi", header_style="bold")
    table.add_column("Metrik")
    table.add_column("Baseline")
    table.add_column("Optimized")
    table.add_column("Delta")

    bl = comparison["baseline"]
    op = comparison["optimized"]
    dl = comparison["delta"]

    table.add_row("Dəqiqlik", bl["accuracy"], op["accuracy"], f"[bold green]{dl['accuracy']}[/bold green]")
    table.add_row("Keçid sürəti", bl["pass_rate"], op["pass_rate"], "")
    table.add_row("Orta gecikm", bl["avg_latency"], op["avg_latency"], dl["latency"])
    table.add_row("Orta xərc", bl["avg_cost"], op["avg_cost"], dl["cost"])
    table.add_row("Parametrlər", bl["params"], op["params"], "")

    console.print(table)
    console.print(f"\n{comparison['verdict']}")


if __name__ == "__main__":
    main()

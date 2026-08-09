"""
optimize.py
─────────────────────────────────────────────────────────────
Optimallaşdırma Skripti — Before/After Müqayisəsi

Bu skript:
1. Baseline qiymətləndirməni işlədir
2. Uğursuzluq kateqoriyalarını analiz edir
3. Müəyyən edilmiş nasazlıqlara uyğun optimallaşdırma tətbiq edir
4. Optimized qiymətləndirməni işlədir
5. Before/after müqayisəsini report-a yazır

⚠️ MÜHÜM: Bu skript YALNIZ test_dataset.json-dan istifadə edir.
   holdout_dataset.json BU SKRIPTDƏ İSTİFADƏ EDİLMİR.
   Beləcə test set çirklənməsi (contamination) qarşısı alınır.

İstifadə:
    python optimize.py
"""

import sys
import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

RAG_PATH = Path(__file__).parent.parent / "rag-document-chat"
sys.path.insert(0, str(RAG_PATH))
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.optimizer import OPTIMIZED_CHUNK_PARAMS, get_optimization_rationale
from src.metrics import compare_runs

console = Console()


def main():
    console.print(
        Panel.fit(
            "[bold cyan]RAG Optimallaşdırma Skripti[/bold cyan]\n"
            "[dim]Baseline → Analiz → Optimallaşdırma → Before/After[/dim]\n\n"
            "[yellow]⚠️  YALNIZ test_dataset.json istifadə edilir[/yellow]\n"
            "[dim]holdout_dataset.json toxunulmaz qalır[/dim]",
            border_style="cyan",
        )
    )

    # ── Optimallaşdırma planını göstər ──────────────────────
    console.print(Rule("[bold]Optimallaşdırma Planı[/bold]"))
    rationale = get_optimization_rationale()

    for key, info in rationale.items():
        console.print(f"\n[bold cyan]{info['title']}[/bold cyan]")
        console.print(f"  Problem:  [red]{info['problem']}[/red]")
        console.print(f"  Dəyişlik: [yellow]{info['change']}[/yellow]")
        console.print(f"  Gözlənti: [green]{info['expected_impact']}[/green]")

    console.print(
        f"\n[bold]Optimallaşdırılmış parametrlər:[/bold]\n"
        f"  chunk_size:   {Config.CHUNK_SIZE} → {Config.OPT_CHUNK_SIZE}\n"
        f"  chunk_overlap: {Config.CHUNK_OVERLAP} → {Config.OPT_CHUNK_OVERLAP}\n"
        f"  retrieval_k:  {Config.RETRIEVAL_K} → {Config.OPT_RETRIEVAL_K}"
    )

    # ── Evaluate.py işlət ────────────────────────────────────
    console.print(Rule("[bold]ADDIM 1: Baseline Qiymətləndirməsi[/bold]"))
    console.print("[dim]python evaluate.py --mode baseline işlədilir...[/dim]")

    import subprocess
    result_b = subprocess.run(
        [sys.executable, "evaluate.py", "--mode", "baseline"],
        capture_output=False,
    )

    console.print(Rule("[bold]ADDIM 2: Optimallaşdırılmış Qiymətləndirmə[/bold]"))
    console.print("[dim]python evaluate.py --mode optimized işlədilir...[/dim]")

    result_o = subprocess.run(
        [sys.executable, "evaluate.py", "--mode", "optimized"],
        capture_output=False,
    )

    # ── Before/After müqayisəsi ──────────────────────────────
    console.print(Rule("[bold]Before / After Müqayisəsi[/bold]"))
    subprocess.run(
        [sys.executable, "evaluate.py", "--compare"],
        capture_output=False,
    )

    console.print(
        Panel.fit(
            "[bold green]✅ Optimallaşdırma Tamamlandı![/bold green]\n\n"
            "Nəticələr: [bold]results/[/bold] qovluğunda\n"
            "Uğursuzluq analizi: [bold]results/failure_analysis_*.md[/bold]\n\n"
            "Final test üçün:\n"
            "  [bold]python evaluate.py --holdout[/bold]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()

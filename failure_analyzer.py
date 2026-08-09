"""
src/failure_analyzer.py
─────────────────────────────────────────────────────────────
CHECKPOINT 4 (20 xal): Uğursuzluq Hallarının Sənədləşdirilməsi
─────────────────────────────────────────────────────────────

Hər uğursuz qiymətləndirmə üçün:
  1. Uğursuzluq kateqoriyası müəyyən edilir
  2. Kök səbəb analiz edilir
  3. Tövsiyə verilir

Uğursuzluq Kateqoriyaları:
  poor_retrieval   → Doğru chunk-lar tapılmayıb (similarity score aşağı)
  poor_prompt      → Kontekst var, lakin LLM cavabı yanlış formalaşdırıb
  ambiguous_question → Sual çox geniş/qeyri-müəyyən
  hallucination    → LLM sənəddə olmayan məlumat uydurub
  incomplete_answer → Bütün relevant chunk-lar gəlməyib (K az)
  threshold_too_high → Similarity threshold həddindən yüksək, düzgün chunk rədd edilib
"""

from dataclasses import dataclass, field
from typing import List, Optional

from src.evaluator import EvalResult


# ── Uğursuzluq kategoriyaları ────────────────────────────────
FAILURE_CATEGORIES = {
    "poor_retrieval": {
        "name": "Zəif Axtarış (Poor Retrieval)",
        "description": "Doğru chunk-lar tapılmayıb. Similarity score aşağı.",
        "root_cause": "chunk_size həddindən böyük, overlap az, və ya sual terminologiyası sənəddəkindən fərqli.",
        "fix": "chunk_size azalt, chunk_overlap artır, və ya query reformulation əlavə et.",
    },
    "poor_prompt": {
        "name": "Zəif Prompt (Poor Prompt)",
        "description": "Kontekst mövcuddur lakin LLM cavabı yanlış formalaşdırıb.",
        "root_cause": "System prompt kifayət qədər aydın deyil, və ya few-shot nümunə çatışmır.",
        "fix": "System prompt-u strukturlaşdır, few-shot nümunə əlavə et.",
    },
    "ambiguous_question": {
        "name": "Qeyri-müəyyən Sual (Ambiguous Question)",
        "description": "Sual çox geniş və ya çox mücərrəddir.",
        "root_cause": "RAG sistemi fokuslaşa bilmir, çox müxtəlif chunk-lar gəlir.",
        "fix": "Sorğunu daha spesifik etmək üçün query decomposition tətbiq et.",
    },
    "hallucination": {
        "name": "Halüsinasiya (Hallucination)",
        "description": "LLM sənəddə olmayan məlumat uydurub.",
        "root_cause": "Similarity threshold aşağı, və ya system prompt kifayət qədər məhdudlayıcı deyil.",
        "fix": "SIMILARITY_THRESHOLD artır, system prompt-a daha güclü məhdudlaşdırma əlavə et.",
    },
    "incomplete_answer": {
        "name": "Natamam Cavab (Incomplete Answer)",
        "description": "Cavab qismən düzgündür, lakin bütün faktlar əhatə edilməyib.",
        "root_cause": "K parametri az, bütün relevant chunk-lar gəlmir; chunk boundary problemi.",
        "fix": "RETRIEVAL_K artır (5 → 8), chunk_overlap artır.",
    },
    "threshold_too_strict": {
        "name": "Həddən Yüksək Threshold",
        "description": "Sistem düzgün chunk olmasına baxmayaraq cavab verməkdən imtina edib.",
        "root_cause": "SIMILARITY_THRESHOLD həddindən yüksək qoyulub.",
        "fix": "SIMILARITY_THRESHOLD-u 0.75-dən 0.80-ə qaldır (daha az stringent).",
    },
}


@dataclass
class FailureCase:
    """Tək bir uğursuzluq halının tam sənədləşdirilməsi."""
    question_id: str
    category: str
    question: str
    expected: str
    actual: str
    failure_category: str
    root_cause: str
    evidence: str           # Niyə bu kateqoriyaya düşdüyünün sübutu
    recommendation: str
    similarity_score: Optional[float] = None
    chunks_used: int = 0


def diagnose_failure(result: EvalResult) -> str:
    """
    Uğursuz nəticənin kök səbəbini avtomatik müəyyən edir.

    Diaqnoz məntiqi:
    1. Cavabda "mövcud deyil" varsa + sual unanswerable deyilsə → hallucination deyil, threshold_too_strict
    2. Cavab boşdursa → poor_retrieval
    3. Cavabda bəzi faktlar varsa, hamısı yoxdursa → incomplete_answer
    4. Cavab düzgün məzmunda deyilsə → poor_prompt

    Args:
        result: Uğursuz EvalResult

    Returns:
        str: failure_category açarı
    """
    actual_lower = result.actual.lower()

    # ── Hallucination: uydurulmuş məlumat ──────────────────
    hallucination_signals = [
        "uydurdum", "hesab edirəm", "düşünürəm", "ehtimal",
        # LLM unanswerable soruya cavab verərsə
    ]

    # ── "Mövcud deyil" dedisə amma sual cavablanabilir idi ─
    refusal_phrases = ["mövcud deyil", "sənədlərdə yoxdur", "tapa bilmədim"]
    gave_refusal = any(p in actual_lower for p in refusal_phrases)

    if gave_refusal and not result.question.endswith("?") is False:
        return "threshold_too_strict"

    # ── Boş cavab → retrieval uğursuz ──────────────────────
    if len(result.actual.strip()) < 30:
        return "poor_retrieval"

    # ── Bəzi faktlar var, hamısı yox → natamam ─────────────
    if result.score > 0.0 and result.score < 1.0:
        return "incomplete_answer"

    # ── Cavab mövcuddur amma tamamilə yanlışdır → prompt ───
    if result.score == 0.0 and len(result.actual) > 50:
        return "poor_prompt"

    # ── Default ─────────────────────────────────────────────
    return "poor_retrieval"


def analyze_failures(results: List[EvalResult]) -> List[FailureCase]:
    """
    Bütün uğursuz nəticələri analiz edir.

    Args:
        results: Tam EvalResult siyahısı

    Returns:
        List[FailureCase]: Sənədləşdirilmiş uğursuzluq halları
    """
    failures = []

    for result in results:
        if result.passed:
            continue

        failure_cat = diagnose_failure(result)
        cat_info = FAILURE_CATEGORIES.get(failure_cat, FAILURE_CATEGORIES["poor_retrieval"])

        evidence = _build_evidence(result, failure_cat)

        case = FailureCase(
            question_id=result.question_id,
            category=result.category,
            question=result.question,
            expected=result.expected,
            actual=result.actual,
            failure_category=failure_cat,
            root_cause=cat_info["root_cause"],
            evidence=evidence,
            recommendation=cat_info["fix"],
        )

        # EvalResult-ə failure category yazaq
        result.failure_category = failure_cat
        failures.append(case)

    return failures


def _build_evidence(result: EvalResult, failure_cat: str) -> str:
    """Uğursuzluğun sübutunu qısa şəkildə formalaşdırır."""
    snippets = {
        "poor_retrieval": (
            f"Cavab uzunluğu: {len(result.actual)} karakter. "
            f"Cavab çox qısadır və ya gözlənilən məlumatı əhatə etmir."
        ),
        "poor_prompt": (
            f"Cavab mövcuddur ({len(result.actual)} kar) amma faktlar yanlışdır. "
            f"Similarity score yüksək olduğu halda cavab düzgün deyil."
        ),
        "incomplete_answer": (
            f"Qismən uyğunluq: {result.score:.0%}. "
            f"Bəzi faktlar tapıldı, lakin hamısı əhatə edilmədi."
        ),
        "hallucination": (
            f"LLM sənəddə mövcud olmayan məlumat verdi. "
            f"Gözlənilən: imtina. Alınan: {result.actual[:100]}..."
        ),
        "threshold_too_strict": (
            f"Sistem imtina etdi, amma cavab sənəddə mövcuddur. "
            f"Threshold çox məhdudlayıcıdır."
        ),
    }
    return snippets.get(failure_cat, "Diaqnoz məlumatı mövcud deyil.")


def generate_failure_report(failures: List[FailureCase]) -> str:
    """
    Uğursuzluq hallarının Markdown hesabatını yaradır.
    evaluate.py tərəfindən report/-a yazılır.
    """
    if not failures:
        return "## ✅ Bütün suallar uğurla cavablandırıldı\n"

    lines = [
        "## ❌ Uğursuzluq Halları — Kök Səbəb Analizi\n",
        f"**Toplam uğursuzluq:** {len(failures)}\n",
    ]

    # Kateqoriyalara görə qruplaşdır
    by_cat = {}
    for f in failures:
        by_cat.setdefault(f.failure_category, []).append(f)

    lines.append("### Uğursuzluq Kateqoriyaları\n")
    for cat, cases in by_cat.items():
        cat_info = FAILURE_CATEGORIES.get(cat, {})
        lines.append(f"| {cat_info.get('name', cat)} | {len(cases)} hal |")

    lines.append("\n---\n")

    for i, f in enumerate(failures, 1):
        cat_info = FAILURE_CATEGORIES.get(f.failure_category, {})
        lines.extend([
            f"### Uğursuzluq #{i} — `{f.question_id}` ({f.category})\n",
            f"**Kateqoriya:** {cat_info.get('name', f.failure_category)}\n",
            f"**Sual:** {f.question}\n",
            f"**Gözlənilən:** {f.expected}\n",
            f"**Alınan:** {f.actual[:200]}{'...' if len(f.actual) > 200 else ''}\n",
            f"**Sübutlar:** {f.evidence}\n",
            f"**Kök Səbəb:** {f.root_cause}\n",
            f"**Tövsiyə:** {f.recommendation}\n",
            "---\n",
        ])

    return "\n".join(lines)

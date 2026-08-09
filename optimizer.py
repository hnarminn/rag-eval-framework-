"""
src/optimizer.py
─────────────────────────────────────────────────────────────
CHECKPOINT 5 (20 xal): Dəqiq Tənzimləmə / Qısa Müddətli Uyğunlaşma
─────────────────────────────────────────────────────────────

"Short-term adaptation" — 3 optimallaşdırma üsulu sınaqdan keçirilir:

A) CHUNK PARAMETRLƏRİ
   baseline:   chunk_size=800, overlap=150
   optimized:  chunk_size=500, overlap=100
   Məqsəd: poor_retrieval uğursuzluqlarını azalt

B) SYSTEM PROMPT YENİLƏNMƏSİ
   baseline:   sadə instruction
   optimized:  few-shot nümunə + daha güclü məhdudlaşdırma
   Məqsəd: poor_prompt və incomplete_answer uğursuzluqlarını azalt

C) RETRIEVAL K ARTIRMA
   baseline:  K=5
   optimized: K=8
   Məqsəd: incomplete_answer uğursuzluqlarını azalt (daha çox chunk gəlir)

⚠️ TEST SET ÇİRKLƏNMƏSİ ÖNLƏNMƏ:
   Optimallaşdırma yalnız test_dataset.json (12 sual) üzərindədir.
   holdout_dataset.json bu modulda HEÇ İSTİFADƏ EDİLMİR.
"""

from src.config import Config


# ── A) Optimallaşdırılmış Chunk Parametrləri ────────────────
OPTIMIZED_CHUNK_PARAMS = {
    "chunk_size": Config.OPT_CHUNK_SIZE,      # 500 (800-dən kiçik)
    "chunk_overlap": Config.OPT_CHUNK_OVERLAP, # 100 (nisbət eyni qalır)
    "retrieval_k": Config.OPT_RETRIEVAL_K,     # 8 (5-dən çox)
    "rationale": (
        "poor_retrieval uğursuzluqlarına cavab olaraq:\n"
        "  • chunk_size 800→500: Daha kiçik chunk-lar daha dəqiq retrieval verir\n"
        "  • overlap 150→100: Nisbət saxlanılır (~20%), mütləq ədəd azalır\n"
        "  • K 5→8: Daha çox chunk gəlir, incomplete_answer azalır"
    ),
}


# ── B) Optimallaşdırılmış System Prompt ─────────────────────
BASELINE_SYSTEM_PROMPT = """Sən sənəd analiz köməkçisisən. Yalnız verilmiş kontekst əsasında cavab ver.
Cavab kontekstdə yoxdursa: "Bu məlumat sənədlərdə mövcud deyil." de."""


OPTIMIZED_SYSTEM_PROMPT = """Sən dəqiq bir sənəd analiz köməkçisisən.

ƏSAS QAYDALAR:
1. YALNIZ aşağıdakı kontekstdən cavab ver. Öz biliyin əsasında heç vaxt əlavə etmə.
2. Cavab kontekstdə yoxdursa, MÜTLƏQ de: "Bu məlumat sənədlərdə mövcud deyil."
3. Rəqəmləri DƏQİQ ver — "təxminən" və ya "ola bilsin" işlətmə.
4. Birdən çox fakta ehtiyac varsa, hamısını cavabda qeyd et.
5. Cavabın sonunda istifadə etdiyin mənbəni göstər.

NÜMUNƏ 1 (düzgün cavab):
  Sual: Su istehlakı neçə azaldı?
  Cavab: Ağıllı suvarma sistemləri su istehlakını 28% azaltdı. [Mənbə: azerbaycan_sun_intellekt.txt]

NÜMUNƏ 2 (sənəddə olmayan cavab):
  Sual: Startapların adları nələrdir?
  Cavab: Bu məlumat sənədlərdə mövcud deyil. Yalnız 89 startapın olduğu qeyd edilir.

İndi sən cavabla:"""


def get_optimized_prompt() -> str:
    """Optimallaşdırılmış system prompt-u qaytarır."""
    return OPTIMIZED_SYSTEM_PROMPT


def get_baseline_prompt() -> str:
    """Baseline system prompt-u qaytarır."""
    return BASELINE_SYSTEM_PROMPT


def get_optimization_rationale() -> dict:
    """
    Hər optimallaşdırmanın əsaslandırmasını qaytarır.
    evaluate.py tərəfindən hesabata əlavə edilir.
    """
    return {
        "A_chunk_params": {
            "title": "A) Chunk Parametrlərinin Optimallaşdırılması",
            "problem": "poor_retrieval — chunk_size=800 həddindən böyük, dəqiq retrieval çətindir",
            "change": "chunk_size: 800→500 | chunk_overlap: 150→100 | K: 5→8",
            "expected_impact": "incomplete_answer azalır, poor_retrieval azalır",
        },
        "B_system_prompt": {
            "title": "B) System Prompt Yaxşılaşdırılması",
            "problem": "poor_prompt — LLM rəqəmləri yanlış interpret edir, çox ümumi cavab verir",
            "change": "Few-shot nümunələr əlavə edildi + rəqəm dəqiqliyi instruction",
            "expected_impact": "poor_prompt azalır, dəqiqlik artır",
        },
        "C_retrieval_k": {
            "title": "C) Retrieval K Parametrinin Artırılması",
            "problem": "incomplete_answer — K=5 az, multi-hop suallar üçün bütün chunk-lar gəlmir",
            "change": "K: 5→8",
            "expected_impact": "multi_hop kateqoriyasında dəqiqlik artır",
        },
    }

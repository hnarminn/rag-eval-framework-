"""
src/evaluator.py
─────────────────────────────────────────────────────────────
CHECKPOINT 2 (25 xal): Avtomatlaşdırılmış Qiymətləndirmə Skripti
─────────────────────────────────────────────────────────────

İki qiymətləndirmə metodu:

1. EXACT MATCH — Faktiki suallar üçün
   - key_facts siyahısındakı hər söz/rəqəm cavabda axtarılır
   - Hamısı varsa → PASS, biri yoxdursa → FAIL

2. LLM-AS-JUDGE — Açıq/izahlı suallar üçün
   - GPT-4o-mini hakim kimi çıxış edir
   - 1-5 xal verir: düzgünlük, tamlıq, uyğunluq
   - Threshold >= 3.5 → PASS

⚠️  LLM JUDGE QƏRƏZLƏRİ (Keyfiyyət Yoxlaması tələbi):
   Bu modul məlum qərəzlərə qarşı müdafiə tədbirləri tətbiq edir
   (bax: src/evaluator.py → _build_judge_prompt metodu)
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from src.config import Config


# ── Nəticə strukturu ────────────────────────────────────────
@dataclass
class EvalResult:
    question_id: str
    category: str
    question: str
    expected: str
    actual: str
    eval_type: str          # "exact_match" | "llm_judge"
    passed: bool
    score: float            # 0.0-1.0 (exact) | 1-5 (judge)
    reason: str             # Niyə PASS/FAIL
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    failure_category: Optional[str] = None  # poor_retrieval, poor_prompt, vs.


# ── Qiymətləndiricilər ──────────────────────────────────────
class Evaluator:
    """
    RAG cavablarını iki üsulla qiymətləndirir:
    exact match (faktiki) + LLM judge (açıq cavablar)
    """

    def __init__(self):
        Config.validate()
        self.judge_llm = ChatOpenAI(
            model=Config.JUDGE_MODEL,
            openai_api_key=Config.OPENAI_API_KEY,
            temperature=0,
        )

    # ────────────────────────────────────────────────────────
    # 1. EXACT MATCH
    # ────────────────────────────────────────────────────────
    def exact_match(
        self,
        question_data: dict,
        actual_answer: str,
        latency: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> EvalResult:
        """
        key_facts içindəki hər elementi cavabda axtarır.
        Hamısı varsa PASS.

        Əlavə olaraq "sənədlərdə mövcud deyil" sualları üçün
        unanswerable check aparır.
        """
        key_facts = question_data.get("key_facts", [])
        is_unanswerable = question_data.get("is_unanswerable", False)
        actual_lower = actual_answer.lower()

        # ── Unanswerable suallar üçün xüsusi yoxlama ────────
        if is_unanswerable:
            refusal_phrases = [
                "mövcud deyil",
                "sənədlərdə yoxdur",
                "tapa bilmədim",
                "not found",
                "bu məlumat",
            ]
            passed = any(p in actual_lower for p in refusal_phrases)
            reason = (
                "✅ Sistem düzgün şəkildə imtina etdi"
                if passed
                else "❌ Sistem sənəddə olmayan məlumat uydurdu (hallucination)"
            )
            score = 1.0 if passed else 0.0
        else:
            # ── Normal exact match ───────────────────────────
            found = []
            missing = []
            for fact in key_facts:
                if fact.lower() in actual_lower:
                    found.append(fact)
                else:
                    missing.append(fact)

            passed = len(missing) == 0
            score = len(found) / len(key_facts) if key_facts else 0.0
            reason = (
                f"✅ Bütün faktlar tapıldı: {found}"
                if passed
                else f"❌ Tapılmayan faktlar: {missing} | Tapılan: {found}"
            )

        cost = (tokens_in * Config.INPUT_TOKEN_PRICE +
                tokens_out * Config.OUTPUT_TOKEN_PRICE)

        return EvalResult(
            question_id=question_data["id"],
            category=question_data["category"],
            question=question_data["question"],
            expected=question_data["expected_answer"],
            actual=actual_answer,
            eval_type="exact_match",
            passed=passed,
            score=score,
            reason=reason,
            latency_sec=latency,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=cost,
        )

    # ────────────────────────────────────────────────────────
    # 2. LLM-AS-JUDGE
    # ────────────────────────────────────────────────────────
    def llm_judge(
        self,
        question_data: dict,
        actual_answer: str,
        latency: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> EvalResult:
        """
        GPT-4o-mini hakim kimi qiymətləndirir.
        1-5 xal: düzgünlük (2xal) + tamlıq (2xal) + aydınlıq (1xal)

        ⚠️ LLM Judge Qərəzlərinin Azaldılması üçün:
          - Qiymətlər üçün aydın rubrik verilir (hər kateqoriya üçün ayrıca)
          - Uzunluğa görə mükafat verilmir (cavabın uzunluğu qiymətə daxil deyil)
          - Qısa, dəqiq cavab uzun, qeyri-dəqiq cavabdan yüksək bal ala bilər
          - "Think step by step" reasoning tələb edilir (impulsiv cavabı önləyir)
        """
        judge_prompt = self._build_judge_prompt(question_data, actual_answer)
        response = self.judge_llm.invoke([HumanMessage(content=judge_prompt)])
        raw = response.content

        # Balı parse et
        score_val, breakdown = self._parse_judge_response(raw)
        passed = score_val >= Config.LLM_JUDGE_THRESHOLD

        cost = (tokens_in * Config.INPUT_TOKEN_PRICE +
                tokens_out * Config.OUTPUT_TOKEN_PRICE)

        return EvalResult(
            question_id=question_data["id"],
            category=question_data["category"],
            question=question_data["question"],
            expected=question_data["expected_answer"],
            actual=actual_answer,
            eval_type="llm_judge",
            passed=passed,
            score=score_val,
            reason=f"LLM Hakim: {score_val:.1f}/5.0 | {breakdown}",
            latency_sec=latency,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=cost,
        )

    def _build_judge_prompt(self, question_data: dict, actual_answer: str) -> str:
        """
        LLM judge üçün strukturlaşdırılmış rubrik promptu.

        Qərəz azaldma tədbirləri:
        - Hər kateqoriya ayrıca 1-2 xal ilə qiymətləndirilir
        - Cavabın uzunluğu qiymətə daxil deyil (uzunluq qərəzini önləyir)
        - Gözlənilən cavab açıq göstərilir (müqayisə əsasında qiymətləndirməni məcbur edir)
        - "Think step by step" ilk öncə düşünməyi, sonra xal verməyi tələb edir
        """
        return f"""Sən RAG sistemi çıxışlarını qiymətləndirən bir hakimsən.

SUAL: {question_data['question']}
GÖZLƏNILƏN CAVAB: {question_data['expected_answer']}
ƏSAS FAKTLAR: {question_data.get('key_facts', [])}
ALINAN CAVAB: {actual_answer}

⚠️ QİYMƏTLƏNDİRMƏ QAYDASI:
Cavabın UZUNLUĞU xal üzərində TƏSİR ETMƏ. Qısa, dəqiq cavab uzun, yayınan cavabdan yüksək bal ala bilər.
Yalnız məzmun keyfiyyətini qiymətləndir.

ADDIM 1 — İlk olaraq analiz et:
- Əsas faktlar cavabda varmı?
- Cavabda yanlış məlumat varmı?
- Cavab sualı tam əhatə edirmi?

ADDIM 2 — Aşağıdakı rubrikə görə 3 ayrı kateqoriyada xal ver:

DÜZGÜNLÜK (max 2 xal):
  2 — Bütün faktlar doğrudur, yanlış məlumat yoxdur
  1 — Əksər faktlar doğrudur, kiçik xəta var
  0 — Əsas xəta var və ya hallucination var

TAMLIK (max 2 xal):
  2 — Bütün gözlənilən məlumatlar əhatə olunur
  1 — Kənar hissələr əhatə olunur, biri çatışmır
  0 — Mühüm məlumat çatışmır

AYDINLIQ (max 1 xal):
  1 — Cavab aydın və strukturlaşdırılmışdır
  0 — Cavab qarışıq və ya çətin anlaşılır

ADDIM 3 — Cəmi xal (0-5):

Cavabın formatı MÜTLƏQ belə olsun:
DÜZGÜNLÜK: X
TAMLIK: X
AYDINLIQ: X
CƏMİ: X
ƏSAS_SƏBƏB: [bir cümlə izah]"""

    def _parse_judge_response(self, raw: str) -> tuple[float, str]:
        """Judge cavabından xalı parse edir."""
        try:
            total_match = re.search(r"CƏMİ:\s*([0-9.]+)", raw)
            reason_match = re.search(r"ƏSAS_SƏBƏB:\s*(.+)", raw)

            score = float(total_match.group(1)) if total_match else 2.5
            reason = reason_match.group(1).strip() if reason_match else "Parse xətası"
            return min(score, 5.0), reason
        except Exception:
            return 2.5, "Parse xətası — defolt xal verildi"

    def evaluate(
        self,
        question_data: dict,
        actual_answer: str,
        latency: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> EvalResult:
        """Sualın eval_type-ına görə doğru üsulu seçir."""
        eval_type = question_data.get("eval_type", "exact_match")
        if eval_type == "llm_judge":
            return self.llm_judge(
                question_data, actual_answer, latency, tokens_in, tokens_out
            )
        return self.exact_match(
            question_data, actual_answer, latency, tokens_in, tokens_out
        )

# RAG Qiymətləndirmə Çərçivəsi

> AI Çıxışının Qiymətləndirilməsi + Kiçik Model Uyğunlaşdırılması

[rag-document-chat](../rag-document-chat/) sistemini test edən, qiymətləndirən, uğursuzluqları analiz edən və optimallaşdıran tam çərçivə.

---

## Qiymətləndirmə Meyarları

| Meyar | Xal | Fayl | Strategiya |
|---|---|---|---|
| Test dəsti (15-20 sual + kənarlaşmalar) | 15 | `data/test_dataset.json` + `holdout_dataset.json` | 4 kateqoriya, holdout ayrılması |
| Avtomatlaşdırılmış qiymətləndirmə | 25 | `src/evaluator.py` | Exact Match + LLM-as-Judge (rubrik ilə) |
| Nəzarət edilən metriklər | 15 | `src/metrics.py` | Dəqiqlik, gecikm, token xərci |
| Uğursuzluq sənədləşdirilməsi | 20 | `src/failure_analyzer.py` | 5 kateqoriya, kök səbəb analizi |
| Before/after optimallaşdırma | 20 | `src/optimizer.py` + `optimize.py` | 3 optimallaşdırma strategiyası |
| Yazılı hesabat | 5 | `report/evaluation_report.md` | Metodologiya + nəticələr |

---

## Layihə Strukturu

```
rag-eval-framework/
│
├── data/
│   ├── test_dataset.json       ← 12 sual (optimallaşdırma üçün)
│   └── holdout_dataset.json    ← 5 sual (YALNIZ final test, toxunulmaz!)
│
├── src/
│   ├── config.py               ← Mərkəzi konfiqurasiya
│   ├── evaluator.py            ← Exact Match + LLM-as-Judge
│   ├── metrics.py              ← Dəqiqlik, gecikm, token xərci
│   ├── failure_analyzer.py     ← Kök səbəb analizi (5 kateqoriya)
│   └── optimizer.py            ← 3 optimallaşdırma strategiyası
│
├── results/                    ← JSON nəticə faylları (avtomatik yaranır)
├── report/
│   └── evaluation_report.md   ← Tam qiymətləndirmə hesabatı
│
├── evaluate.py                 ← Əsas qiymətləndirmə skripti
├── optimize.py                 ← Optimallaşdırma + before/after
├── .env.example
└── requirements.txt
```

---

## Tez Başlanğıc

### 1. Quraşdırma

```bash
# Hər iki repo eyni qovluqda olmalıdır:
# DEVJOİNT/
#   rag-document-chat/   ← əvvəlki layihə
#   rag-eval-framework/  ← bu layihə

cd rag-eval-framework
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### 2. API Açarı

```bash
cp .env.example .env
# .env faylını aç, OPENAI_API_KEY-i əlavə et
```

### 3. RAG sistemini hazırla

```bash
# Əvvəlcə rag-document-chat sənədləri yüklənmiş olmalıdır:
cd ../rag-document-chat
python ingest.py
cd ../rag-eval-framework
```

### 4. Qiymətləndirməni işlət

```bash
# Baseline qiymətləndirmə
python evaluate.py --mode baseline

# Optimallaşdırma (baseline → optimized → before/after)
python optimize.py

# Final holdout test (contamination önlənib!)
python evaluate.py --holdout

# Müqayisə cədvəli
python evaluate.py --compare
```

---

## Test Dataset Strukturu

### `data/test_dataset.json` — 12 Sual (Optimallaşdırma üçün)

| ID | Kateqoriya | Çətinlik | Eval Tipi |
|---|---|---|---|
| q001-q005 | `normal` | easy/medium | exact_match |
| q006-q008 | `chunk_boundary` | hard | exact_match / llm_judge |
| q009-q010 | `multi_hop` | hard | llm_judge |
| q011-q012 | `edge_case` | trick | exact_match (unanswerable) |

### `data/holdout_dataset.json` — 5 Sual (Toxunulmaz!)

> ⚠️ Bu dataset `optimize.py` tərəfindən **heç istifadə edilmir**.
> Yalnız `python evaluate.py --holdout` ilə işlədilir.
> Bu, [Goodhart's Law](https://en.wikipedia.org/wiki/Goodhart%27s_law)-un qarşısını alır.

---

## Qiymətləndirmə Üsulları

### Exact Match
```
key_facts = ["28%"]
actual = "...su istehlakını 28% azaltmışdır..."
→ PASS ✅
```

### LLM-as-Judge (Rubrik)
```
DÜZGÜNLÜK  (0-2):  faktlar doğrudur?
TAMLIK     (0-2):  gözlənilən məlumatlar əhatə olunub?
AYDINLIQ   (0-1):  cavab strukturlaşdırılmışdır?
CƏMİ       (0-5):  ≥ 3.5 → PASS
```

> ⚠️ **LLM Judge Qərəzləri:**  
> Uzunluq qərəzi, özünə üstünlük, ədədi etinasızlıq məlumdur.
> Bax: `report/evaluation_report.md` § 1.3

---

## Uğursuzluq Kateqoriyaları

| Kateqoriya | Təsviri | Həll |
|---|---|---|
| `poor_retrieval` | Doğru chunk tapılmayıb | chunk_size azalt |
| `poor_prompt` | Kontekst var, cavab yanlış | Few-shot əlavə et |
| `incomplete_answer` | Qismən cavab | K artır |
| `hallucination` | Uydurulmuş məlumat | Threshold artır |
| `threshold_too_strict` | Düzgün chunk rədd edilib | Threshold azalt |

---

## Optimallaşdırma Strategiyaları

| Strategiya | Baseline → Optimized | Məqsəd |
|---|---|---|
| **A) Chunk ölçüsü** | 800 → 500 | poor_retrieval azalt |
| **B) System prompt** | Sadə → Few-shot | poor_prompt azalt |
| **C) Retrieval K** | 5 → 8 | incomplete_answer azalt |

---

## Nəticə Faylları

`evaluate.py` hər işlədildikdə `results/` qovluğuna JSON fayl yazır:

```json
{
  "metrics": {
    "accuracy": 0.75,
    "pass_rate_str": "9/12",
    "avg_latency_sec": 3.8,
    "avg_tokens_per_query": 2100.0,
    "avg_cost_per_query_usd": 0.00032
  },
  "individual_results": [...]
}
```

---

## Tələblər

- Python 3.10+
- OpenAI API açarı
- [rag-document-chat](../rag-document-chat/) sistemi (sənədlər yüklənmiş)

---

*LangChain + ChromaDB + OpenAI stack-i ilə qurulmuşdur.*

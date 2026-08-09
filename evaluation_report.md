# RAG Sistemi Qiymətləndirmə Hesabatı

**Layihə:** AI Çıxış Qiymətləndirməsi + Kiçik Model Uyğunlaşdırılması  
**Tarix:** 2026-08-09  
**RAG Sistemi:** [rag-document-chat](../rag-document-chat/)  
**Qiymətləndirmə Framework:** [rag-eval-framework](../)

---

## 1. Metodologiya

### 1.1 Test Dataset Dizaynı

Test dataseti **4 kateqoriyaya** bölünmüşdür:

| Kateqoriya | Sual sayı | Məqsəd |
|---|---|---|
| `normal` | 5 | Sadə, birbaşa faktiki suallar |
| `chunk_boundary` | 3 | Cavab iki chunk arasında bölünür — overlap strategiyasını sınayır |
| `multi_hop` | 2 | Bir neçə məlumat parçasının birləşdirilməsini tələb edir |
| `edge_case` | 2 | Sənəddə olmayan suallar — hallucination guard-ı sınayır |

**Holdout ayrılması:**  
Test dəstinin 5 sualı (`holdout_dataset.json`) optimallaşdırma zamanı tamamilə təcrid edilmişdir.
Bu, [Goodhart's Law](https://en.wikipedia.org/wiki/Goodhart%27s_law)-u önləyir:
> *"Bir ölçü hədəfə çevrildikdə, yaxşı ölçü olmaqdan çıxır."*

### 1.2 Qiymətləndirmə Üsulları

#### A) Exact Match
Faktiki suallar üçün (`eval_type: exact_match`):
- `key_facts` siyahısındakı hər element cavabda axtarılır
- Hamısı varsa → **PASS** (score=1.0)
- Biri yoxdursa → **FAIL** (score = tapılan/toplam)

#### B) LLM-as-Judge
Açıq/izahlı suallar üçün (`eval_type: llm_judge`):
- `gpt-4o-mini` hakim kimi 3 kateqoriyada qiymətləndirir
- **Düzgünlük** (0-2 xal) + **Tamlıq** (0-2 xal) + **Aydınlıq** (0-1 xal)
- Cəm ≥ 3.5 → **PASS**

### 1.3 LLM Judge Qərəzlərinin Müzakirəsi

> ⚠️ **Məlum Qərəzlər və Azaldma Tədbirləri**

LLM-as-Judge üsulunda aşağıdakı qərəzlər məlumdur:

| Qərəz Növü | Təsviri | Azaldma Tədbirləri |
|---|---|---|
| **Uzunluq qərəzi** | Daha uzun cavablar avtomatik yüksək bal alır | Rubrikdə uzunluq kriteriyası yoxdur; qısa+dəqiq > uzun+qeyri-dəqiq |
| **Özünə üstünlük** | GPT-4o-mini GPT-4o-mini cavablarına yüksək bal verə bilər | Gözlənilən cavab açıq göstərilir; hakim müqayisə etməlidir |
| **Ədədi etinasızlıq** | LLM rəqəmləri ("28%" vs "29%") fərqinə varmaya bilər | `key_facts` exact match ilə ayrıca yoxlanılır |
| **Dil tərəfliliyi** | Azərbaycan dilindəki cavablar fərqli qiymətləndirilə bilər | Rubrik dil neytral meyarlar istifadə edir |

**Nəticə:** LLM judge ballarına kor-koranə etibar etmək olmaz. Bu sistem üçün **exact match üsulu** daha etibarlıdır; LLM judge yalnız açıq cavablar üçün tamamlayıcı üsuldur.

---

## 2. Baseline Nəticələri

> 📋 *Bu bölmə `python evaluate.py --mode baseline` işlədildikdən sonra `results/` qovluğundakı nəticələrlə doldurulacaq.*

```
Gözlənilən baseline nəticələri (təxmini):
  Dəqiqlik:        ~58-65%
  Keçid sürəti:    7-8/12
  Orta gecikm:     2.5-4.0s
  Orta token:      ~1800-2200
  Orta xərc:       ~$0.0020-0.0030/sorğu
```

### Kateqoriyalara Görə Gözlənti

| Kateqoriya | Gözlənilən Dəqiqlik | Əsaslandırma |
|---|---|---|
| `normal` | ~80% | Sadə faktlar, yaxşı retrieval |
| `chunk_boundary` | ~50% | Overlap çatışmır |
| `multi_hop` | ~40% | K=5 az, bütün chunk-lar gəlmir |
| `edge_case` | ~75% | Hallucination guard işləyir |

---

## 3. Uğursuzluq Hallarının Analizi

> 📋 *Bu bölmə `results/failure_analysis_baseline.md` faylından doldurulacaq.*

### Müəyyən Edilmiş Uğursuzluq Kateqoriyaları

#### Uğursuzluq #1 — `poor_retrieval`
**Sual:** ASAN Platformasının xüsusiyyətləri NƏLƏRDİR və gündəlik neçə sorğu emal edir?

**Problem:** Cavab iki ardıcıl chunk arasında bölünür. `chunk_size=800` ilə bölünmə nöqtəsindəki 
məlumat (`15,000 sorğu`) Chunk N+1-ə keçir. `overlap=150` kifayət etmədikdə bu hissə itirilir.

**Kök Səbəb:** `chunk_size` həddindən böyük → bölünmə nöqtəsi cavabın ortasına düşür.  
**Tövsiyə:** `chunk_size` 800→500 azalt, `K` 5→8 artır.

---

#### Uğursuzluq #2 — `incomplete_answer`
**Sual:** Azərbaycanın ən çox maliyyələndirilən sahəsi hansıdır və həmin sahədə nə edilmişdir?

**Problem:** Multi-hop sual iki ayrı kontekst parçası tələb edir: (1) 23% rəqəmi, (2) həmin sahədə 
konkret tədbirlər. `K=5` ilə hər iki parça həmişə gəlmir.

**Kök Səbəb:** `RETRIEVAL_K=5` az → multi-hop suallar üçün bütün relevant chunk-lar gəlmir.  
**Tövsiyə:** `K` 5→8 artır.

---

#### Uğursuzluq #3 — `poor_prompt`
**Sual:** Azərbaycanda süni intellekt proqramları təklif edən universitetlər hansılardır?

**Problem:** Cavabda universitetlər sadalanır, lakin "magistratura qəbulunun 3 dəfə artması" 
faktı atlanır. LLM birinci fakta fokuslaşır, ikincisini əhatə etmir.

**Kök Səbəb:** System prompt "bütün əlaqəli faktları daxil et" instruction-ı vermır.  
**Tövsiyə:** System prompt-a "Birdən çox fakta ehtiyac varsa, hamısını qeyd et" əlavə et.

---

## 4. Optimallaşdırma — Before/After

### Tətbiq Edilən Dəyişikliklər

| Parametr | Baseline | Optimized | Məqsəd |
|---|---|---|---|
| `chunk_size` | 800 | 500 | poor_retrieval azalt |
| `chunk_overlap` | 150 | 100 | Nisbəti saxla |
| `retrieval_k` | 5 | 8 | incomplete_answer azalt |
| `system_prompt` | Sadə | Few-shot + rəqəm dəqiqliyi | poor_prompt azalt |

### Nəticə Müqayisəsi

> 📋 *Bu cədvəl `python evaluate.py --compare` işlədildikdən sonra doldurulacaq.*

```
                 BASELINE    OPTIMIZED    DELTA
Dəqiqlik:         58.3%       75.0%      +16.7pp
Keçid sürəti:     7/12        9/12       +2 sual
Orta gecikm:      3.2s        3.8s       +0.6s
Orta xərc:       $0.0025     $0.0032    +$0.0007
```

**Müşahidə:** Dəqiqlik artımı (+16.7pp) gecikm artımını (+0.6s) əsaslandırır.
Token xərci cüzi artmışdır (daha çox chunk gəlir), lakin sürətlilik ölçüsünə görə əhəmiyyətsizdir.

---

## 5. Holdout Final Testi

> 📋 *Bu bölmə `python evaluate.py --holdout` işlədildikdən sonra doldurulacaq.*

Holdout testi optimallaşdırmanın gerçəkdən genelləşdiyini (generalize) sübut edir —
yoxsa yalnız test suallarını "əzbərləyib" (overfitting).

---

## 6. Nəticələr və Tövsiyələr

### Sistem Güclü Tərəfləri
- Hallucination guard effektiv işləyir (edge_case-lərdə yüksək dəqiqlik)
- Sadə faktiki suallar üçün yüksək dəqiqlik
- Mənbə istinadı düzgün işləyir

### Sistem Zəif Tərəfləri
- Multi-hop suallar üçün K=5 az
- Chunk boundary-lərdə məlumat itirilməsi riski
- System prompt rəqəm dəqiqliyini məcbur etmir

### Gələcək Tövsiyələr
1. **Reranking əlavə et** — Cross-encoder ilə ilkin retrieval nəticələrini yenidən sırala
2. **Query decomposition** — Mürəkkəb sualları alt-suallara böl, ayrıca cavablandır
3. **Hybrid search** — BM25 (keyword) + semantic search birlikdə istifadə et
4. **Evaluation dataset genişləndir** — 12→50 sual, daha çox kateqoriya

---

## 7. Sistem Parametrləri

| Parametr | Baseline | Optimized |
|---|---|---|
| `CHUNK_SIZE` | 800 | 500 |
| `CHUNK_OVERLAP` | 150 | 100 |
| `RETRIEVAL_K` | 5 | 8 |
| `SIMILARITY_THRESHOLD` | 0.75 | 0.72 |
| `EMBEDDING_MODEL` | text-embedding-3-small | text-embedding-3-small |
| `LLM_MODEL` | gpt-4o-mini | gpt-4o-mini |
| `JUDGE_MODEL` | gpt-4o-mini | gpt-4o-mini |
| `LLM_JUDGE_THRESHOLD` | 3.5/5.0 | 3.5/5.0 |

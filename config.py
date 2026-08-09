"""
src/config.py
─────────────────────────────────────────────────────────────
Mərkəzi konfiqurasiya — bütün parametrlər .env-dən oxunur
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── OpenAI ──────────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    LLM_JUDGE_THRESHOLD: float = float(os.getenv("LLM_JUDGE_THRESHOLD", "3.5"))

    # ── Baseline RAG parametrləri ───────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    RETRIEVAL_K: int = int(os.getenv("RETRIEVAL_K", "5"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.75"))

    # ── Optimallaşdırılmış parametrlər ─────────────────────
    OPT_CHUNK_SIZE: int = int(os.getenv("OPT_CHUNK_SIZE", "500"))
    OPT_CHUNK_OVERLAP: int = int(os.getenv("OPT_CHUNK_OVERLAP", "100"))
    OPT_RETRIEVAL_K: int = int(os.getenv("OPT_RETRIEVAL_K", "8"))

    # ── Modellər ────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # ── Yollar ──────────────────────────────────────────────
    RESULTS_DIR: str = os.getenv("RESULTS_DIR", "./results")
    RAG_DIR: str = os.getenv("RAG_DIR", "../rag-document-chat")

    # ── Token qiymətləri (USD per 1K token, gpt-4o-mini) ───
    INPUT_TOKEN_PRICE: float = 0.000150 / 1000   # $0.150 per 1M
    OUTPUT_TOKEN_PRICE: float = 0.000600 / 1000  # $0.600 per 1M

    @classmethod
    def validate(cls) -> None:
        if not cls.OPENAI_API_KEY:
            raise ValueError(
                "❌ OPENAI_API_KEY tapılmadı!\n"
                "   cp .env.example .env  →  API açarını əlavə edin"
            )

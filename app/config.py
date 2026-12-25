"""Configuration. All secrets come from environment variables, never from code."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
PDF_PATH = DATA_DIR / "Machine_Learning_Essentials.pdf"

FIRST_PDF_PAGE = 5   # PDF pages 1-4 are cover / preface / contents
LAST_PDF_PAGE = 48   # printed page 44, end of appendix


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


LLM_PROVIDER = env("LLM_PROVIDER", "none").lower()
GEMINI_API_KEY = env("GEMINI_API_KEY")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-2.0-flash")
LLM_BASE_URL = env("LLM_BASE_URL", "http://ollama:11434/v1")
LLM_API_KEY = env("LLM_API_KEY", "ollama")
LLM_MODEL = env("LLM_MODEL", "qwen2.5:3b")
EMBEDDINGS = env("EMBEDDINGS", "hash").lower()
TOP_K = int(env("RETRIEVAL_TOP_K", "6"))
RETRIEVAL_FUSION = env("RETRIEVAL_FUSION", "weighted").lower()
CACHE_SIZE = int(env("CACHE_SIZE", "128"))
CACHE_TTL_SECONDS = int(env("CACHE_TTL_SECONDS", "300"))

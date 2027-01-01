import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

# Directory Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
NEWS_CACHE_DIR = DATA_DIR / "news_cache"
STRATEGY_DIR = DATA_DIR / "strategy"
TRAINING_OUTPUT_DIR = DATA_DIR / "outputs" / "training"
FINAL_OUTPUT_DIR = DATA_DIR / "outputs" / "final"
IMPROVEMENT_LOG_PATH = DATA_DIR / "outputs" / "improvement_log.json"

# Ensure folders exist
for directory in [
    NEWS_CACHE_DIR,
    STRATEGY_DIR,
    TRAINING_OUTPUT_DIR,
    FINAL_OUTPUT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Crossword & Assignment Rules (mirrors check_puzzle.py)
GRID_SIZE = 9
WORD_COUNT = 8
MIN_WORD_LENGTH = 3
MAX_WORD_LENGTH = 9

VALID_TOPICS = {"sports", "entertainment", "current_affairs", "other"}

# Persona Definitions
PERSONA_CONFIG = {
    "sports_fan": {
        "favorite_topic": "sports",
        "miss_limit": 3,
        "description": "Follows cricket, football, and other sports closely; skims headlines for everything else.",
    },
    "entertainment_fan": {
        "favorite_topic": "entertainment",
        "miss_limit": 4,
        "description": "Follows films, music, and celebrities closely; skims headlines for everything else.",
    },
    "current_affairs_fan": {
        "favorite_topic": "current_affairs",
        "miss_limit": 6,
        "description": "Follows politics, business, and tech closely; skims headlines for everything else.",
    },
}

TARGET_MIN_SOLVED = 5
TARGET_MAX_SOLVED = 6

# API Keys
GUARDIAN_API_KEY = os.getenv("GUARDIAN_API_KEY", "test")

# Groq LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

# Ollama (local)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CREATOR_MODEL = os.getenv("OLLAMA_CREATOR_MODEL", "qwen3:8b")
OLLAMA_PLAYER_MODEL = os.getenv("OLLAMA_PLAYER_MODEL", "qwen3:8b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# Groq (cloud fallback)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_CREATOR_MODEL = os.getenv("GROQ_CREATOR_MODEL", "openai/gpt-oss-120b")
GROQ_PLAYER_MODEL = os.getenv("GROQ_PLAYER_MODEL", "openai/gpt-oss-20b")

# Active models used by creator_agent.py, player_agent.py, and self_improver.py
CREATOR_MODEL = OLLAMA_CREATOR_MODEL if LLM_PROVIDER == "ollama" else GROQ_CREATOR_MODEL
PLAYER_MODEL = OLLAMA_PLAYER_MODEL if LLM_PROVIDER == "ollama" else GROQ_PLAYER_MODEL

# Skip rate-limit sleeps when running locally
API_CALL_PAUSE_SEC = 0.0 if LLM_PROVIDER == "ollama" else 2.0
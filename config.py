
from pathlib import Path

APP_NAME = "NexaMind AI"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = "নিজস্ব AI সহকারী ও শেখার সিস্টেম"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

MEMORY_FILE = DATA_DIR / "memory.json"
LEARNING_FILE = DATA_DIR / "learning.json"
KNOWLEDGE_FILE = DATA_DIR / "knowledge.json"
DATABASE_FILE = DATA_DIR / "nexamind.db"

DEFAULT_LANGUAGE = "bn"
SUPPORTED_LANGUAGES = ["bn", "en"]

MAX_CONVERSATION_HISTORY = 100
MAX_MEMORY_ITEMS = 10000
MAX_KNOWLEDGE_ITEMS = 100000

DEBUG_MODE = False


def create_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


create_directories()

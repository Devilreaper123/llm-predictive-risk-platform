from pathlib import Path
import os

from dotenv import load_dotenv

# Project root: app/config.py -> app -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load .env from project root
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    load_dotenv(env_path)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY is None:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Please create a .env file at project root with GEMINI_API_KEY=..."
    )

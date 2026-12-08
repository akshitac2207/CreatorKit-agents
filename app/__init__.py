"""CreatorKit agents service.

Loads .env and sets CrewAI defaults here, so they apply before any module imports crewai.
"""

import os

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
_AGENTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CREWAI_STORAGE_DIR", os.path.join(_AGENTS_DIR, ".crewai"))

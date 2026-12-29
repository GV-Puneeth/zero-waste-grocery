"""Frontend Streamlit presentation layer package."""

from pathlib import Path
import sys

_FRONTEND_DIR = Path(__file__).resolve().parent
if str(_FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(_FRONTEND_DIR))

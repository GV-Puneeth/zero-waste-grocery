"""Zero-Waste Grocery root bootstrap and package path setup.

Exposes the `frontend/`, `backend/`, and `tools/` top-level subtrees on `sys.path`
while preserving direct module imports and relative path defaults from the repo root.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
BACKEND_DIR = PROJECT_ROOT / "backend"
TOOLS_DIR = PROJECT_ROOT / "tools"


def ensure_layer_paths() -> None:
    """Register `frontend/`, `backend/`, and `tools/` on `sys.path` once."""
    for layer_dir in (FRONTEND_DIR, BACKEND_DIR, TOOLS_DIR):
        layer_str = str(layer_dir)
        if layer_dir.is_dir() and layer_str not in sys.path:
            sys.path.insert(0, layer_str)


ensure_layer_paths()

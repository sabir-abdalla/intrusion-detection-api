"""Pytest bootstrap for the intrusion-detection API test suite.

``pytest`` is often invoked from an arbitrary working directory (an IDE, a
wrapper script, or ``python -m pytest %TEMP%\\...\tests``).  Adding the project
root to ``sys.path`` here - before ``tests/test_api.py`` is imported - guarantees
that ``import src.main`` resolves to this checkout in every case.
"""

from __future__ import annotations

import sys
from pathlib import Path

#: Directory that contains the ``src`` package (tests/ -> project root).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

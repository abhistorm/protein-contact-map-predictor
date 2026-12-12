"""Pytest configuration: make the repository root importable.

The tests are written with ``unittest.TestCase`` so they also run
under ``python3 -m unittest`` on machines without pytest.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

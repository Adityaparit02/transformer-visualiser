"""Put the project root on ``sys.path`` so ``import transformer_viz`` works.

``pytest.ini`` already sets ``pythonpath = .``; this file keeps a bare
``pytest tests/`` working on older runners too.
"""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

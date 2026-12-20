"""Make the v2 command modules importable when pytest starts in the v1 root."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

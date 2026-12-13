"""Every script of ``examples/`` runs to the end.

The documents quote these scripts (``test_readme_examples.py``); this runs
them, so the code a reader copies is code that works. Each script runs in its
own process with a backend that draws nothing. Marked ``examples``: CI runs
them with the rest, and ``pytest -m "not examples"`` leaves them out locally.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "examples").glob("*.py"))

pytestmark = pytest.mark.examples


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_the_example_runs(script):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]

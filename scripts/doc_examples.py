"""Run every ```python block of README.md and docs/**/*.md, and the tutorial notebook, in fresh interpreters.

Each example runs in a temporary directory that copies tutorial/ so that the
examples' relative data paths resolve. The code cells of the notebook run as
one script there: it takes the folder with pyproject.toml as its root and,
with WRITE_DOC_FIGURES = True, saves its figures to docs/figures below it, so
the directory has both and the checkout keeps its figures. Usage: python
scripts/doc_examples.py
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
NOTEBOOK = ROOT / "tutorial" / "tutorial-pyDRTtools.ipynb"


def examples():
    """Yield ``(label, code)`` of every documentation block and of the notebook."""
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]:
        for number, code in enumerate(BLOCK.findall(path.read_text(encoding="utf-8")), 1):
            yield f"{path.relative_to(ROOT)} block {number}", code
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    yield str(NOTEBOOK.relative_to(ROOT)), "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def main():
    sys.stdout.reconfigure(errors="backslashreplace")  # a failed example's output may not fit the console encoding
    # The examples print Greek letters: UTF-8 on both ends of the pipe, whatever the console encoding (cp1252 on Windows).
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    failures = 0
    for label, code in examples():
        with tempfile.TemporaryDirectory() as work:
            shutil.copytree(ROOT / "tutorial", Path(work) / "tutorial")
            (Path(work) / "pyproject.toml").touch()
            (Path(work) / "docs" / "figures").mkdir(parents=True)
            start = time.time()
            run = subprocess.run(
                [sys.executable, "-c", code], cwd=work, env=env, capture_output=True, encoding="utf-8", errors="replace"
            )
        print(f"{'ok' if run.returncode == 0 else 'FAILED':6} {label} ({time.time() - start:.0f} s)", flush=True)
        if run.returncode:
            failures += 1
            print(run.stdout + run.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""MkDocs hook: build the documentation in Python's UTF-8 mode, whatever the encoding of the console.

mkdocstrings-python formats every signature of the API reference by piping it to ``ruff format`` in the locale
encoding. Under Windows code page 1252 a signature that holds "Ω", such as the default ``impedance_unit`` of the
result classes, stops ``mkdocs build`` with a ``UnicodeEncodeError``. When the locale encoding is not UTF-8, this hook
runs the same command again with ``-X utf8`` and ends with its exit code, so no environment variable is needed.
"""

import locale
import subprocess
import sys


def on_startup(*, command, dirty):
    if sys.flags.utf8_mode or locale.getencoding().lower().replace("-", "") == "utf8":
        return
    raise SystemExit(subprocess.call([sys.executable, "-X", "utf8", "-m", "mkdocs", *sys.argv[1:]]))

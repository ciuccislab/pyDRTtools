"""Warnings of a run: attributed to the caller's line and kept with the result of the run in progress.

Every warning of the package goes through :func:`warn`. What is collected, recorded or silenced belongs to
a thread or context: nothing here changes the warning filters or ``warnings.showwarning``, which all
threads share.
"""

from __future__ import annotations

import contextlib
import os
import warnings
from contextvars import ContextVar

# Inside a run: the list of the texts of its warnings; each thread or context has its own value.
_run_warnings = ContextVar("run_warnings", default=None)
# Inside record_warnings(): the lists recording the texts of every warning, innermost last.
_recorders = ContextVar("warning_recorders", default=())
# Inside silence_warnings(): True, and the warnings are neither shown, collected nor recorded.
_silenced = ContextVar("warnings_silenced", default=False)


@contextlib.contextmanager
def collect_run_warnings():
    """Collect the texts passed to :func:`warn_in_run` into the yielded list."""
    token = _run_warnings.set([])
    try:
        yield _run_warnings.get()
    finally:
        _run_warnings.reset(token)


@contextlib.contextmanager
def record_warnings():
    """Record the texts of the warnings that pyDRTtools raises in this thread or context into the yielded list.

    Each text is recorded once, whatever the filters, and the warnings are still shown as the filters say;
    a warning that they turn into an error is raised instead. Unlike ``warnings.catch_warnings(record=True)``,
    other threads' warnings are not recorded and nothing changes for them.
    """
    recorded = []
    token = _recorders.set((*_recorders.get(), recorded))
    try:
        yield recorded
    finally:
        _recorders.reset(token)


@contextlib.contextmanager
def silence_warnings():
    """Neither show, collect nor record the warnings that pyDRTtools raises in this thread or context."""
    token = _silenced.set(True)
    try:
        yield
    finally:
        _silenced.reset(token)


# Frames in these files are skipped: the package, and contextlib for its context managers inside a pyDRTtools call.
# contextlib without its extension: Python 3.12 matches a prefix against the file name less its last character.
_INTERNAL_FILE_PREFIXES = (os.path.dirname(__file__) + os.sep, os.path.splitext(contextlib.__file__)[0])


def warn(message, category=UserWarning):
    """Call ``warnings.warn`` attributed to the first frame outside pyDRTtools, the caller's line; record the text."""
    if _silenced.get():
        return
    warnings.warn(message, category, skip_file_prefixes=_INTERNAL_FILE_PREFIXES)
    for recorded in _recorders.get():
        if message not in recorded:
            recorded.append(message)


def warn_in_run(message, category=RuntimeWarning):
    """Call :func:`warn` and keep the text with the run in progress."""
    if _silenced.get():
        return
    collected = _run_warnings.get()
    if collected is not None and message not in collected:
        collected.append(message)
    warn(message, category)

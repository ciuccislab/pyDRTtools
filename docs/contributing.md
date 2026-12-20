# Contributing

Bug reports and pull requests are welcome at
<https://github.com/ciuccislab/pyDRTtools>. For a bug, include the output of
`python -m pyDRTtools --about` and, if possible, the spectrum.

## Environment

Use Python 3.12 to 3.14, in a folder that no cloud client syncs: git and the
tests stall on files that such a client keeps online only. One environment is
enough:

```bash
git clone https://github.com/ciuccislab/pyDRTtools.git
cd pyDRTtools
python -m pip install -e ".[dev,docs]"
pre-commit install          # optional: ruff on every commit
```

The package folder `pyDRTtools/` sits directly in the checkout, which is
itself named `pyDRTtools`. Python looks for imports in the current folder
first, so Python started in the folder *above* the checkout (`python -c`,
`python -m`, an interactive session or a notebook) finds the checkout folder,
which has no `__init__.py`, and imports it as an empty namespace package
instead of the editable install. `import pyDRTtools` then succeeds, but
`from pyDRTtools import run_simple` fails with
`cannot import name 'run_simple' from 'pyDRTtools' (unknown location)`, and
`python -m pyDRTtools --about` fails the same way. Run Python from inside the
checkout, or test an installed wheel from any other folder. When in doubt,
check which code you are running:

```bash
python -c "import pyDRTtools; print(pyDRTtools.__file__)"
```

It prints the path of `pyDRTtools/__init__.py` in the checkout you meant, or
`None` for the namespace package.

## Checks

`scripts/verify.sh` runs the checks of the code, in order (CI also builds the
documentation and runs its examples, `mkdocs build --strict` and
`scripts/doc_examples.py` below):

1. `ruff check .` and `ruff format --check .`;
2. the full test suite, slow tests included;
3. `scripts/golden.py --check`, which compares Simple, Bayesian, BHT and peak
   outputs on 20 spectra with stored references in `tests/golden/`
   (also run by CI weekly, on manual runs and for release tags);
4. `scripts/gui_smoke.py`, which drives the real window offscreen;
5. `scripts/cli_smoke.sh`, which runs the command line on example data.

```bash
bash scripts/verify.sh
python -m pytest -q                          # quick lane, slow tests skipped
QT_QPA_PLATFORM=offscreen python -m pytest -m gui
python -m mkdocs build --strict              # documentation
python scripts/doc_examples.py               # every Python example in README.md and docs/, and the notebook's code
python scripts/boundary20.py --jobs 8        # the Boundary20 study: 20 RC spectra, 3 workflows, 4 grids
```

The documentation builds in Python's UTF-8 mode on every system.
mkdocstrings pipes each signature to a formatter in the encoding of the
console, and under Windows code page 1252 a signature that holds "Ω" stopped
the build with a `UnicodeEncodeError`. The hook `scripts/mkdocs_hooks.py`
(named in `mkdocs.yml`) now starts the build again in UTF-8 mode when the
console encoding is another one, so `PYTHONUTF8=1` is no longer needed.

The pre-commit hook pins one Ruff version for everyone (`ruff-pre-commit` in
`.pre-commit-config.yaml`), of the same minor version as the range that CI and
the `dev` extra install. Run `python -m pre_commit run --all-files` to check
the whole checkout.

The read-only CI workflow (`.github/workflows/ci.yml`) runs on pull requests
and pushes to `master`, `main` and `release/**`. It runs the tests without
slow and GUI tests on Python 3.12, 3.13 and 3.14 on Linux and
3.12 and 3.14 on Windows and macOS; the same lane on Python 3.12 with exactly
the minimum versions declared in `pyproject.toml` on Linux and Windows (job
`minimum-versions`, pinned in `.github/minimum-constraints.txt`; raise a lower
bound in both files together); the GUI smoke test, the command-line smoke
test, the documentation examples and the GUI tests on all three systems; Ruff,
pre-commit and the documentation build on Linux and Windows, on Windows also
with UTF-8 mode off; and the built wheel, installed and run from outside the
checkout, on all three systems. Weekly runs, manual runs and release tags add
the golden comparison, the whole suite with the slow tests on Linux and Windows,
the manual with TeX Live and the build and self-test of the Windows
application and installer.

## Rules

- **Less code.** Prefer deleting to adding. One home per concept: one options
  dataclass and one result dataclass per method, validated once at the public
  boundary, and one implementation of every helper. Search before writing a
  new helper.
- **No numerical changes by accident.** The golden outputs, the legacy
  equivalence tests and the analytic recovery tests pin the numbers. A change
  that alters results needs a scientific justification in the pull request;
  regenerate only the affected golden cases with
  `scripts/golden.py --update` (`--dataset`, `--group` and `--case` restrict
  it) and show a before/after table. A restricted update is for the
  environment named by `recorded_on` in `tests/golden/index.json`; in any
  other, re-record every case, since goldens of two environments meet the
  recorded tolerance classes in neither. In another environment, CI included,
  `--check` still gates the fixed-λ results (to roundoff) and every λ that a
  score selected (it must be a minimum of that score there too); the script's
  docstring gives the rules.
- **Tests check behaviour**: numbers, user-visible outputs and raised errors,
  never source text, docs text or import graphs (a configuration file that must
  agree with the code, such as the installer script, is data). Tests patch the module that
  defines a function; the package has no injection parameters or re-exports
  kept for tests. A new test failure is fixed, never deselected.
- **Methods do what their names say.** A λ selector never falls back to
  another one silently: the one [lower-end fallback](methods/lambda-selection.md#lower-end-fallback)
  is set by `fallback_on_boundary`. The default `"auto"` setting accepts a
  qualifying `blocked-kf-1se` selection when it is larger or ties at the lower
  bound. On the default grid, the check also applies to an interior selection
  whose counterpart on the legacy grid lies on the lower bound. A fallback
  raises a warning and records both the requested and effective methods.
  Problems produce warnings and diagnostic fields, not hidden substitutions.
- **Documentation.** Public functions have a short numpydoc docstring; private
  helpers one line or none. Comments explain why, not history. Every code
  example in the README and in `docs/` must run.
- **Compatibility.** The `pyDRTtools` API, the GUI and the command line are
  public; other modules may change.
- Style is ruff's, configured in `pyproject.toml`. E731 and E741 stay disabled
  so that mathematical code keeps its notation.

## Releases

Keep the version in `pyDRTtools/_version.py` and `CITATION.cff` in sync.
Omit `date-released` during development. For a release, set it to the date
of the annotated `vX.Y.Z` tag.

Pushing a `v*` tag triggers `release.yml`. It calls the full CI workflow,
checks the tag against the version and release date, builds and checks
the sdist and wheel, and uploads them to TestPyPI. Publishing to PyPI
is a separate manual step. The Windows app workflow also runs on the tag
and stores the installer as a workflow artifact.

Before tagging, run the full CI by hand (Actions > CI > Run workflow),
build the sdist and the wheel with `python -m build`, check them with `twine check`, install the
wheel in a fresh environment and run `scripts/gui_smoke.py --installed` and
the CLI on the example data.

Before the tag, execute the tutorial notebook with the release code, so that
its stored outputs and the two figures it writes to `docs/figures/` with
`WRITE_DOC_FIGURES = True` in its first cell (one is the figure of the
README) are those of the release; set it back to `False` afterwards:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False tutorial/tutorial-pyDRTtools.ipynb
```

Build a local copy of this site with `python -m mkdocs build --strict`.
The separate `docs.yml` workflow builds and deploys the site on pushes to
`master` or `main` and on manual runs. Deployment requires GitHub Actions
as the source in the repository's Pages settings.

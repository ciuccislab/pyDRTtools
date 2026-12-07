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

## Checks

`scripts/verify.sh` runs the checks of the code, in order (CI also builds the
documentation and runs its examples, the last two commands below):

1. `ruff check .` and `ruff format --check .`;
2. the full test suite, slow tests included;
3. `scripts/golden.py --check`, which compares Simple, Bayesian, BHT and peak
   outputs on 20 spectra with stored references in `tests/golden/`
   (also run by CI for releases, scheduled runs and manual runs);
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

Besides the newest versions, CI runs the tests without slow and GUI tests on
Python 3.12 with exactly the minimum versions declared in `pyproject.toml`
(job `minimum-versions`, pinned in `.github/minimum-constraints.txt`); raise
a lower bound in both files together.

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
  is set by `fallback_on_boundary` (`"auto"` by default: only when `blocked-kf-1se` selects a larger λ inside the interval,
  and on the default grid also after an interior selection whose counterpart on the legacy grid lies on the lower end;
  `True` always; `False` never), and it warns and records the requested and the effective method.
  Problems produce warnings and diagnostic fields, not hidden substitutions.
- **Documentation.** Public functions have a short numpydoc docstring; private
  helpers one line or none. Comments explain why, not history. Every code
  example in the README and in `docs/` must run.
- **Compatibility.** The `pyDRTtools` API, the GUI and the command line are
  public; other modules may change.
- Style is ruff's, configured in `pyproject.toml`. E731 and E741 stay disabled
  so that mathematical code keeps its notation.

Add a line to `CHANGELOG.md` for every user-visible change.

## Releases

The version lives in `pyDRTtools/_version.py`; `CITATION.cff` repeats it with
the release date. Pushing an annotated tag (`git tag -a vX.Y.Z`) that matches
both, made on the day in `date-released`, makes `release.yml` run the full CI,
build the sdist and the wheel, check them with `twine check` and upload them
to TestPyPI. Before publishing to PyPI by hand, install the wheel in a fresh
environment and run `scripts/gui_smoke.py --installed` and the CLI on the
example data.
After publishing, remove the clause of `README.md` and
`docs/installation.md` that says PyPI still serves 0.2.

Before the tag, execute the tutorial notebook with the release code, so that
its stored outputs and the two figures it writes to `docs/figures/` with
`WRITE_DOC_FIGURES = True` in its first cell (one is the figure of the
README) are those of the release; set it back to `False` afterwards:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False tutorial/tutorial-pyDRTtools.ipynb
```

`docs.yml` builds this site with `mkdocs build --strict` on every push to the
main branch and publishes it to GitHub Pages (Settings > Pages > Source:
GitHub Actions).

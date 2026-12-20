# Installation

pyDRTtools supports Python 3.12 to 3.14 on Linux, macOS and Windows. The
numerical core needs NumPy, SciPy, pandas and threadpoolctl. The GUI
needs PyQt5 and Matplotlib, which the `gui` extra installs.

## With pip

From a source checkout or an unpacked source archive, in the folder that
contains `pyproject.toml`:

```bash
python -m pip install ".[gui]"            # GUI and scripting
python -m pip install .                   # headless scripting only
python -m pip install -e ".[gui]"         # editable, for development
```

The headless install never imports Qt or Matplotlib, so it works on servers
and in batch jobs. Plotting helpers in `pyDRTtools.plotting` need Matplotlib.

From PyPI, the same commands take the package name instead of the dot:

```bash
python -m pip install "pyDRTtools[gui]"
```

PyPI serves the newest published version that supports your Python, which
need not be this version. Check with `python -m pyDRTtools --version`.

## With Conda

Conda can supply the compiled dependencies; pip then installs pyDRTtools only:

```bash
conda create -n drt -c conda-forge python=3.12 numpy scipy pandas threadpoolctl matplotlib pyqt pip
conda activate drt
python -m pip install --no-deps pyDRTtools
```

`pyqt` is the Conda name of PyQt5. Use `--no-deps` only in this route, where
Conda has already installed every dependency. On Windows, run the commands in
Anaconda Prompt.

On Intel machines the NumPy of Anaconda's `defaults` channel uses Intel MKL,
which repeats its last bits from process to process, and so a seeded Bayesian
run, only with the environment variable `MKL_CBWR` set. pyDRTtools sets
`MKL_CBWR=AUTO` when it is imported before NumPy (the GUI and the command line
always are); in a script that imports NumPy first, set the variable before
Python starts
([Chains, seeds and convergence](methods/bayesian.md#chains-seeds-and-convergence)).
MKL does not exist on Apple Silicon: there the NumPy and SciPy wheels from PyPI
use Apple's Accelerate, and `MKL_CBWR` has no effect.

## Windows installer without Python

`pyDRTtools-<version>-Windows-x64-Setup.exe` installs the GUI as a standalone
application for the current user, without Python and without administrator
rights, with a Start-menu entry and an optional desktop shortcut. It contains
the GUI only; scripting and `pyDRTtools batch` need the pip or Conda install.
The installer is not code-signed, so Windows SmartScreen may warn when it is
first opened (More info > Run anyway). To build it from a checkout, see
`packaging/windows/README.md`.

## Check the installation

```bash
python -m pyDRTtools --version
python -m pyDRTtools --about     # package, Python, platform and dependency versions
pyDRTtools                       # opens the GUI
```

Without the `gui` extra the GUI command exits with a message naming the
missing packages. Other ways to start the GUI are in the [user guide](user-guide.md#the-gui).

# Windows application and installer

A standalone `pyDRTtools.exe` (PyInstaller, no Python needed on the target
machine) and a per-user installer (Inno Setup 6, no administrator rights).

## Build

On Windows, with 64-bit Python 3.12 or newer and
[Inno Setup 6](https://jrsoftware.org/isdl.php) installed (for all users or
only for you), run from any folder:

```bat
packaging\windows\build.bat
```

It creates a build environment in `build\windows\venv`, installs this checkout
with its GUI and PyInstaller, builds `build\windows\dist\pyDRTtools\`, runs the
self-test of the built executable and writes
`build\windows\pyDRTtools-<version>-Windows-x64-Setup.exe`. Set `PYTHON` to use
another interpreter than `py -3.12`. The `Windows app` workflow runs the same
script on a version tag or by hand and keeps the installer as an artifact.

## Files

| File | Purpose |
| --- | --- |
| `build.bat` | the build, in five steps |
| `pyDRTtools_app.py` | entry point: `multiprocessing.freeze_support()`, then the GUI; `--self-test LOG` checks a build |
| `pyDRTtools.spec` | PyInstaller specification |
| `pyDRTtools.iss` | Inno Setup script; the version comes from `pyDRTtools/_version.py` through `build.bat` |
| `pyDRTtools.ico` | icon of the executable and the installer; the GUI uses `pyDRTtools/assets/pyDRTtools.png` |

## Notes

- The self-test creates the main window, then runs the bundled example through a
  Simple run, a Bayesian run with two chains in parallel processes, a BHT run
  and a peak analysis, so a SciPy module PyInstaller missed fails the build. A
  build without `freeze_support()` would open a new copy of the application for
  each chain process instead.
- The installer keeps the AppId of the 2.2.10 installer, so it replaces an
  earlier installation, and deletes the old `_internal` folder first.
- `VersionInfoVersion` needs a numeric version such as `2.4.6`; a version like
  `2.4.6.dev0` stops the Inno Setup step.
- The executable and the installer are not code-signed, so Windows SmartScreen
  warns when they are first opened (More info > Run anyway).

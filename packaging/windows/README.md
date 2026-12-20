# Windows application and installer

A standalone `pyDRTtools.exe` (PyInstaller, no Python needed on the target
machine) and a per-user installer (Inno Setup 6, no administrator rights).

## Build

On Windows, with 64-bit Python 3.12 to 3.14 from python.org and
[Inno Setup 6](https://jrsoftware.org/isdl.php) installed (for all users or
only for you), run from any folder:

```bat
packaging\windows\build.bat
```

It creates a build environment in `build\windows\venv`, installs this checkout
with its GUI and PyInstaller, builds `build\windows\dist\pyDRTtools\`, runs the
self-test of the built executable and writes
`build\windows\pyDRTtools-<version>-Windows-x64-Setup.exe`. Set `PYTHON` to use
another python.org interpreter than `py -3.12`. A conda Python is refused:
PyInstaller does not collect the `ffi` DLL that its `_ctypes` module loads from
`Library\bin`, so an application built from it could not start. Full CI runs the same script to
verify the build and discards the installer. To download an installer, use
the separate `Windows app` workflow. It runs manually or on a `v*` tag and
keeps the installer as a workflow artifact.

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
  each chain process instead, and a build whose chain processes cannot start
  fails the self-test rather than running the chains one after the other. The
  self-test is stopped after 600 s: an application that cannot start waits on
  an error dialog.
- The installer has a fixed AppId, so it replaces an existing installation,
  and deletes the `_internal` folder of that installation first.
- `VersionInfoVersion` needs a numeric version such as `2.5.2`; a version like
  `2.5.2.dev0` stops the Inno Setup step.
- The executable and the installer are not code-signed, so Windows SmartScreen
  warns when they are first opened (More info > Run anyway).

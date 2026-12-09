# PyInstaller specification of the Windows application; build.bat runs it.
# Output: <distpath>/pyDRTtools/pyDRTtools.exe with its libraries in _internal/.

from pathlib import Path

from PyInstaller.utils.hooks import collect_all

HERE = Path(SPECPATH)

# The whole package with its data (example spectrum, icon).
datas, binaries, hiddenimports = collect_all("pyDRTtools")

analysis = Analysis(
    [str(HERE / "pyDRTtools_app.py")],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    # Other Qt bindings and the Tk backend of matplotlib are never used; the test tools are not needed.
    excludes=["PySide2", "PySide6", "PyQt6", "tkinter", "IPython", "pytest", "hypothesis"],
)
python_archive = PYZ(analysis.pure)
executable = EXE(
    python_archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="pyDRTtools",
    console=False,
    upx=False,
    icon=str(HERE / "pyDRTtools.ico"),
)
COLLECT(executable, analysis.binaries, analysis.datas, upx=False, name="pyDRTtools")

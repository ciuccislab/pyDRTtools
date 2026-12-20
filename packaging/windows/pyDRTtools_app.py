"""Entry point of the frozen Windows application built by build.bat.

``multiprocessing.freeze_support()`` comes first: a Bayesian run with
``parallel=True`` starts its chains in spawned processes, and in a frozen
executable each of them starts this program again. The imports are therefore
inside the functions, so a chain process does not load Qt.

``pyDRTtools.exe --self-test LOG`` checks a build without showing a window: it
creates the main window, runs the bundled example through a Simple run, a
Bayesian run with two chains in parallel processes, a BHT run and a peak
analysis, so that every method's SciPy modules are known to be in the build,
and writes ``ok`` or the traceback to LOG. The exit code is 0 on success. A
Bayesian run whose chains could not run in parallel processes falls back to
sequential chains with the same draws; the self-test fails then, because the
build's worker processes do not work.
"""

import multiprocessing
import sys


def self_test(log):
    import traceback
    import warnings

    try:
        from PyQt5 import QtWidgets

        from pyDRTtools import GUI, api, example_eis_path, run_warnings

        _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = GUI.GUI()
        if window.windowIcon().isNull():
            raise RuntimeError("the application icon is missing from the build")
        window.close()
        spectrum = api.load_eis_file(example_eis_path())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # short chains warn of their effective sample size
            api.run_simple(spectrum)
            with run_warnings.record_warnings() as recorded:
                api.run_bayesian(spectrum, n_chains=2, parallel=True, seed=0, NMC_sample=60, burn_in=20)
            fallback = [text for text in recorded if text.startswith("parallel=True")]
            if fallback:
                raise RuntimeError("the chains did not run in parallel processes: " + " ".join(fallback))
            bht = api.run_bht_consistency(spectrum)
            if bht.status != "ok" or bht.message:  # optimizer and quadrature failures are reported, not raised
                raise RuntimeError(f"BHT run: {bht.status}: {bht.message}")
            api.run_peak_analysis(spectrum)
    except BaseException:
        text, code = traceback.format_exc(), 1
    else:
        text, code = "ok\n", 0
    with open(log, "w", encoding="utf-8") as file:
        file.write(text)
    return code


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        return self_test(sys.argv[2])
    from pyDRTtools.GUI import launch_gui

    launch_gui()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())

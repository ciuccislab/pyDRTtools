"""Drive the pyDRTtools GUI offscreen and capture screenshots and plot views for the manual."""

import os
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1])  # repo copy
OUT = Path(sys.argv[2])  # figures folder
EXPORTS = OUT.parent / "exports"
OUT.mkdir(parents=True, exist_ok=True)
EXPORTS.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# The offscreen screen has 100 dpi; at scale 2 the screenshots have a device pixel ratio of 2.08 and stay sharp.
os.environ.setdefault("QT_SCALE_FACTOR", "2")
if sys.platform == "win32":
    # The offscreen platform of Windows reads its fonts from QT_QPA_FONTDIR; without it every text is blank.
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
sys.path.insert(0, str(ROOT))

from PyQt5 import QtCore, QtWidgets  # noqa: E402

from pyDRTtools import GUI as gui_module  # noqa: E402
from pyDRTtools import layout as layout_module  # noqa: E402

PLOT_SIZE = (10.86, 7.48)  # inches: the plot views of the manual


def main():
    global window, ui, app
    DATA = ROOT / "tutorial" / "data" / "2ZARC3.csv"
    open_path = [str(DATA)]
    next_path = []
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (open_path[0], ""))
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (next_path.pop(0) if next_path else "", ""))
    box = QtWidgets.QMessageBox
    for name in ("critical", "warning"):
        f = staticmethod(lambda _p, title, text, *a, **k: print("BOX", title, text[:300]) or box.Ok)
        setattr(box, name, f)
        setattr(gui_module._MessageBox, name, f)
    box.information = staticmethod(lambda *a, **k: box.Ok)
    box.question = staticmethod(lambda *a, **k: box.No)

    dialogs = []

    def fake_exec(self, *a, **k):
        dialogs.append(self)
        return box.Cancel

    box.exec = box.exec_ = fake_exec

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    gui_module.configure_qt_high_dpi_attributes()
    app = QtWidgets.QApplication([])
    window = gui_module.GUI()
    # On a display the left panel takes its full width. Offscreen, wider style metrics leave it at its minimum
    # width, where the scroll bar covers the right edge of the Settings fields.
    window.ui.left_panel.setMinimumWidth(layout_module.LEFT_PANEL_MAX_WIDTH)
    window.resize(1320, 900)
    window.show()
    ui = window.ui

    def pump(n=5):
        for _ in range(n):
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)

    def wait(label):
        t = time.monotonic()
        pump()
        while window._worker is not None:
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)
            time.sleep(0.02)
        pump(10)
        print(f"{label}: {time.monotonic() - t:.1f} s; lambda {ui.lambda_used_entry.text()} R {ui.r_inf_entry.text()}")

    def show_box(d):
        if sys.platform == "win32" and app.platformName() == "offscreen":
            # Qt 5.15.2 asks the platform for the system menu of a QMessageBox that it shows, and the offscreen
            # platform of Windows has none: the process dies with an access violation. The box is shown as the
            # dialog it is; QMessageBox still sets its size, on the layout request that showing it posts.
            d.showEvent = lambda event: QtWidgets.QDialog.showEvent(d, event)
        d.show()

    def grab(widget, name):
        widget.grab().save(str(OUT / f"{name}.png"))

    def view(v, name, pdf=True):
        window.plotting_callback(v)
        pump()
        if pdf:
            # At a fixed size, not that of the plot panel, which changes with the width of the left panel.
            figure = window._canvas.figure
            size = figure.get_size_inches()
            figure.set_size_inches(PLOT_SIZE, forward=False)
            figure.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})  # no build date in the figure
            figure.set_size_inches(size, forward=False)

    def export(label):
        for kind, method, ext in (("drt", window.export_DRT, "csv"), ("eis", window.export_EIS, "csv")):
            next_path.append(str(EXPORTS / f"{label}_{kind}.{ext}"))
            method()
            pump()

    pump()
    grab(window, "gui_empty")
    grab(ui.settings_box, "box_settings")
    grab(ui.rbf_box, "box_rbf")
    grab(ui.bayesian_box, "box_bayesian")
    grab(ui.run_box, "box_run")
    grab(ui.peak_box, "box_peak")
    grab(ui.export_box, "box_export")

    window.import_file()
    pump(10)
    grab(window, "gui_imported")
    view("EIS_data", "plot_import_nyquist")

    # The examples of the manual use mGCV, the fitted inductance, the 95% band and no τ window markers, not the
    # start-up settings of the window (custom lambda, no inductance, 99%, 1/(2πf) markers).
    ui.lambda_choice.setCurrentIndex(ui.lambda_choice.findData("mGCV"))
    ui.induct_choice.setCurrentIndex(ui.induct_choice.findData(1))
    ui.credible_level_choice.setCurrentIndex(ui.credible_level_choice.findData(0.95))
    ui.window_markers_choice.setCurrentIndex(ui.window_markers_choice.findData("off"))
    pump()

    # Simple, Gaussian
    window.simple_run_callback()
    wait("simple")
    view("DRT_data", "plot_simple_drt_gauss")
    grab(window, "gui_simple")
    # From the window, which paints the background of the view bar, with the DRT view selected.
    bar = ui.show_layout
    window.grab(QtCore.QRect(bar.mapTo(window, QtCore.QPoint(0, 0)), bar.size())).save(str(OUT / "view_tabs.png"))
    for v, n in (
        ("EIS_data", "plot_simple_nyquist"),
        ("Magnitude", "plot_simple_mag"),
        ("Phase", "plot_simple_phase"),
        ("Re_data", "plot_simple_re"),
        ("Im_data", "plot_simple_im"),
        ("Re_residual", "plot_simple_re_res"),
        ("Im_residual", "plot_simple_im_res"),
    ):
        view(v, n)
    grab(ui.run_box, "box_run_after")
    export("simple")
    next_path.append(str(EXPORTS / "simple_fig.png"))
    view("DRT_data", "plot_simple_drt_gauss")
    window.export_fig()
    pump()

    # Envelope suggestion dialog
    window.envelope_suggest_callback()
    wait("envelope")
    pump(10)
    if dialogs:
        d = dialogs[-1]
        show_box(d)
        pump()
        d.adjustSize()
        pump()
        grab(d, "dialog_envelope")
        d.hide()

    # Run details dialog
    dialogs.clear()
    window.show_details()
    if dialogs:
        d = dialogs[-1]
        show_box(d)
        pump()
        grab(d, "dialog_details")
        d.hide()

    # Simple, PWL
    ui.discre_choice.setCurrentIndex(ui.discre_choice.findData("PWL"))
    pump()
    grab(ui.rbf_box, "box_rbf_pwl")
    window.simple_run_callback()
    wait("simple PWL")
    view("DRT_data", "plot_simple_drt_pwl")
    ui.discre_choice.setCurrentIndex(ui.discre_choice.findData("Gaussian"))
    pump()

    # custom lambda, too small and too large
    ui.lambda_choice.setCurrentIndex(ui.lambda_choice.findData("custom"))
    pump()
    grab(ui.settings_box, "box_settings_custom")
    for lam, tag in (("1e-6", "small"), ("1e-1", "large")):
        ui.reg_param_entry.setText(lam)
        window.simple_run_callback()
        wait(f"custom {lam}")
        view("DRT_data", f"plot_custom_{tag}")
    ui.lambda_choice.setCurrentIndex(ui.lambda_choice.findData("mGCV"))
    pump()

    # Bayesian
    ui.sample_no_entry.setText("750")
    ui.burn_in_entry.setText("")  # the default: half of the samples
    ui.bayesian_chains_entry.setText("4")
    ui.bayesian_seed_entry.setText("12345")
    window.bayesian_run_callback()
    wait("bayesian")
    view("DRT_data", "plot_bayes_drt")
    grab(window, "gui_bayes")
    export("bayes")
    dialogs.clear()
    window.show_details()
    if dialogs:
        d = dialogs[-1]
        show_box(d)
        pump()
        grab(d, "dialog_bayes_details")
        d.hide()

    # BHT
    window.BHT_run_callback()
    wait("bht")
    for v, n in (
        ("EIS_data", "plot_bht_nyquist"),
        ("Re_data", "plot_bht_re"),
        ("Im_data", "plot_bht_im"),
        ("Re_residual", "plot_bht_re_res"),
        ("Im_residual", "plot_bht_im_res"),
        ("Score", "plot_bht_scores"),
    ):
        view(v, n)
    grab(window, "gui_bht")
    grab(ui.run_box, "box_run_bht")
    export("bht")

    # Peaks
    ui.peak_num_entry.setText("2")
    for m in ("separate", "combine"):
        ui.peak_method_choice.setCurrentIndex(ui.peak_method_choice.findData(m))
        window.peak_analysis_run_callback()
        wait(f"peak {m}")
        view("DRT_data", f"plot_peak_{m}")
        export(f"peak_{m}")
    grab(window, "gui_peak")

    window.close()
    pump()
    print("done")


if __name__ == "__main__":
    main()

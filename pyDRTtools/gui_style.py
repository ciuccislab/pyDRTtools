"""Qt stylesheet, palette and font setup of the pyDRTtools main window."""

import sys

from PyQt5 import QtGui, QtWidgets

UI_FONT_CANDIDATES = (
    "Inter",
    "Segoe UI",
    "SF Pro Text",
    ".AppleSystemUIFont",
    "Helvetica Neue",
    "Roboto",
    "Noto Sans",
    "Ubuntu",
    "Cantarell",
    "DejaVu Sans",
    "Arial",
)
# A point size is mapped through the screen DPI, so a fixed size grows with the
# display scale; the size inherited from the system would shrink as the scale rises.
# macOS reports 72 DPI at every scale and Windows and Linux 96 at 100 %: 12 points
# there are the 12 pixels that 9 points are elsewhere.
UI_FONT_POINT_SIZE = 12 if sys.platform == "darwin" else 9

GUI_STYLESHEET = """
QGroupBox {
    border: 1px solid #B9C0C8;
    border-radius: 6px;
    margin-top: 12px;
    background-color: #fafbfc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0px 4px;
    color: #2C3440;
}
QPushButton {
    background-color: #f2f4f7;
    border: 1px solid #b0b6bd;
    border-radius: 4px;
    padding: 4px 12px;
    min-height: 20px;
    color: #2C3440;
}
QPushButton:hover { background-color: #e6eaf0; }
QPushButton:pressed { background-color: #d9dee6; }
QPushButton:disabled { color: #9aa1a9; background-color: #f5f6f8; border-color: #d5d9de; }
QPushButton[accent="true"] { background-color: #2F6FED; border: 1px solid #2F6FED; color: #ffffff; }
QPushButton[accent="true"]:hover { background-color: #245EDB; }
QPushButton[accent="true"]:pressed { background-color: #1D4FBE; }
QPushButton[accent="true"]:disabled { background-color: #b9cbf2; border-color: #b9cbf2; color: #f2f5fd; }
QPushButton[viewTab="true"] {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 6px 10px;
    color: #4A5260;
}
QPushButton[viewTab="true"]:hover { background-color: #eef2fb; }
QPushButton[viewTab="true"]:checked { color: #2F6FED; border-bottom: 2px solid #2F6FED; }
QPushButton[viewTab="true"]:disabled { color: #b3b9c2; }
QLineEdit, QComboBox, QAbstractSpinBox {
    background-color: #ffffff;
    border: 1px solid #B9C0C8;
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #2F6FED;
}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus { border-color: #2F6FED; }
QLineEdit:read-only { background-color: #f2f3f5; color: #4A5260; }
QLineEdit:disabled, QComboBox:disabled { background-color: #f5f6f8; color: #9aa1a9; }
QComboBox::drop-down { border: none; width: 18px; }
QGraphicsView#plot_panel { background-color: #ffffff; border: 1px solid #d0d4da; border-radius: 6px; }
QScrollArea { border: none; }
QFrame#show_layout { background: transparent; }
QStatusBar { color: #4A5260; background-color: #efefef; }
"""


def apply_light_palette(root, keep):
    """Give ``root`` and the widgets below it, except ``keep`` and its children, Qt's standard light palette.

    The stylesheet sets light backgrounds and leaves the text colours to the palette: with the palette of a
    desktop in dark mode, labels, entries and combo boxes would be white on white. The palette is set on every
    widget, since a stylesheet stops its inheritance and macOS has palettes of its own for some widget classes.
    """
    palette = QtWidgets.QStyleFactory.create("Fusion").standardPalette()
    for widget in [root, *root.findChildren(QtWidgets.QWidget)]:
        if not keep.isAncestorOf(widget):  # true for keep itself
            widget.setPalette(palette)


def ui_font_family():
    """First installed family of :data:`UI_FONT_CANDIDATES`, else the application font."""
    available = {family.casefold(): family for family in QtGui.QFontDatabase().families()}
    for candidate in UI_FONT_CANDIDATES:
        if candidate.casefold() in available:
            return available[candidate.casefold()]
    return QtWidgets.QApplication.font().family()


def ui_font(base):
    """``base`` in the preferred UI family at :data:`UI_FONT_POINT_SIZE` points."""
    font = QtGui.QFont(base)
    font.setFamily(ui_font_family())
    font.setPointSize(UI_FONT_POINT_SIZE)
    return font


def configure_gui_typography(target):
    """Give ``target`` the preferred UI font (:func:`ui_font`).

    ``target`` is the main window, or the QApplication when pyDRTtools created it: an application font also
    reaches the dialogs and menus, and a window embedded in another program must leave that program's font alone.
    """
    target.setFont(ui_font(target.font()))


def polish_widget_typography(root):
    """Normalize the fonts of the generated widgets below ``root``: demibold group titles and buttons, bold labels kept."""
    family = ui_font_family()
    for widget in [root, *root.findChildren(QtWidgets.QWidget)]:
        font = widget.font()
        font.setFamily(family)
        if isinstance(widget, QtWidgets.QGroupBox):
            font.setPointSize(UI_FONT_POINT_SIZE + 1)
            font.setWeight(QtGui.QFont.DemiBold)
        elif isinstance(widget, QtWidgets.QPushButton):
            font.setPointSize(UI_FONT_POINT_SIZE)
            font.setWeight(QtGui.QFont.DemiBold)
        elif isinstance(widget, QtWidgets.QLabel):
            bold = font.weight() > QtGui.QFont.Normal
            font.setPointSize(UI_FONT_POINT_SIZE)
            font.setWeight(max(font.weight(), QtGui.QFont.DemiBold) if bold else QtGui.QFont.Normal)
        elif isinstance(widget, (QtWidgets.QComboBox, QtWidgets.QLineEdit)):
            font.setPointSize(UI_FONT_POINT_SIZE)
            font.setWeight(QtGui.QFont.Normal)
        widget.setFont(font)

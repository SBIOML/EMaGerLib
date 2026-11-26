"""
QApplication for the PyQt5 live viewers, with per-monitor high-DPI scaling.

Without it (Qt 5 default), on a screen whose scale differs from the main one (e.g. laptop at 150%, external
monitor at 100%), pyqtgraph draws the curves / points / heatmaps at a different scale than their axes.
These are the settings of pyqtgraph's own pg.mkQApp(). PyQt6 does this by default and needs nothing.
"""
import os

from PyQt5 import QtCore, QtWidgets


def make_qt_app(argv=None) -> QtWidgets.QApplication:
    """The QApplication (created once), with high-DPI scaling and exact scale factors (e.g. 1.5).
    Call it instead of QtWidgets.QApplication([]), before creating any window."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps)
        app = QtWidgets.QApplication(argv if argv is not None else [])
    return app

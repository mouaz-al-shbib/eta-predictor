import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QWidget

from eta_predictor import gui


class FakeMap(QWidget):
    """Replaces the browser widget, which needs a graphical system."""

    chart = None

    def show_map(self, chart):
        self.chart = chart


@pytest.fixture
def window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "MapView", FakeMap)
    window = gui.MainWindow()
    window.errors = []
    monkeypatch.setattr(window, "_show_error", window.errors.append)
    yield window
    window.close()
    app.processEvents()


def wait(window):
    loop = QEventLoop()
    window._task.finished.connect(loop.quit)
    QTimer.singleShot(60_000, loop.quit)
    loop.exec()
    QApplication.processEvents()
    assert window._task is None


def test_load_train_predict(window, raw, tmp_path):
    path = tmp_path / "raw.csv"
    raw.to_csv(path, index=False)
    assert not window.train_button.isEnabled()

    window.load_data(str(path))
    wait(window)
    assert "12 trips" in window.data_label.text()
    assert window.trip_view.chart is not None

    for name, check in window.model_checks.items():
        check.setChecked(name == "LinearRegression")
    window._train()
    wait(window)
    assert "minutes on average" in window.metrics_label.text()
    window._predict()
    assert "remaining" in window.result_label.text()
    assert window.errors == []

    window.route_box.setCurrentIndex(1)
    assert window.data is None
    assert not window.predict_button.isEnabled()


def test_missing_file_is_reported(window, tmp_path):
    window.load_data(str(tmp_path / "missing.csv"))
    wait(window)
    assert len(window.errors) == 1

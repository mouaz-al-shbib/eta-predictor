import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QTimer, Signal
from PySide6.QtWidgets import QApplication, QWidget

from eta_predictor import gui
from eta_predictor.synthetic import example_positions


class FakeMap(QWidget):
    """Replaces the browser widget, which needs a graphical system."""

    position_clicked = Signal(float, float)
    chart = None
    moved_to = None

    def show_map(self, chart):
        self.chart = chart

    def move_position(self, *position):
        self.moved_to = position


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
    assert "(about: " in window.result_label.text()
    assert window.errors == []

    window.route_box.setCurrentIndex(1)
    assert window.data is None
    assert not window.predict_button.isEnabled()


def test_demo_data_model_choice_extras_and_file(window, monkeypatch, route, tmp_path):
    demo = gui.generate_trips
    monkeypatch.setattr(gui, "generate_trips", lambda route: demo(route, 12, interval_minutes=10))
    window._load_demo()
    wait(window)
    assert "12" in window.extra_hint.text()

    for name, check in window.model_checks.items():
        check.setChecked(name in ("LinearRegression", "ExtraTrees"))
    window.extra_checks["ship size"].setChecked(True)
    window._train()
    wait(window)
    assert window.model_box.count() == 3
    assert window.model_box.currentData() == window.model.best
    assert not window.extra_inputs["Length"].isHidden()
    assert window.extra_inputs["WindSpeed"].isHidden()

    texts = set()
    for index in range(3):
        window.model_box.setCurrentIndex(index)
        window._predict()
        texts.add(window.result_label.text())
    assert len(texts) > 1

    source, target = tmp_path / "ships.csv", tmp_path / "result.csv"
    example_positions(route).to_csv(source, index=False)
    window.predict_file(str(source), str(target))
    wait(window)
    assert "3 predictions" in window.result_label.text()
    assert target.exists()
    assert window.errors == []


def test_position_can_be_clicked_and_typed(window):
    window.position_view.position_clicked.emit(54.1234, 8.5678)
    assert (window.latitude.value(), window.longitude.value()) == (54.1234, 8.5678)
    assert window.position_view.moved_to is None
    window.latitude.setValue(54.5)
    assert window.position_view.moved_to == (54.5, 8.5678)


def test_missing_file_is_reported(window, tmp_path):
    window.load_data(str(tmp_path / "missing.csv"))
    wait(window)
    assert len(window.errors) == 1

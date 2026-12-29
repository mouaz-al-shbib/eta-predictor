"""Desktop application: prepare data, train a model, predict and view trips."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import folium
import pandas as pd
from PySide6.QtCore import QDateTime, QThread, QUrl, Signal
from PySide6.QtQuickWidgets import QQuickWidget
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from eta_predictor.cleaning import clean_trips, load_ais_csv
from eta_predictor.config import ROUTES, Route
from eta_predictor.features import build_features
from eta_predictor.maps import position_map, trip_map
from eta_predictor.modeling import (
    DEFAULT_MODELS,
    MODEL_NAMES,
    TrainedModel,
    predict_remaining,
    train,
)


class Task(QThread):
    """Run one function outside the GUI thread."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self._function = function

    def run(self) -> None:
        try:
            result = self._function()
        except Exception as error:  # shown to the user by the main window
            self.failed.emit(str(error))
        else:
            self.succeeded.emit(result)


class MapView(QWebEngineView):
    """Show a folium map."""

    def __init__(self):
        super().__init__()
        # Folium pages are local files that load map tiles from the internet.
        self.settings().setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True
        )
        self._folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def show_map(self, chart: folium.Map) -> None:
        path = Path(self._folder.name) / "map.html"
        chart.save(str(path))
        self.load(QUrl.fromLocalFile(str(path)))


def _number(minimum: float, maximum: float, value: float, decimals: int = 1) -> QDoubleSpinBox:
    box = QDoubleSpinBox(minimum=minimum, maximum=maximum, decimals=decimals)
    box.setValue(value)
    return box


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ETA Predictor")
        self.resize(900, 700)
        self.data: pd.DataFrame | None = None
        self.model: TrainedModel | None = None
        self._task: Task | None = None

        self.route_box = QComboBox()
        for route in ROUTES.values():
            self.route_box.addItem(route.label, route.key)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_prepare_tab(), "Data and training")
        self.tabs.addTab(self._build_predict_tab(), "Prediction")
        self.tabs.addTab(self._build_trips_tab(), "Trips")

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(QLabel("Route"))
        layout.addWidget(self.route_box)
        layout.addWidget(self.tabs)
        self.setCentralWidget(content)
        # Without this, Qt replaces the whole window when the first map appears, which looks
        # like a restart. A hidden Quick widget prepares the window for maps from the start.
        QQuickWidget(self).hide()
        self.route_box.currentIndexChanged.connect(self._reset)
        self._refresh()

    @property
    def route(self) -> Route:
        return ROUTES[self.route_box.currentData()]

    # Layout

    def _build_prepare_tab(self) -> QWidget:
        self.radius = _number(1, 500, 20)
        self.load_button = QPushButton("Open and clean AIS file…")
        self.load_button.clicked.connect(self._choose_data)
        self.data_label = QLabel("No data loaded")
        cleaning = QGroupBox("1. Data")
        form = QFormLayout(cleaning)
        form.addRow("Radius around ports (km)", self.radius)
        form.addRow(self.load_button)
        form.addRow(self.data_label)

        self.model_checks = {name: QCheckBox(name) for name in MODEL_NAMES}
        self.train_button = QPushButton("Train")
        self.train_button.clicked.connect(self._train)
        self.save_button = QPushButton("Save model…")
        self.save_button.clicked.connect(self._save_model)
        self.metrics_label = QLabel(wordWrap=True)
        training = QGroupBox("2. Training (two or more models are combined)")
        box = QVBoxLayout(training)
        for name, check in self.model_checks.items():
            check.setChecked(name in DEFAULT_MODELS)
            box.addWidget(check)
        for widget in (self.train_button, self.metrics_label, self.save_button):
            box.addWidget(widget)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(cleaning)
        layout.addWidget(training)
        layout.addStretch()
        return tab

    def _build_predict_tab(self) -> QWidget:
        self.latitude = _number(-90, 90, 53.98, 4)
        self.longitude = _number(-180, 180, 8.25, 4)
        self.speed = _number(0, 60, 12)
        now = QDateTime.currentDateTime()
        self.departure = QDateTimeEdit(now.addSecs(-3 * 3600), calendarPopup=True)
        self.now = QDateTimeEdit(now, calendarPopup=True)
        self.model_button = QPushButton("Open saved model…")
        self.model_button.clicked.connect(self._choose_model)
        self.model_label = QLabel()
        self.predict_button = QPushButton("Predict arrival")
        self.predict_button.clicked.connect(self._predict)
        self.result_label = QLabel()
        self.position_view = MapView()

        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()
        form.addRow(self.model_button, self.model_label)
        form.addRow("Latitude", self.latitude)
        form.addRow("Longitude", self.longitude)
        form.addRow("Speed (knots)", self.speed)
        form.addRow("Departure", self.departure)
        form.addRow("Time of position", self.now)
        form.addRow(self.predict_button, self.result_label)
        layout.addLayout(form)
        layout.addWidget(self.position_view, stretch=1)
        return tab

    def _build_trips_tab(self) -> QWidget:
        self.trip_box = QComboBox()
        self.trip_box.currentIndexChanged.connect(self._show_trip)
        self.trip_view = MapView()
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(self.trip_box)
        layout.addWidget(self.trip_view, stretch=1)
        return tab

    # State

    def _refresh(self) -> None:
        idle = self._task is None
        for widget in (self.route_box, self.load_button, self.model_button):
            widget.setEnabled(idle)
        self.train_button.setEnabled(idle and self.data is not None)
        self.save_button.setEnabled(idle and self.model is not None)
        self.predict_button.setEnabled(idle and self.model is not None)
        self.model_label.setText(self.model.name if self.model else "Train or open a model")

    def _reset(self) -> None:
        """Forget data and model: both belong to one route."""
        self.data = self.model = None
        self.data_label.setText("No data loaded")
        self.metrics_label.clear()
        self.result_label.clear()
        self.trip_box.clear()
        self._refresh()

    def _start(self, message: str, function, on_success) -> None:
        self._task = Task(function, self)
        self._task.succeeded.connect(on_success)
        self._task.failed.connect(self._show_error)
        self._task.finished.connect(self._task_done)
        self.statusBar().showMessage(message)
        self._refresh()
        self._task.start()

    def _task_done(self) -> None:
        self._task = None
        self.statusBar().clearMessage()
        self._refresh()

    def _show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)

    def closeEvent(self, event) -> None:
        if self._task is not None:
            self._task.wait()
        super().closeEvent(event)

    # Actions

    def _choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open AIS file", "", "CSV files (*.csv)")
        if path:
            self.load_data(path)

    def load_data(self, path: str) -> None:
        route, radius = self.route, self.radius.value()
        self._start(
            "Cleaning data…",
            lambda: build_features(clean_trips(load_ais_csv(path), route, radius)),
            self._data_ready,
        )

    def _data_ready(self, data: pd.DataFrame) -> None:
        self.data = data
        trips = data["TripID"].unique()
        self.data_label.setText(f"{len(data):,} reports from {len(trips)} trips")
        self.trip_box.clear()
        for trip in trips:
            self.trip_box.addItem(f"Trip {trip}", trip)

    def _train(self) -> None:
        names = [name for name, check in self.model_checks.items() if check.isChecked()]
        data = self.data
        self._start("Training…", lambda: train(data, names), self._model_ready)

    def _model_ready(self, model: TrainedModel) -> None:
        self.model = model
        table = model.results_table().to_html(index=False, border=0, float_format="%.0f")
        table = table.replace("<th>", '<th align="left" style="padding-right: 24px">')
        self.metrics_label.setText(
            f"<b>Predictions are off by about {model.average_error:.0f} minutes on average.</b>"
            f"<br>Tested on trips the model has never seen. Used for predictions: {model.name}."
            f"<br>{table}Lower is better. The second column gives large mistakes more weight."
        )

    def _save_model(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save model", "", "Model (*.joblib)")
        if path:
            try:
                self.model.save(path)
            except OSError as error:
                self._show_error(str(error))

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open model (only open files you trust)", "", "Model (*.joblib)"
        )
        if path:
            self._start("Loading model…", lambda: TrainedModel.load(path), self._model_ready)

    def _predict(self) -> None:
        latitude, longitude = self.latitude.value(), self.longitude.value()
        now = pd.Timestamp(self.now.dateTime().toPython())
        try:
            remaining = predict_remaining(
                self.model,
                self.route,
                latitude,
                longitude,
                departure=pd.Timestamp(self.departure.dateTime().toPython()),
                now=now,
                speed=self.speed.value(),
            )
        except ValueError as error:
            self._show_error(str(error))
            return
        hours, minutes = divmod(round(remaining.total_seconds() / 60), 60)
        self.result_label.setText(
            f"{now + remaining:%Y-%m-%d %H:%M} ({hours} h {minutes} min remaining)"
        )
        self.position_view.show_map(position_map(latitude, longitude, self.route))

    def _show_trip(self) -> None:
        if self.data is not None and self.trip_box.currentIndex() >= 0:
            trip = self.data[self.data["TripID"] == self.trip_box.currentData()]
            self.trip_view.show_map(trip_map(trip, self.route))


def run() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    app.exec()

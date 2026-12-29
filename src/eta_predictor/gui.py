"""Desktop application: prepare data, train a model, predict and view trips."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import folium
import pandas as pd
from PySide6.QtCore import QDateTime, QThread, QTimer, QUrl, Signal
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
    QHBoxLayout,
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
from eta_predictor.features import EXTRAS, available_extras, build_features
from eta_predictor.maps import position_map, trip_map
from eta_predictor.modeling import (
    DEFAULT_MODELS,
    MODEL_NAMES,
    TrainedModel,
    train,
)
from eta_predictor.prediction import load_positions, predict_arrival, predict_file
from eta_predictor.synthetic import WAYPOINTS, example_positions, generate_trips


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
    """Show a folium map and report clicks on it."""

    position_clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        # Folium pages are local files that load map tiles from the internet.
        self.settings().setAttribute(
            QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True
        )
        self._folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._pending: folium.Map | None = None
        self._position: tuple[float, float] | None = None
        self.titleChanged.connect(self._read_title)
        self.loadFinished.connect(self._update_marker)

    def show_map(self, chart: folium.Map) -> None:
        self._pending = chart
        self._position = None
        if self.isVisible():
            self._load_pending()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # A map loaded in a hidden tab has no size yet and would get the wrong zoom.
        QTimer.singleShot(0, self._load_pending)

    def _load_pending(self) -> None:
        if self._pending is not None:
            path = Path(self._folder.name) / "map.html"
            self._pending.save(str(path))
            self._pending = None
            self.load(QUrl.fromLocalFile(str(path)))

    def move_position(self, latitude: float, longitude: float) -> None:
        self._position = latitude, longitude
        self._update_marker()

    def _update_marker(self) -> None:
        if self._position is not None:
            latitude, longitude = self._position
            self.page().runJavaScript(
                f"if (window.setPosition) setPosition({latitude}, {longitude});"
            )

    def _read_title(self, title: str) -> None:
        kind, _, values = title.partition(":")
        if kind == "position":
            latitude, longitude = map(float, values.split(","))
            self._position = latitude, longitude
            self.position_clicked.emit(latitude, longitude)


AIS_HELP = """
<h3>AIS file for training</h3>
<p>A CSV file with one row per position report and many trips on the chosen route.</p>
<table cellpadding="4">
<tr><td><b>TripID, ID</b></td><td>number of the trip and of the report</td></tr>
<tr><td><b>StartTime, EndTime, time</b></td>
    <td>departure, arrival and report time, e.g. 2024-01-31 08:05</td></tr>
<tr><td><b>StartLatitude, StartLongitude,<br>EndLatitude, EndLongitude</b></td>
    <td>position of both ports, e.g. 53.55</td></tr>
<tr><td><b>Latitude, Longitude</b></td><td>position of the ship</td></tr>
<tr><td><b>SOG, COG, TH</b></td><td>speed in knots, course and heading in degrees</td></tr>
<tr><td>Length, Breadth, Draught</td><td>optional: ship size in metres</td></tr>
<tr><td>WindSpeed, WaveHeight</td><td>optional: weather in knots and metres</td></tr>
</table>
<p>Not sure? Save the example file, open it and copy its layout.</p>
"""
POSITIONS_HELP = """
<h3>File with several ships</h3>
<p>A CSV file with one row per ship. The result is a copy of your file with the earliest,
expected and latest arrival added.</p>
<table cellpadding="4">
<tr><td><b>Latitude, Longitude</b></td><td>current position, e.g. 53.98</td></tr>
<tr><td><b>SOG</b></td><td>current speed in knots</td></tr>
<tr><td><b>StartTime, time</b></td>
    <td>departure and time of the position, e.g. 2024-01-31 08:05</td></tr>
<tr><td>COG</td><td>optional: course in degrees</td></tr>
<tr><td>Length, Breadth, Draught,<br>WindSpeed, WaveHeight</td>
    <td>optional: used if the model was trained with them</td></tr>
</table>
<p>Other columns, such as a ship name, are kept.</p>
"""
EXTRA_LABELS = {
    "Length": "Ship length (m)",
    "Breadth": "Ship breadth (m)",
    "Draught": "Draught (m)",
    "WindSpeed": "Wind speed (knots)",
    "WaveHeight": "Wave height (m)",
}
SIZE_NEEDS_TRIPS = 100  # with fewer trips, ship size tends to make predictions worse


def _number(minimum: float, maximum: float, value: float, decimals: int = 1) -> QDoubleSpinBox:
    box = QDoubleSpinBox(minimum=minimum, maximum=maximum, decimals=decimals)
    box.setValue(value)
    return box


def _hint(text: str) -> QLabel:
    label = QLabel(f"<i>{text}</i>", wordWrap=True)
    label.setEnabled(False)  # shown in the muted colour of the current theme
    return label


def _row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ETA Predictor")
        self.resize(1000, 720)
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
        self._reset()

    @property
    def route(self) -> Route:
        return ROUTES[self.route_box.currentData()]

    # Layout

    def _button(self, text: str, action) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(lambda: action())
        return button

    def _build_prepare_tab(self) -> QWidget:
        self.radius = _number(1, 500, 20)
        self.load_button = self._button("Open AIS file…", self._choose_data)
        self.demo_button = self._button("Load demo data", self._load_demo)
        help_button = self._button("What must the file look like?", self._show_ais_help)
        self.data_label = QLabel()
        cleaning = QGroupBox("1. Data")
        form = QFormLayout(cleaning)
        form.addRow("Radius around ports (km)", self.radius)
        form.addRow(_row(self.load_button, self.demo_button, help_button))
        form.addRow(_hint("New here? Load the demo data: artificial ships, ready to train."))
        form.addRow(self.data_label)

        self.model_checks = {name: QCheckBox(name) for name in MODEL_NAMES}
        for name, check in self.model_checks.items():
            check.setChecked(name in DEFAULT_MODELS)
        self.extra_checks = {name: QCheckBox(f"Use {name}") for name in EXTRAS}
        self.extra_hint = _hint("")
        self.train_button = self._button("Train", self._train)
        self.open_model_button = self._button("Open saved model…", self._choose_model)
        self.save_button = self._button("Save model…", self._save_model)
        self.metrics_label = QLabel(wordWrap=True)
        training = QGroupBox("2. Training")
        box = QVBoxLayout(training)
        box.addLayout(_row(*self.model_checks.values()))
        box.addWidget(
            _hint(
                "Two or more models are also combined (stacking). "
                "The best one is selected automatically."
            )
        )
        box.addLayout(_row(*self.extra_checks.values()))
        box.addWidget(self.extra_hint)
        box.addLayout(_row(self.train_button, self.open_model_button, self.save_button))
        box.addWidget(self.metrics_label)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(cleaning)
        layout.addWidget(training)
        layout.addStretch()
        return tab

    def _build_predict_tab(self) -> QWidget:
        self.model_box = QComboBox()
        self.latitude = _number(-90, 90, 0, 4)
        self.longitude = _number(-180, 180, 0, 4)
        self.speed = _number(0, 60, 12)
        now = QDateTime.currentDateTime()
        self.departure = QDateTimeEdit(now.addSecs(-3 * 3600), calendarPopup=True)
        self.now = QDateTimeEdit(now, calendarPopup=True)
        self.extra_inputs = {column: _number(0, 500, 0) for column in EXTRA_LABELS}
        self.predict_button = self._button("Predict arrival", self._predict)
        self.result_label = QLabel(wordWrap=True)
        self.file_button = self._button("Predict several ships from a file…", self._choose_file)
        file_help = self._button("What must the file look like?", self._show_positions_help)

        self.form = QFormLayout()
        self.form.addRow("Model", self.model_box)
        self.form.addRow(_hint("The best model is preselected. You can switch to another one."))
        self.form.addRow("Latitude", self.latitude)
        self.form.addRow("Longitude", self.longitude)
        self.form.addRow(_hint("Type the position or click on the map."))
        self.form.addRow("Speed (knots)", self.speed)
        self.form.addRow("Departure", self.departure)
        self.form.addRow("Time of position", self.now)
        for column, label in EXTRA_LABELS.items():
            self.form.addRow(label, self.extra_inputs[column])
        self.form.addRow(self.predict_button)
        self.form.addRow(self.result_label)

        self.position_view = MapView()
        self.position_view.position_clicked.connect(self._position_clicked)
        for box in (self.latitude, self.longitude):
            box.valueChanged.connect(self._position_typed)

        inputs = QWidget()
        inputs.setFixedWidth(360)
        left = QVBoxLayout(inputs)
        left.setContentsMargins(0, 0, 0, 0)
        left.addLayout(self.form)
        left.addStretch()
        left.addWidget(self.file_button)
        left.addWidget(file_help)
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.addWidget(inputs)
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
        for widget in (
            self.route_box,
            self.load_button,
            self.demo_button,
            self.open_model_button,
        ):
            widget.setEnabled(idle)
        self.train_button.setEnabled(idle and self.data is not None)
        for widget in (self.save_button, self.predict_button, self.file_button, self.model_box):
            widget.setEnabled(idle and self.model is not None)

    def _reset(self) -> None:
        """Forget data and model, because both belong to one route."""
        self.data = None
        self.data_label.setText("No data loaded")
        self.trip_box.clear()
        self._show_extras([])
        self._show_model(None)
        latitude, longitude = WAYPOINTS.get(self.route.key, [self.route.start])[0]
        self._set_position(latitude, longitude)
        self.position_view.show_map(position_map(latitude, longitude, self.route))
        self._refresh()

    def _show_extras(self, available: list[str]) -> None:
        trips = 0 if self.data is None else self.data["TripID"].nunique()
        for name, check in self.extra_checks.items():
            check.setEnabled(name in available)
            check.setChecked(False)
        if self.data is None:
            text = "Optional inputs become available if your file contains them."
        elif not available:
            text = "This file contains no ship size or weather."
        elif trips < SIZE_NEEDS_TRIPS:
            text = (
                f"More inputs need more trips. You have {trips}; from about "
                f"{SIZE_NEEDS_TRIPS} they can help. Train with and without them and compare."
            )
        else:
            text = "You have enough trips to try these. Train with and without them and compare."
        self.extra_hint.setText(f"<i>{text}</i>")

    def _show_model(self, model: TrainedModel | None) -> None:
        self.model = model
        self.model_box.clear()
        self.result_label.setText("" if model else "First train or open a model on the first tab.")
        self.metrics_label.clear()
        for column, box in self.extra_inputs.items():
            used = model is not None and column in model.features
            self.form.setRowVisible(box, used)
            if used:
                box.setValue(model.defaults[column])
        if model is None:
            return

        for name in sorted(model.estimators, key=model.average_error):
            best = ", best" if name == model.best else ""
            self.model_box.addItem(f"{name} (± {model.average_error(name):.0f} min{best})", name)
        table = model.results_table().to_html(index=False, border=0, float_format="%.0f")
        table = table.replace("<th>", '<th align="left" style="padding-right: 24px">')
        error = model.average_error(model.best)
        self.metrics_label.setText(
            f"<b>Best model: {model.best}, off by about {error:.0f} minutes on average.</b>"
            f"<br>Tested on trips the model has never seen. You can switch models on the "
            f"Prediction tab.<br>{table}Lower is better. The second column gives large "
            f"mistakes more weight."
        )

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

    # Data

    def _choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open AIS file", "", "CSV files (*.csv)")
        if path:
            self.load_data(path)

    def load_data(self, path: str) -> None:
        self._clean(lambda: load_ais_csv(path))

    def _load_demo(self) -> None:
        route = self.route
        self._clean(lambda: generate_trips(route))

    def _clean(self, load) -> None:
        route, radius = self.route, self.radius.value()
        self._start(
            "Cleaning data…",
            lambda: build_features(clean_trips(load(), route, radius)),
            self._data_ready,
        )

    def _data_ready(self, data: pd.DataFrame) -> None:
        self.data = data
        trips = data["TripID"].unique()
        self.data_label.setText(f"Ready: {len(data):,} reports from {len(trips)} trips")
        self._show_extras(available_extras(data))
        self.trip_box.clear()
        for trip in trips:
            self.trip_box.addItem(f"Trip {trip}", trip)

    def _show_help(self, text: str, file_name: str, example) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("File format")
        dialog.setText(text)
        save = dialog.addButton("Save example file…", QMessageBox.ButtonRole.ActionRole)
        dialog.addButton(QMessageBox.StandardButton.Close)
        dialog.exec()
        if dialog.clickedButton() is save:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save example file", file_name, "CSV files (*.csv)"
            )
            if path:
                self._write_csv(example(), path)

    def _write_csv(self, df: pd.DataFrame, path: str) -> None:
        try:
            df.to_csv(path, index=False)
        except OSError as error:
            self._show_error(str(error))
        else:
            self.statusBar().showMessage(f"Saved {path}", 10_000)

    def _show_ais_help(self) -> None:
        self._show_help(AIS_HELP, "ais-example.csv", lambda: generate_trips(self.route))

    def _show_positions_help(self) -> None:
        self._show_help(POSITIONS_HELP, "ships-example.csv", lambda: example_positions(self.route))

    # Model

    def _train(self) -> None:
        names = [name for name, check in self.model_checks.items() if check.isChecked()]
        extras = [name for name, check in self.extra_checks.items() if check.isChecked()]
        data, route = self.data, self.route
        self._start("Training…", lambda: train(data, names, extras, route), self._show_model)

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
            self._start("Loading model…", lambda: TrainedModel.load(path), self._show_model)

    # Prediction

    def _set_position(self, latitude: float, longitude: float) -> None:
        for box, value in ((self.latitude, latitude), (self.longitude, longitude)):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def _position_clicked(self, latitude: float, longitude: float) -> None:
        self._set_position(latitude, longitude)

    def _position_typed(self) -> None:
        self.position_view.move_position(self.latitude.value(), self.longitude.value())

    def _predict(self) -> None:
        try:
            arrival = predict_arrival(
                self.model,
                self.route,
                self.latitude.value(),
                self.longitude.value(),
                departure=pd.Timestamp(self.departure.dateTime().toPython()),
                now=pd.Timestamp(self.now.dateTime().toPython()),
                speed=self.speed.value(),
                extras={
                    column: box.value()
                    for column, box in self.extra_inputs.items()
                    if column in self.model.features
                },
                name=self.model_box.currentData(),
            )
        except ValueError as error:
            self._show_error(str(error))
            return
        self.result_label.setText(
            f"<b>Arrival: {arrival}</b><br><i>About 3 of 4 ships should arrive in this range.</i>"
        )

    def _choose_file(self) -> None:
        source, _ = QFileDialog.getOpenFileName(self, "Open ship positions", "", "CSV (*.csv)")
        if not source:
            return
        target, _ = QFileDialog.getSaveFileName(
            self, "Save predictions", "predictions.csv", "CSV (*.csv)"
        )
        if target:
            self.predict_file(source, target)

    def predict_file(self, source: str, target: str) -> None:
        model, route, name = self.model, self.route, self.model_box.currentData()

        def work():
            result = predict_file(model, route, load_positions(source), name)
            result.to_csv(target, index=False)
            return len(result)

        self._start(
            "Predicting…",
            work,
            lambda count: self.result_label.setText(f"Saved {count} predictions to {target}"),
        )

    # Trips

    def _show_trip(self) -> None:
        if self.data is not None and self.trip_box.currentIndex() >= 0:
            trip = self.data[self.data["TripID"] == self.trip_box.currentData()]
            self.trip_view.show_map(trip_map(trip, self.route))


def run() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    app.exec()

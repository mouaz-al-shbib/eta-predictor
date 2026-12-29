"""Interactive maps of trips and predictions."""

from __future__ import annotations

import folium
import pandas as pd
from branca.element import MacroElement, Template

from eta_predictor.config import Route


def _route_map(route: Route, points: list) -> folium.Map:
    """Create a map with both ports, zoomed to show them and all ``points``."""
    chart = folium.Map()
    for point, colour, label in (
        (route.start, "green", route.origin),
        (route.end, "red", route.destination),
    ):
        folium.CircleMarker(point, radius=7, color=colour, fill=True, tooltip=label).add_to(chart)
    latitudes, longitudes = zip(route.start, route.end, *points, strict=True)
    chart.fit_bounds(
        [(min(latitudes), min(longitudes)), (max(latitudes), max(longitudes))], padding=(20, 20)
    )
    return chart


def trip_map(trip: pd.DataFrame, route: Route, max_points: int = 300) -> folium.Map:
    """Draw one cleaned trip with a tooltip for a sample of its reports."""
    if trip.empty:
        raise ValueError("The trip has no reports")
    track = trip[["Latitude", "Longitude"]].to_numpy().tolist()
    chart = _route_map(route, track)
    folium.PolyLine(track).add_to(chart)
    for report in trip.iloc[:: max(1, len(trip) // max_points)].itertuples():
        folium.CircleMarker(
            (report.Latitude, report.Longitude),
            radius=2,
            tooltip=f"{report.time}<br>{report.SOG:.1f} kn, {report.COG:.0f}°",
        ).add_to(chart)
    return chart


class _MovableMarker(MacroElement):
    """A marker that follows clicks and can be moved from Python.

    The page title carries the clicked position to the application.
    """

    _template = Template("""
        {% macro script(this, kwargs) %}
        var position = L.marker([{{ this.latitude }}, {{ this.longitude }}])
            .bindTooltip("Current position").addTo({{ this._parent.get_name() }});
        window.setPosition = function (lat, lon) { position.setLatLng([lat, lon]); };
        {{ this._parent.get_name() }}.on("click", function (event) {
            var point = event.latlng.wrap();
            position.setLatLng(point);
            document.title = "position:" + point.lat.toFixed(4) + "," + point.lng.toFixed(4);
        });
        {% endmacro %}
    """)

    def __init__(self, latitude: float, longitude: float):
        super().__init__()
        self.latitude = float(latitude)
        self.longitude = float(longitude)


def position_map(latitude: float, longitude: float, route: Route) -> folium.Map:
    """Draw the current position; clicking the map moves it."""
    chart = _route_map(route, [(latitude, longitude)])
    _MovableMarker(latitude, longitude).add_to(chart)
    return chart

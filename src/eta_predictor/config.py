"""Supported routes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    """A port-to-port connection; coordinates are (latitude, longitude)."""

    key: str
    origin: str
    destination: str
    start: tuple[float, float]
    end: tuple[float, float]

    @property
    def label(self) -> str:
        return f"{self.origin} – {self.destination}"


ROUTES = {
    route.key: route
    for route in (
        Route(
            "bremerhaven-hamburg",
            "Bremerhaven",
            "Hamburg",
            (53.549999, 8.583333),
            (53.507097, 9.967923),
        ),
        Route(
            "kiel-gdynia",
            "Kiel",
            "Gdynia",
            (54.3179, 10.1389),
            (54.533831, 18.570498),
        ),
    )
}

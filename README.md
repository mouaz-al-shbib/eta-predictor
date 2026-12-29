# ETA Predictor

Predicts when a vessel will arrive at its destination port, based on AIS position
reports. It cleans raw AIS data, trains and compares machine-learning models, and
offers a desktop application, a command line and a Python API.

Use it as a starting point for your own arrival-time project: it runs out of the box
with artificial data, and routes, features and models are easy to add.

![Prediction with a time range in the desktop application](docs/prediction.png)

## Quick start with Docker

Works the same on Windows, macOS and Linux.

```bash
docker compose up gui
```

Open <http://localhost:6080/vnc.html?autoconnect=1> to use the application in your
browser. Files in the `data` folder appear under `/data`.

Command line:

```bash
docker compose run --rm cli demo-data demo.csv
docker compose run --rm cli train demo.csv model.joblib
docker compose run --rm cli predict model.joblib --lat 53.98 --lon 8.25 --speed 12 --departure 2024-01-01T08:00 --time 2024-01-01T11:00
```

```text
Arrival: 2024-01-01, between 16:38 and 17:25 (about: 17:03)
```

To predict several ships at once:

```bash
docker compose run --rm cli example-positions ships.csv
docker compose run --rm cli predict-file model.joblib ships.csv result.csv
```

## Quick start with Python

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[gui]"

eta-predictor gui
```

In the application, click **Load demo data**, then **Train**, and open the **Prediction**
tab. Type a position or click on the map.

The commands shown for Docker work here too: replace `docker compose run --rm cli` with
`eta-predictor`. Leave out `[gui]` if you only need the command line.

## Examples

| File | Shows |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | Cleaning, training and predicting from Python |
| [`examples/custom_route.py`](examples/custom_route.py) | Adding your own route and drawing a map |

## Project structure

```text
eta-predictor/
├── .github/workflows/
│   ├── ci.yml               lint, tests on three systems, Docker build
│   └── release.yml          publishes images and package from a version tag
├── data/                    your own files, ignored by git
├── docker/
│   └── start-gui.sh         runs the desktop application in the browser
├── docs/                    images for this README
├── examples/
│   ├── quickstart.py        clean, train and predict
│   └── custom_route.py      add your own route
├── src/eta_predictor/
│   ├── config.py            routes and ports
│   ├── cleaning.py          load and clean AIS reports
│   ├── geo.py               distances and directions
│   ├── features.py          model inputs
│   ├── modeling.py          train, evaluate and save models
│   ├── prediction.py        arrival time and range for one or many ships
│   ├── synthetic.py         artificial AIS data
│   ├── maps.py              trip and position maps
│   ├── cli.py               command line
│   └── gui.py               desktop application
├── tests/                   automated tests
├── compose.yaml             Docker services
├── Dockerfile               command-line and desktop images
└── pyproject.toml           dependencies and tool settings
```

How the parts work together:

```mermaid
flowchart LR
    A[AIS file or demo data] --> B[cleaning.py]
    B --> C[features.py]
    C --> D[modeling.py]
    D --> E[prediction.py]
    E --> G[Arrival time and range]
    F[gui.py / cli.py] -.-> B
    F -.-> D
    F -.-> E
```

## How it works

1. **Clean** (`cleaning.py`): unify values that must be constant within a trip, drop
   duplicates and invalid times, repair impossible positions, and treat the AIS codes for
   "not available" (speed 102.3, course 360, heading 511) as missing. Courses are
   interpolated as angles, so 359° and 1° average to 0°.
2. **Build features** (`features.py`): position, speed, course, distance to both ports and
   time since departure, using only what is known at that moment.
3. **Train and evaluate** (`modeling.py`): Extra Trees, Random Forest, Gradient Boosting,
   AdaBoost and Linear Regression. Two or more models are also combined by stacking. The
   model with the lowest error is used, and you can switch to another one.
4. **Predict** (`prediction.py`): a time range and a best guess, for one ship or a file.

### Honest evaluation

Consecutive reports of one trip are almost identical. Splitting single reports at random
would put near copies of the training data into the test set and make errors look far too
small. Models are therefore tested on complete trips they have never seen, and compared
with a simple distance / speed estimate.

Average error of `train` on the default demo data, in minutes:

| Distance / speed | Extra Trees | Random Forest | Stacking |
|---|---|---|---|
| 56.7 | 12.7 | 13.1 | 13.4 |

These vessels are artificial and behave more regularly than real ones. Expect larger
errors on real data.

### Time range

The range comes from the errors on trips a model was not trained on. It aims to contain
80% of arrivals. In practice expect a little less, especially with few trips.

### Ship size and weather

Both are optional inputs: tick them in the application or add
`--extras "ship size" weather` to `train`. More inputs need more trips. With the 40 demo
trips they make predictions worse, so always compare the error with and without them.

## Using your own data

Provide a CSV file with one row per report and these columns:

| Columns | Meaning |
|---|---|
| `TripID`, `ID` | Trip and report identifiers |
| `StartTime`, `EndTime`, `time` | Departure, arrival and report time |
| `StartLatitude`, `StartLongitude`, `EndLatitude`, `EndLongitude` | Ports |
| `Latitude`, `Longitude` | Position in degrees |
| `SOG`, `COG`, `TH` | Speed (knots), course and heading (degrees) |
| `Length`, `Breadth`, `Draught` | Optional: ship size (metres) |
| `WindSpeed`, `WaveHeight` | Optional: weather (knots, metres) |

`eta-predictor demo-data example.csv` creates an example. For `predict-file`, only
`Latitude`, `Longitude`, `SOG`, `StartTime` and `time` are required.

Everything in `data/` is ignored by git, so your files stay on your computer.

## Limitations

- A model only knows the route it was trained on.
- Tides, traffic and waiting times are not considered. Weather must be in your data; it is
  not downloaded.
- Only open model files you trust. Loading a `.joblib` file can run code.
- Not intended for navigation.

## Development

```bash
pip install -e ".[dev,gui]"
pytest
ruff check .
```

GitHub Actions tests every change on Windows, macOS and Linux and builds the Docker
images. Pushing a version tag publishes the images and the Python package. See
[CONTRIBUTING.md](CONTRIBUTING.md) to take part.

## Author and license

Created by Mouaz Al Shbib. Started in 2024 and later reworked into an open-source package.

Released under the [MIT License](LICENSE).

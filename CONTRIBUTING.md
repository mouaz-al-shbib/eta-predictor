# Contributing

Bug reports, ideas and pull requests are welcome.

1. Fork the repository and create a branch.
2. Install the project: `pip install -e ".[dev,gui]"`
3. Make your change and add a test for it.
4. Run `pytest`, `ruff check .` and `ruff format .`
5. Open a pull request that explains what changed and why.

Good first contributions:

- a new route in `src/eta_predictor/config.py`, with waypoints in `synthetic.py`
- a new model in `make_model` in `src/eta_predictor/modeling.py`
- a new feature in `src/eta_predictor/features.py`, such as tides or the time of day

Never commit real AIS files unless their license allows it.

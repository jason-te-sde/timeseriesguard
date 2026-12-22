# TimeSeriesGuard

[![CI](https://github.com/jason-te-sde/timeseriesguard/actions/workflows/ci.yml/badge.svg)](https://github.com/jason-te-sde/timeseriesguard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

TimeSeriesGuard compares four anomaly detectors on the Server Machine Dataset (SMD) under an
evaluation protocol that random scores cannot beat, with leakage guards that the code enforces. A
FastAPI service scores one row at a time, and its score matches the batch evaluation's within a
relative 1e-6.

Most published SMD results use point adjust, which counts a whole anomaly segment as detected when
any one of its rows is flagged. Uniform random scores reach a point-adjust F1 of 0.767 to 0.776
averaged over SMD's 28 machines. The headline metric here is event-level AUC-PR: each anomaly
segment is one positive, and each hour of normal time is one negative, so it counts incidents caught
and quiet hours paged. Random scores reach 0.039 to 0.049 on it.

## Features

- Four detectors: a robust z-score and Isolation Forest over 63 named features, and 1D-CNN and LSTM
  autoencoders over the 38 standardized channels.
- Four evaluation protocols reported for every model: point-wise, point adjust, PA%K and
  event-level.
- Thresholds, hyper-parameters and the headline model chosen on injected anomalies, before any test
  label is read.
- Leakage guards in the classes that hold the data. Ten leaks are injected on purpose, and the
  tests assert which guard catches each one.
- Every number in the results block generated from `reports/` and checked against it in CI.
- Experiment tracking with MLflow and tuning with Optuna; the dataset is downloaded at a pinned
  commit and checked with SHA-256.

## Quick start

Python 3.11 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --all-extras                # runtime, the experiment extra (MLflow, Optuna) and dev tools
uv run tsguard data fetch           # SMD at a pinned commit, every file sha256-verified
make check                          # ruff, mypy, and the test suite with coverage
make leakage                        # the injected-defect suite
make smoke                          # the whole experiment on two machines, from a fresh MLflow store
make bundle                         # fit one model for machine-1-1 into artifacts/bundle/
docker compose up --build --wait    # serve it on 127.0.0.1:8000
curl -s http://127.0.0.1:8000/v1/model
```

`POST /v1/score` scores the last row of the history it is sent. The request format, the errors
and the latency budget are in [docs/operations.md](docs/operations.md).

## Results

The full run covers all 28 machines on an Apple M2 with 16 GB of memory. The block below is written
by `tsguard claims --write` from the files in `reports/`, and CI fails when it disagrees with them.

<!-- claims:begin -->
| Claim | Value |
| --- | --- |
| Training steps | 708,405 |
| Test steps | 708,420 |
| Channels | 38 |
| Feature specs | 63 |
| Models compared | 4 |
| Headline model | zscore |
| Headline event-level AUC-PR | 0.70 (95% CI 0.62 to 0.78) |
| MLflow runs | 144 |
| p95 HTTP round trip, client-side (ms) | 6.7 (budget 50) |

Macro-mean validation objective (on injected anomalies, what the headline was chosen by) and AUC-PR under each evaluation protocol, over entities (headline model in bold):

| Model | Validation objective | point_wise | point_adjust | pa_percent_k | event_level |
| --- | ---: | ---: | ---: | ---: | ---: |
| **zscore** | **0.671** | **0.50** | **0.85** | **0.69** | **0.70** |
| iforest | 0.240 | 0.47 | 0.84 | 0.68 | 0.54 |
| cnn_ae | 0.542 | 0.44 | 0.92 | 0.64 | 0.68 |
| lstm_ae | 0.484 | 0.43 | 0.95 | 0.66 | 0.73 |

Effect of the FFT features on event-level F1 and AUC-PR (mean ± sample std over seeds):

| Model | ΔF1 (points) | ΔF1 (relative %) | ΔAUC-PR |
| --- | ---: | ---: | ---: |
| zscore | +2.5 ± 1.8 | +7.4 ± 5.5 | -0.006 ± 0.000 |
| iforest | +2.0 ± 1.6 | +11.4 ± 8.3 | +0.013 ± 0.014 |
<!-- claims:end -->

A second full run on a GitHub-hosted x86_64 runner chose the same headline model, and every
macro-mean AUC-PR was within 0.0009 of the committed value. Provenance, the random-score baseline and
the protocol are in [docs/results.md](docs/results.md) and [docs/evaluation.md](docs/evaluation.md).

## Documentation

- [Results](docs/results.md): where every number comes from, and what the suite does not cover
- [Evaluation](docs/evaluation.md): the four protocols, label-free selection, variance
- [Architecture](docs/architecture.md): the packages, the selection data flow, where each guard sits
- [Features](docs/features.md): the 63 feature specs
- [Testing](docs/testing.md): test layers, CI jobs, the injected defects
- [Operations](docs/operations.md): running the service and the experiment, and what to do when
  they fail
- [Decision records](docs/adr/), [lessons](docs/lessons.md), [contributing](CONTRIBUTING.md),
  [security](SECURITY.md), [changelog](CHANGELOG.md)

## Limitations

- The full 28-machine run takes hours, so CI runs a two-machine smoke profile on every change.
- Runs are bit-identical on one machine. Another platform's BLAS or libm can change the last bit of
  a feature.
- Latency is measured over loopback, one request at a time.
- Model selection relies on synthetic injected anomalies, whose distribution is a modelling choice.
- The service has no authentication, and a model bundle is a pickle: load only bundles you built
  ([SECURITY.md](SECURITY.md)).

## License

MIT. See [LICENSE](LICENSE). SMD comes from the
[OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly) repository under its own MIT license and is
downloaded, never committed.

# Results

Where the README's numbers come from, why the protocol and the guards are built the way they are, and what the test suite does not cover.

## What the project measures

Anomaly detection on server metrics, built so that its numbers can be trusted. It compares four
detectors on the Server Machine Dataset (SMD: 28 machines, 38 channels, 708,405 train and 708,420
test rows, one row per minute): a robust z-score and Isolation Forest over 63 named features, and
1D-CNN and LSTM autoencoders over the 38 standardized raw channels. The models are not the point.
The evaluation protocol was fixed before any model ran; every threshold, hyper-parameter and the
headline model are chosen without a single test label; the common ways to leak future data or
labels are refused by the code itself; and the numbers in the results block are generated from the
files in `reports/` and checked against them. A FastAPI service scores one row at a time, and its
score matches the batch evaluation's score for that row within a relative 1e-6.

The README's results block is written by `tsguard claims --write` from `reports/`: the model numbers from
`metrics.json`, the run count from `mlflow_runs.csv` and the latency from `latency.json`. No number
in it is typed by hand. Once `reports/` holds any `.json` or `.csv` file, CI's `claims` job fails
when the block or `reports/claims.json` disagrees with those files.

## A protocol that random scores cannot beat

Most published SMD results use *point adjust*, which counts a whole anomaly segment as detected
when any one of its rows is flagged. SMD's segments run up to 3,161 rows, so a detector that knows
nothing does very well. Uniform random scores, five seeds, measured on the real labels:

| | point adjust F1\* | point-wise F1\* | event-level AUC-PR |
| --- | --- | --- | --- |
| machine-1-1 | 0.963 to 0.989 | 0.173 to 0.175 (within 0.0022 of flagging every row, 0.1728) | not measured |
| mean of 28 machines | 0.767 to 0.776 | about 0.08 | 0.039 to 0.049 |

The headline here is the **event-level AUC-PR**: each anomaly segment is one positive sample, and
the normal time is cut into one-hour chunks, each one negative sample, with a one-hour cooldown
after every incident. It counts incidents caught and quiet hours paged, which is how alerts are
experienced on call. Point-wise, point adjust and PA%K are reported next to it for every model.
`tests/protocol` pins the result as bounds: the default test run covers a synthetic-label version,
and the real-label versions run in the `protocol` CI job. Why each choice was made:
[docs/evaluation.md](evaluation.md) and [ADR 0001](adr/0001-event-level-protocol.md).

## Leakage guards that the code enforces

Leaks make results better, so they never look like bugs. Instead of relying on review, each
protection is a refusal by the object that holds the data: the feature pipeline refuses to evaluate
the rows its scaling was fitted on; test labels refuse to be read before the final evaluation; a
threshold cannot be frozen during the final evaluation, and each frozen threshold records how many
label reads preceded it, so the experiment stops if any threshold was frozen after a read; fold and
split builders are re-checked from their numbers; and a perturbation test replaces future rows with
noise and requires every earlier output to stay bit-for-bit the same. Ten known leaks (a centered
window, a backward fill, a whole-series scaler, a threshold tuned on test labels, an unpurged fold, a
shuffled split, ...) are injected on purpose, and the tests assert *which* guard catches each one:
[docs/testing.md](testing.md#the-injected-defects) and
[ADR 0003](adr/0003-guards-live-in-the-classes.md).

## Where every number comes from

- `reports/metrics.json` is the source of every model number. It is written by
  `tsguard reproduce --profile full` (`make reproduce`), run locally on an Apple M2 with 16 GB of
  memory, and it records the commit the code was at in `environment.git_sha` (with `+dirty` if a
  tracked file had uncommitted changes) and the git tree hash of `src/` in `environment.source_tree`,
  which names the code across merges, next to the platform, the library versions and the thread
  count.
- The committed run was made at commit `b85d382`. Its `git_sha` carries `+dirty` and it has no
  `source_tree`, because at that commit untracked files also counted as changes, the run's own
  output directory was untracked when it started, and `source_tree` did not exist yet; `git status`
  in that checkout lists no tracked change after the run. The commits since then changed the CLI,
  validation and the report schema: selecting machine-1-1 again at the current commit, with the
  run's tuned parameters, reproduces its pipeline, detector and test-score digests, thresholds and
  validation objectives bit for bit for all four models.
- `reports/mlflow_runs.csv` is the export of every tracked run (8 tuning trials per model plus one
  final run per model and machine) and the source of the run count. `reports/latency.json`, written
  by `scripts/latency.py` against a running service, is the source of the latency figure: a
  client-side HTTP round trip, taken on the headline model (the file records the model and bundle
  it measured, and `tsguard claims` refuses any other).
- `reports/claims.json` and the README's results block are derived from these three files by
  `tsguard claims --write`; `tsguard claims --check` recomputes them.
- The headline model is chosen by its validation objective on injected anomalies, before any test
  label is read, and `metrics.json` records that zero labels were read during selection.

## What the suite does not cover

- **Bit-identity across platforms.** Two runs with one seed, in one process on one machine,
  reproduce every digest bit for bit. Another BLAS or libm can change the last bit of a feature,
  and nothing claims a Linux run matches a macOS one.
- **The full 28-machine run in CI.** It takes hours, so CI runs a two-machine smoke profile on
  every change. The manual workflow (`.github/workflows/full-run.yml`) repeated the full run once,
  on 2026-11-19, on a hosted runner (x86_64, 4 vCPUs) at commit 1e91a3f; its reproduce step took
  2 h 16 min. It chose the same headline model with the same validation objective, its headline
  event-level AUC-PR is 0.698868 against the committed 0.698874, every macro-mean AUC-PR of the
  four models under the four protocols is within 0.0009 of the committed value, and the FFT
  ablation's relative F1 change is +7.4% ± 5.5 for the z-score (the same) and +11.6% ± 8.4 for
  Isolation Forest (+11.4% ± 8.3 committed). Its `metrics.json` and `mlflow_runs.csv` are in
  [`reports/linux-run/`](../reports/linux-run/). That is one run on one runner, not a promise for
  every platform, and no score digest matched bit for bit (see the previous point). An earlier
  attempt was cancelled after 2 h 12 min with no reason in its log.
- **CI on other platforms.** Every CI job runs on GitHub's hosted ubuntu runners (x86_64) and has
  passed there, `container` included: it built the image on linux/amd64 and served it healthy. No
  job runs on macOS, where the full run was made, or on arm64; the image was built for linux/arm64
  only on the M2.
- **Latency beyond one host.** Both measurements are sequential requests from a client on the same
  machine as the container, over loopback: the p95 in the results block, on the M2, and the
  `container` job's p95 of 14.7 ms (p99 16.1 ms) on a hosted runner (x86_64, 2 vCPUs) in the first
  pull request's run, where the job asserts the same 50 ms budget. A network hop and concurrent
  clients are not measured.
- **Alerting.** The service returns a score and a decision per row. Deduplication, routing and
  paging (Slack or otherwise) are out of scope.
- **The realism of the injected anomalies.** Model selection runs on synthetic anomalies of four
  kinds. Their distribution is a modelling choice, not a measurement of real incidents.
- **Hostile clients.** The service has no authentication, and a model bundle is a pickle: load only
  bundles you built. See [SECURITY.md](../SECURITY.md).

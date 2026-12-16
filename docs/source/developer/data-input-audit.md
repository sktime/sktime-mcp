# Data-input workflow audit

Audit date: 6 December 2026. Baseline: `96359a1945291dcf58780aed23773c91a61b13d3`.
This report describes the input validation changes and the remaining gaps observed
in the same checkout. A passing load is not treated as evidence of a usable
forecasting or evaluation workflow.

## What was exercised

The source audit has 24 cases. Each case checks loading and inspection, a temporal
train/test split with disjoint indexes, model construction, fitting, four-step
inference, held-out MAE, two-fold forecasting evaluation, an actual PNG plot,
CSV/JSON/Parquet prediction save-and-reload, model save/reload with prediction
comparison, and executing generated Python in a separate process. Fit is the
training operation. Export execution has a 45-second timeout.

| Input family | Cases | Result and evidence |
| --- | --- | --- |
| Inline dict of columns | Synchronous and asynchronous | Complete workflow passed |
| Registered custom adapter | Pandas-backed custom adapter | Complete workflow passed |
| Local files | CSV, TXT, TSV, XLSX, legacy XLS, Parquet, PQ, JSON; asynchronous CSV | Complete workflow passed for all nine cases |
| HTTP URLs | The same eight suffixes; asynchronous CSV | Complete workflow passed for all nine cases, against a real local HTTP server |
| SQL | SQLite table, parameterized query, asynchronous table | Complete workflow passed; no live PostgreSQL/MySQL service was available |
| Native DataFrames | DatetimeIndex, PeriodIndex, RangeIndex, integer index, timezone-aware index, float32 target, integer target | Complete workflows passed; these native objects use the Python API because MCP accepts JSON |
| No exogenous features | Inline numeric series | Complete workflow covered in pytest |
| Exogenous learning | YfromX with linear regression and a varying held-out feature | Prediction matched held-out targets; MAE computed through MCP was below 1e-8 |

The eight file suffixes are every suffix advertised by the file/URL adapters.
Optional Excel engines other than openpyxl/xlrd are allow-listed but were not
installed or exercised. SQL driver availability alone is not live-database validation.
The tests use synthetic data and disposable local resources, with no credentials
or production datasets.

The 13 representation probes include the seven passing native DataFrames above
and six deliberately broader inputs:

| Representation | Observed result | Required work |
| --- | --- | --- |
| Panel and hierarchical MultiIndex DataFrames | Load succeeds, but conversion stores a Series with MultiIndex; inspection crashes and splitting cannot use the representation | Preserve the correct DataFrame mtype, validate before storing, and implement group-aware evaluation |
| Floating point time index | Load succeeds, inspection/split fail later | Reject unsupported index types at load, or require an explicit index conversion policy |
| pandas Series and NumPy array | Rejected by the pandas adapter | These are upstream sktime types, but are not currently accepted by this adapter; add explicit conversion contracts if desired |
| JSON list of records | Rejected | Document dict-of-columns input or add a defined records schema |

Timezone-aware input preserved the values in this smoke workflow, but conversion
to PeriodIndex drops timezone information and emits a warning. This is not
certification of DST behavior or of timezone-preserving round trips.

## All advertised demo datasets

All 21 datasets returned by `list_available_data(is_demo=True)` were loaded and
run through MCP model construction, fit, predict, plotting attempts, all three
prediction export formats, model save, and generated-code execution.

| Task and datasets | Fit/inference | Held-out evaluation | Plotting and export |
| --- | --- | --- | --- |
| Forecasting: PBS_dataset, airline, shampoo_sales, uschange | Passed | Passed, including complete own-data workflows | PNG and CSV/JSON/Parquet round trips passed; generated code executed |
| Forecasting: longley, lynx | Passed | Forecast and score passed | PNG passed; CSV/JSON reload changes annual PeriodIndex to an integer index; Parquet retained it; generated code executed |
| Forecasting: hierarchical_sales_toydata | Passed through the built-in dataset path | Own-data hierarchical workflow unavailable | Generic plotting rejects MultiIndex; prediction saves and generated code execution passed |
| Forecasting: macroeconomic | Passed through the built-in dataset path | Own-data multi-target workflow unavailable | Generic plotting rejects 12 target variables; prediction saves and generated code execution passed |
| Classification: acsf1, arrow_head, basic_motions, gunpoint, italy_power_demand, japanese_vowels, osuleaf, plaid, unit_test | Training-data smoke predictions passed | Unavailable through the current paired-feature/label input contract | NumPy predictions lack reusable handles, blocking plot/save tools; generated code executed |
| Regression: covid_3month, tecator | Training-data smoke predictions passed | Same contract gap as classification | Same reusable-handle gap; generated code executed |
| Detection: electric_devices_segmentation, gun_point_segmentation | Training-data smoke predictions passed | No held-out detection evaluation in this audit | Prediction saves passed; generic plotting cannot render interval objects; generated code failed |

Classification, regression, and detection smoke predictions use training inputs.
They are **not** accuracy measurements. Own-data paired panels/labels, splitting,
and evaluation remain work for issue #598. Instantiating an estimator does not
establish complete support for its task.

The prediction-mode audit exercised `predict`, `predict_interval`,
`predict_quantiles`, `predict_var`, and `predict_proba` with a fitted NaiveForecaster.
All five returned reusable handles and saved CSV/JSON/Parquet outputs. Point and
variance plots passed. Interval, quantile, and distribution plots failed because
the generic plotter expects a univariate series. `skpro` was installed for the
probability-distribution check; it is not implied to be a core dependency.

## Fixes included in this PR

| Finding | Before | Change and acceptance evidence |
| --- | --- | --- |
| Frequency expansion can exhaust memory | Two widely separated dates plus a very fine frequency request an unbounded grid | Bounded-period grid generation enforces `SKTIME_MCP_MAX_FREQUENCY_ROWS` (default 1,000,000). Explicit over-budget grids fail; inferred over-budget grids are skipped and reported. Guarded tests reject unbounded calls before allocation |
| Invalid explicit frequency is silently ignored | Pandas/file inputs can appear successful despite an invalid frequency | Invalid, empty, zero, negative, and boolean values are rejected consistently across pandas/file/SQL; 21 source/value combinations tested |
| Target leakage through exogenous columns | Caller can include the target among predictors | Reject the target in `exog_columns` across inline, file, and SQL inputs |
| Excel option triggers arbitrary module import | The engine option is used as a module name before pandas validates it | Allow only known pandas engines; a spy verifies an arbitrary module is never imported. This removes import-time side effects, not proof of unconditional remote code execution |
| Inline date autodetection fails on common input | RangeIndex prevents date autodetection; non-string column names can crash name checks | Detect date columns in ordinary dict/DataFrame input, preserve existing temporal/group indexes, and guard column-name handling |
| Duplicate column labels produce internal failures | Ambiguous target selection can produce an internal shape/type error | Reject duplicate labels in the validation report |
| Optional adapters escape routine CI coverage | Missing optional dependencies can skip format tests | CI test jobs install `.[dev,sql,files]`; xlwt generates a real legacy XLS fixture |

The baseline negative suite produced 12 failures and five passes before fixes.
The expanded boundary suite has 36 checks, including a server-limit override
attempt and SQL filter injection supplied as a literal bound value. No real large
allocation, decompression bomb, private network target, or destructive SQL was used.

## Remaining findings and recommended fixes

Priorities describe development order and impact within the tested deployment
model; they are not CVSS ratings. Security impact depends on whether callers are
trusted and on the server account's filesystem, network, and database permissions.

| Priority | Finding and evidence | Proposed fix and acceptance test |
| --- | --- | --- |
| P1 | **Future target leakage from automatic backfill.** `[null, null, null, 100]` becomes training values `[100, 100, 100]` after holding out the last row, because auto-format calls forward-fill/backfill before splitting | Preserve missing observations at ingestion; fit imputers on each training fold. At minimum make noncausal backfill explicit. A held-out value must never affect training repairs |
| P1 for untrusted clients | **No universal decoded-data budget.** The frequency grid is now bounded, but local/inline/SQL inputs and decoded compressed files lack a shared row/cell/byte cap. URL transfer limits are not a decoded-memory guarantee. This is a code-path review, not a bomb execution | Operator-enforced byte/row/cell, parser time, and concurrent-job budgets; enforce during streaming/decoding before materialization. Test using small fake streams and deliberately tiny limits |
| P1 for untrusted clients | **File, SQL, and URL permissions remain caller-driven.** Private-IP URL blocking is opt-in; local paths and connection/query options exercise server authority | Define an operator policy for permitted roots, hosts/schemes, read-only database connections, and query permissions. Caller flags must not weaken that policy. Preserve intentionally trusted local workflows |
| P1 | **Panel/hierarchical and multi-target contracts are incomplete.** Some inputs load but fail later, and classification/regression lack paired held-out materialization | Validate stored mtypes, retain grouping/time/label schema, and complete issue #598 with real train/test scoring for each task |
| P2 | **Synchronous loading blocks the server event loop.** A controlled 0.12-second adapter sleep causes about a 0.13-second heartbeat gap | Offload blocking source work consistently; retain a responsiveness regression while loading. Async mode helps, but validation/formatting also need bounded work |
| P2 | **Duplicate observations are discarded by default.** `[1, 99, 2]` at duplicated timestamps stores `[1, 2]`; a count is reported | Default to a conflict error or require an explicit first/last/aggregation policy, preserving a transformation record |
| P2 | **Prediction results are not uniformly reusable.** All nine classifier and both regressor smoke predictions lack data handles | Store array outputs with instance/label metadata; allow save/plot/score without client-side reconstruction |
| P2 | **Time-index provenance is lost on text round trips.** Annual PeriodIndex in longley/lynx reloads as integer years from CSV/JSON; timezone conversion drops zone semantics | Serialize an index schema or sidecar and restore it explicitly. Test annual periods, integer years, timezones, and DST separately |
| P2 | **Plot support depends on output shape.** Hierarchies, multiple variables, intervals, quantiles, distributions, and detection intervals fail generic plotting | Dispatch by result kind: group/facet selection, interval bands, quantile curves, distribution summaries, and detection overlays |
| P2 | **Code export is not a reproduction of loaded user data.** The source workflows execute an airline demo; detection exports use a forecaster-shaped example and fail | Export a safe, redacted source recipe plus preprocessing/split/fit/predict steps, without embedding credentials. Generate task-specific detection examples and execute every task's export in CI |
| P2 | **Validation errors arrive too late.** Inspection of unsupported stored representations raises `NoneType.get` | Validate at ingestion and return structured mtype/scitype errors before a handle is advertised as usable |

The bounded input fixes do not resolve these existing architectural gaps. Issue
#598 should remain open. The frequency work overlaps the concern in PR #451;
this change is independently implemented and does not imply acceptance of that
PR's unrelated changes. Windows file-URI handling in PR #599 is separate and was
not duplicated here. Earlier contributor work should be reviewed on its own merits.

## Reproduce and interpret the evidence

```bash
python -m pip install -e '.[dev,sql,files]'
pytest tests/ -q
python -m tests.test_data_input_workflows --output /tmp/input-audit
python -m pip install skpro
python -m tests.data_input_task_audit --output /tmp/task-audit
ruff check .
ruff format --check .
sphinx-build -W --keep-going docs/source docs/_build/html
```

The JSON reports distinguish passed, failed, blocked, and unavailable stages.
Plots, generated Python, prediction files, environment versions, and JUnit test
results accompany the retained evidence. Model persistence checks use only locally
generated trusted models. The SQL filter test verifies binding in the supported
filter path; it does not claim arbitrary SQL queries are sandboxed.

Validation: **847 tests passed** with sktime 1.3.0, pandas 3.0.6, and NumPy 2.5.5.
The selected input/format/validation compatibility suite passed **100 tests** with
sktime 1.1.0, pandas 2.2.3, and NumPy 2.2.6. Ruff lint/format and the Sphinx
build with warnings treated as errors passed. The original baseline suite passed
778 tests. These are local results; the PR CI result is reported separately.

Local execution
uses Linux and Python 3.12. Native Windows/macOS and live PostgreSQL/MySQL have
not been exercised. CI covers Python 3.10 through 3.14 on Linux. This audit covers
the advertised inputs and 21 demo datasets, not every estimator or every upstream
sktime mtype, optional backend, malformed workbook, or dependency vulnerability.

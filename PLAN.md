# obi-sweep: Order-Book-Imbalance Parameter Sweep

A small research platform that tests a top-of-book imbalance signal across thousands of parameter sets, with a Rust fill simulator, benchmarked on standard vs. free-threaded Python.

Origin story: an L3-book gradient idea demoed to the quants at First Boston during NASDAQ market-making days, rebuilt with 2026 tooling.

Owner: Daniel (GitHub: McSavage)
Repo: github.com/McSavage/obi-sweep (branch `main`)
Hardware: Optiplex (Dell OptiPlex 7050, i7, 4 cores / 8 threads, Linux Mint 22.x, integrated graphics only) as compute node; Windows 11 as client (VS Code over SSH, IB Gateway).

Last updated: 2026-12-01 (LOBSTER sanity check done)

---

## 0. Status

| Item | Status |
|---|---|
| System packages, uv, Rust | Done |
| Interpreters 3.14, 3.14t, 3.15, 3.15t | Done |
| Wheel probe on free-threaded builds | Done, see Findings |
| Split environments (`.venv`, `.venv-ft`) | Done, GIL confirmed off in `.venv-ft` |
| Repo pushed to GitHub, `data/` ignored | Done |
| LOBSTER AMZN level-10 sample unzipped | Done |
| File sanity check (row counts, columns) | Done, see Findings |
| Phase 1: ingest, features, pure-Python sim | **Next** |

## Findings log (copy each into NOTES.md as it happens)

- 2026-11-24: Polars and DuckDB have no cp314t or cp315t wheels. NumPy and PyArrow do.
- 2026-11-24: Polars source build for 3.14t was OOM-killed (SIGKILL) on the 7050. Do not build Polars from source on this box.
- 2026-11-24: Decision: split pipeline. Features on standard 3.14, sweep on free-threaded 3.14t.
- 2026-12-01: LOBSTER AMZN 2012-06-21 level-10 sample is clean. 269,748 rows in both files, 6 and 40 columns, timestamps 34200.017 to 57599.959 and never decreasing. No halts (type 7), no dummy prices (±9999999999), no zero sizes, no crossed or locked books. Message types: 131,954 submits, 2,917 partial cancels, 123,458 deletes, 8,974 visible executions, 2,445 hidden executions.
- 2026-12-01: 8,483 rows share a timestamp with the previous row. Keep file order as the event sequence, and do not sort by time alone.
- 2026-12-01: Each orderbook row is the book *after* its message (checked on rows 1-3). L1 spread is 1 to 77 ticks, with a mean of 13.1. Price range is $220.51 to $226.04.
- 2026-12-01: Trade sign comes from the ReadMe: when an execution's direction is -1 (a sell limit order was hit), the trade was buyer-initiated, and the reverse for +1. Use the negated direction as the aggressor sign.

---

## 1. Goal

Produce a public repo whose README opens with one benchmark table:

| Fill simulator | Standard 3.14, threads | Free-threaded 3.14t, threads | Processes (baseline) |
|---|---|---|---|
| Pure Python loop | runs/sec | runs/sec | runs/sec |
| Rust kernel (PyO3) | runs/sec | runs/sec | runs/sec |

Plus:
- A thread-scaling curve (1, 2, 4, 8 workers). The box has 4 physical cores and 8 hardware threads, so expect scaling to bend between 4 and 8 (hyperthreads share a core). Say so in the README.
- py-spy flamegraphs before and after the Rust port.
- A results chart showing at what fee/spread the edge disappears.

What it demonstrates, mapped to the req:

| Req bullet | Demo piece |
|---|---|
| Thousands of simulations in parallel | The parameter sweep |
| Arrow, Polars, DuckDB, tick-level history | Partitioned Parquet, Polars features, Arrow hand-off between runtimes |
| Rust kernels via PyO3 | `fill_sim` crate |
| Free-threaded concurrency | The benchmark table, plus the split-runtime finding |
| uv/ruff hygiene, benchmarking over assuming | uv, ruff, pytest, py-spy, wheel probe before committing |
| Research as a systems problem | Point-in-time joins, runtime vs. iteration speed |

Out of scope: CUDA, JAX, Triton, Kafka, Ray, Kubernetes, kdb+. Optional later: one JAX row on rented GPU time.

---

## 2. Architecture: two runtimes, Parquet in between

```
.venv     standard CPython 3.14     polars, duckdb, pyarrow, numpy
          ingest_lobster.py  ->  data/parquet/book/...
          build_features.py  ->  data/parquet/features/...
                                        |
                                   Parquet (Arrow)
                                        |
.venv-ft  free-threaded 3.14t       pyarrow, numpy, fill_sim (Rust)
          run_sweep.py reads features once, shares arrays across threads
          ->  results/bench.parquet, results/sweep.parquet
```

Rules:
- The free-threaded environment never gets Polars or DuckDB until they ship `t` wheels. Re-run the probe (2.3) every month or so; when they land, record it as a finding.
- Every install into `.venv-ft` uses `--no-build`, so nothing can trigger a source compile.
- The standard-Python benchmark column runs `run_sweep.py` from `.venv`, which also has numpy and pyarrow. Same script, same inputs, different interpreter.

### 2.1 Environment reference (already set up)

```bash
cd ~/dev/obi-sweep

# standard project environment (uv manages it)
uv python pin 3.14
uv add polars pyarrow duckdb numpy
uv add --dev ruff pytest py-spy maturin

# free-threaded environment (managed by hand)
uv venv .venv-ft --python 3.14t
uv pip install --python .venv-ft --no-build numpy pyarrow
```

How to run things:

| Task | Command |
|---|---|
| Anything in the standard env | `uv run python scripts/<name>.py` |
| Anything in the free-threaded env | `.venv-ft/bin/python scripts/<name>.py` |
| Add a package to the free-threaded env | `uv pip install --python .venv-ft --no-build <pkg>` |

### 2.2 GIL check

`scripts/gil_check.py`:

```python
import sys, sysconfig

print("version:", sys.version)
print("free-threaded build:", bool(sysconfig.get_config_var("Py_GIL_DISABLED")))
print("GIL enabled at start:", sys._is_gil_enabled())

import numpy, pyarrow  # noqa: E401,F401
try:
    import fill_sim  # noqa: F401
    print("fill_sim imported")
except ImportError:
    print("fill_sim not built yet")

print("GIL enabled after imports:", sys._is_gil_enabled())
```

Run in both environments. Expected: `.venv` prints True, `.venv-ft` prints False. Re-run after every new dependency or Rust build in `.venv-ft`.

### 2.3 Wheel probe (re-run occasionally)

```bash
for v in 3.14t 3.15t; do
  uv venv /tmp/probe-$v --python $v -q
  for p in numpy pyarrow duckdb polars; do
    if uv pip install -q --dry-run --python /tmp/probe-$v --no-build $p >/dev/null 2>&1; then
      echo "$v  $p  wheel OK"
    else
      echo "$v  $p  NO WHEEL"
    fi
  done
done
```

---

## 3. Data

### 3.1 Primary: LOBSTER sample files (free, in hand)

AMZN level-10 sample, unzipped in `data/raw/lobster/`. Two CSVs with the same row count, one row per book event.

**First thing on return:** sanity check.

```bash
cd ~/dev/obi-sweep/data/raw/lobster
ls -lh
wc -l *message_10.csv *orderbook_10.csv
head -3 *message_10.csv
head -3 *orderbook_10.csv | cut -c1-120
```

Expect equal row counts, 6 columns in the message file, 40 in the orderbook file. Verify against the README in the zip; it is authoritative over this table.

**message file** (`*_message_10.csv`), no header:

| col | name | notes |
|---|---|---|
| 0 | time | seconds after midnight, decimal (about 34200 at the open) |
| 1 | type | 1 submit, 2 partial cancel, 3 delete, 4 visible execution, 5 hidden execution, 7 trading halt |
| 2 | order_id | |
| 3 | size | shares |
| 4 | price | dollars x 10000 |
| 5 | direction | 1 buy order, -1 sell order. For executions this is the side of the resting order, so aggressor sign = -direction |

**orderbook file** (`*_orderbook_10.csv`), no header, repeating per level:
`ask_px_1, ask_sz_1, bid_px_1, bid_sz_1, ask_px_2, ...`

Layout on disk:

```
data/raw/lobster/                                    # untouched zip + CSVs
data/parquet/book/symbol=AMZN/date=2012-06-21/       # ingested, standard env
data/parquet/features/symbol=AMZN/date=2012-06-21/   # features, standard env
```

### 3.2 Secondary (later phases)

| Source | Use | Cost |
|---|---|---|
| Databento | More book data (futures, equities) | Free signup credits, check current terms |
| Interactive Brokers API | Live tick collector (Phase 4). Not for bulk history: request caps and pacing limits. Depth needs a market-data subscription. | Existing account |
| FRED / ALFRED | Macro release dates and first-print vintages for the point-in-time join | Free, API key required |

---

## 4. Repo layout

```
obi-sweep/
  pyproject.toml           # standard env deps (uv)
  .python-version          # 3.14
  .venv/                   # standard env (gitignored)
  .venv-ft/                # free-threaded env (gitignored)
  README.md
  NOTES.md                 # findings log, one dated line per finding
  PLAN.md                  # this file
  scripts/
    gil_check.py
    ingest_lobster.py      # standard env: CSV -> book Parquet
    build_features.py      # standard env: book -> features Parquet
    run_sweep.py           # either env: benchmark harness
  src/obi_sweep/
    __init__.py
    features.py            # Polars (standard env only)
    io.py                  # pyarrow loaders (both envs)
    sim_py.py              # pure-Python fill simulator (both envs)
    sweep.py               # param grid, executors, timing (both envs)
  rust/fill_sim/
    Cargo.toml
    pyproject.toml         # maturin
    src/lib.rs
  tests/
    test_sim_parity.py     # Python and Rust sims must agree
  data/                    # gitignored
  results/                 # parquet + charts + flamegraphs
```

Import rule: anything that runs in `.venv-ft` (`io.py`, `sim_py.py`, `sweep.py`, `run_sweep.py`) must not import Polars or DuckDB, even indirectly. Keep `features.py` separate.

---

## 5. Phase 1 (weekend 1): ingest, features, pure-Python sim, first row

### 5.1 Ingest (standard env)

`scripts/ingest_lobster.py`: read message and orderbook CSVs with `pl.read_csv(has_header=False)`, name columns, horizontally concat, convert prices to float dollars, add `symbol` and `date`, write Parquet under `data/parquet/book/symbol=.../date=.../`.

```bash
uv run python scripts/ingest_lobster.py
```

### 5.2 Features (standard env)

`src/obi_sweep/features.py`, called by `scripts/build_features.py`:

```python
import polars as pl

def level1_features(path: str) -> pl.DataFrame:
    return (
        pl.scan_parquet(path)
        .with_columns(
            mid=(pl.col("ask_px_1") + pl.col("bid_px_1")) / 2,
            spread=pl.col("ask_px_1") - pl.col("bid_px_1"),
            imb=(pl.col("bid_sz_1") - pl.col("ask_sz_1"))
                / (pl.col("bid_sz_1") + pl.col("ask_sz_1")),
        )
        .select("time", "bid_px_1", "ask_px_1", "mid", "spread", "imb")
        .collect()
    )
```

Write the result to `data/parquet/features/symbol=AMZN/date=2012-06-21/part-0.parquet`. This file is the contract between the two runtimes.

Stretch: depth-weighted imbalance over levels 1 to 5 (closer to the original "gradient" idea).

### 5.3 Loader (both envs)

`src/obi_sweep/io.py`, pyarrow only:

```python
import pyarrow.parquet as pq

def load_features(path: str):
    t = pq.read_table(path, columns=["imb", "bid_px_1", "ask_px_1"])
    return (
        t.column("imb").to_numpy(),
        t.column("bid_px_1").to_numpy(),
        t.column("ask_px_1").to_numpy(),
    )
```

Load once per process. Threads share these arrays (read-only). The pure-Python sim gets `.tolist()` copies so it measures interpreter speed, not NumPy element access.

### 5.4 Pure-Python simulator (both envs)

Deliberately branchy and sequential: the workload that belongs in Rust.

Rules:
- Flat: if `imb > thr` buy at ask; if `imb < -thr` sell at bid.
- Exit after `hold` events: long exits at bid, short exits at ask.
- Subtract `fee` per share per side.
- One position at a time, one share.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Params:
    thr: float
    hold: int
    fee: float

@dataclass(frozen=True)
class Result:
    params: Params
    pnl: float
    trades: int
    wins: int

def simulate(imb, bid, ask, p: Params) -> Result:
    n = len(imb)
    pos = 0
    entry = 0.0
    exit_at = -1
    pnl = 0.0
    trades = wins = 0
    for i in range(n):
        if pos != 0 and i >= exit_at:
            px = bid[i] if pos > 0 else ask[i]
            gain = (px - entry) * pos - 2 * p.fee
            pnl += gain
            trades += 1
            wins += gain > 0
            pos = 0
        if pos == 0:
            if imb[i] > p.thr:
                pos, entry, exit_at = 1, ask[i], i + p.hold
            elif imb[i] < -p.thr:
                pos, entry, exit_at = -1, bid[i], i + p.hold
    return Result(p, pnl, trades, wins)
```

Note: `imb` can be NaN if both sizes are zero (empty touch). Decide in features.py whether to drop or fill those rows, and record the choice.

### 5.5 Sweep and harness (both envs)

Grid, for example: `thr` 20 values from 0.1 to 0.86, `hold` 10 values from 5 to 500 events, `fee` 5 values from 0 to 0.005. That is 1,000 runs. Scale up once timing is known.

```python
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from itertools import product

def grid():
    thrs = [0.1 + 0.04 * i for i in range(20)]
    holds = [5, 10, 20, 50, 100, 150, 200, 300, 400, 500]
    fees = [0.0, 0.001, 0.002, 0.003, 0.005]
    return [Params(t, h, f) for t, h, f in product(thrs, holds, fees)]

def run(executor_cls, workers, fn, params):
    t0 = time.perf_counter()
    with executor_cls(max_workers=workers) as ex:
        results = list(ex.map(fn, params))
    return results, time.perf_counter() - t0
```

For threads, `fn` closes over the shared arrays. For processes, load the arrays in a pool initializer (each process gets its own copy, which is the point of the comparison).

Run the matrix:

```bash
PY_STD=".venv/bin/python"
PY_FT=".venv-ft/bin/python"

for PY in $PY_STD $PY_FT; do
  for w in 1 2 4 8; do
    $PY scripts/run_sweep.py --sim py --executor thread --workers $w
  done
  $PY scripts/run_sweep.py --sim py --executor process --workers 4
done
```

Append each run's timing to `results/bench.parquet` (pyarrow) with columns: `interpreter, gil_enabled, sim, executor, workers, n_runs, seconds, runs_per_sec`. Always record `sys._is_gil_enabled()` at runtime, not the interpreter name.

Expected (to be confirmed, not assumed): standard-Python threads show little or no scaling on the pure-Python sim; free-threaded threads scale toward 4, then flatten toward 8.

For final README numbers, run from a plain `ssh` session in Windows Terminal with VS Code disconnected.

Profile one run:

```bash
.venv/bin/py-spy record -o results/flame_py.svg -- \
  .venv-ft/bin/python scripts/run_sweep.py --sim py --executor thread --workers 1 --n 50
```

(py-spy lives in the standard env but can profile any Python process.)

---

## 6. Phase 2 (weekend 2): Rust kernel, second row

Building our own small crate is fine on this box. Only Polars-sized builds hit the memory limit.

### 6.1 Crate

```bash
mkdir -p rust && cd rust && cargo new --lib fill_sim && cd fill_sim
```

`Cargo.toml` essentials:

```toml
[lib]
name = "fill_sim"
crate-type = ["cdylib"]

[dependencies]
pyo3 = { version = "*", features = ["extension-module"] }
numpy = "*"
```

Pin `pyo3` and `numpy` to matching current versions (the numpy crate tracks PyO3 releases) and confirm the PyO3 release supports 3.14t. Check crates.io and the PyO3 changelog the day you build.

`src/lib.rs` sketch:

```rust
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

#[pyfunction]
fn simulate(
    py: Python<'_>,
    imb: PyReadonlyArray1<f64>,
    bid: PyReadonlyArray1<f64>,
    ask: PyReadonlyArray1<f64>,
    thr: f64,
    hold: usize,
    fee: f64,
) -> PyResult<(f64, u64, u64)> {
    let (imb, bid, ask) = (imb.as_slice()?, bid.as_slice()?, ask.as_slice()?);
    // Release the interpreter for the hot loop.
    // Method is `allow_threads` in older PyO3, `detach` in newer releases.
    let out = py.allow_threads(|| {
        let (mut pos, mut entry, mut exit_at) = (0i8, 0.0f64, 0usize);
        let (mut pnl, mut trades, mut wins) = (0.0f64, 0u64, 0u64);
        for i in 0..imb.len() {
            if pos != 0 && i >= exit_at {
                let px = if pos > 0 { bid[i] } else { ask[i] };
                let gain = (px - entry) * pos as f64 - 2.0 * fee;
                pnl += gain;
                trades += 1;
                if gain > 0.0 { wins += 1; }
                pos = 0;
            }
            if pos == 0 {
                if imb[i] > thr { pos = 1; entry = ask[i]; exit_at = i + hold; }
                else if imb[i] < -thr { pos = -1; entry = bid[i]; exit_at = i + hold; }
            }
        }
        (pnl, trades, wins)
    });
    Ok(out)
}

#[pymodule(gil_used = false)]   // declares the module safe without the GIL
fn fill_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    Ok(())
}
```

Why `gil_used = false` matters: without it, importing the module on a free-threaded build silently re-enables the GIL. Run `gil_check.py` in `.venv-ft` after building to prove it stays off.

### 6.2 Build one wheel per interpreter

maturin (in the standard env) builds a wheel for any interpreter you point it at:

```bash
cd ~/dev/obi-sweep

# standard 3.14
uv run maturin build --release -m rust/fill_sim/Cargo.toml -i .venv/bin/python
# free-threaded 3.14t
uv run maturin build --release -m rust/fill_sim/Cargo.toml -i .venv-ft/bin/python

ls rust/fill_sim/target/wheels/
# expect one cp314 wheel and one cp314t wheel
```

Install each into its environment:

```bash
uv pip install --python .venv    rust/fill_sim/target/wheels/fill_sim-*-cp314-cp314-*.whl
uv pip install --python .venv-ft --no-build rust/fill_sim/target/wheels/fill_sim-*-cp314-cp314t-*.whl
```

Rebuild and reinstall both after every Rust change (wrap it in a small `scripts/build_rust.sh`).

### 6.3 Parity test (before benchmarking)

`tests/test_sim_parity.py`: for 50 random `Params`, assert Python and Rust return the same `trades` and `wins`, and `pnl` within 1e-9. Run it in both envs:

```bash
uv run pytest tests/
.venv-ft/bin/python -m pytest tests/    # needs: uv pip install --python .venv-ft --no-build pytest
```

A fast wrong answer is worthless.

### 6.4 Second benchmark row and flamegraph

Same matrix as 5.5 with `--sim rust`. Then `py-spy record` again, saved as `results/flame_rust.svg`. The before/after pair goes in the README.

Note for the writeup: the Rust kernel releases the interpreter, so it should already scale on standard-Python threads. The interesting comparison is how much free-threading adds on top, which depends on how much Python glue remains per run.

---

## 7. Phase 3: README and results

README order:
1. One paragraph: what it is, the First Boston origin, what was measured.
2. Benchmark table (filled in).
3. Scaling curve chart (1 to 8 workers, marking the 4-core boundary).
4. Flamegraphs, before and after.
5. Results chart: PnL by threshold and fee, showing where the edge dies against the spread.
6. Findings: the wheel probe and split-runtime decision, GIL behavior per library, the OOM on the Polars source build, what did not scale and why.
7. Limits: one day of 2012 data proves the plumbing, not the alpha; 4-core box caps scaling; no queue-position modeling (fills assume you get the touch).

---

## 8. Phase 4 (optional)

- **IB live collector**: IB Gateway plus `ib_async` (community successor to `ib_insync`), tick-by-tick bid/ask to Parquet in the same partition layout. Runs in the standard env. Check current pacing rules in IB docs.
- **Point-in-time join** (standard env, Polars `join_asof`): CPI release timestamps and first-print values from ALFRED onto the tick stream; look at depth and spread in the seconds around the print. Show first-print vs. revised values to illustrate lookahead bias.
- **CI**: GitHub Actions with maturin to build `fill_sim` wheels for Linux and Windows, both cp314 and cp314t.
- **GPU row**: vectorized sweep in JAX on CPU, then the same code on a few dollars of rented GPU time.
- **Re-probe**: when Polars ships a `t` wheel, collapse back to one runtime and benchmark the difference.

---

## 9. Talking points this enables

- "Backtest speed pays off in steps, not linearly. The goal is getting a run under the attention threshold so the researcher never leaves the loop."
- "I probed wheel availability before committing. Polars and DuckDB had no free-threaded wheels, and a source build OOM'd, so I split the pipeline: features on standard CPython, sweep on 3.14t, Parquet as the contract between them."
- "I benchmark first. The fill sim is branchy and sequential, so it went to Rust on CPU. The sweep is the vectorizable part, so that is the GPU candidate."
- "On free-threaded Python, one undeclared extension silently brings the GIL back. I check `sys._is_gil_enabled()` at runtime and record it with every benchmark."
- "As-of joins I know from production on Quartz and Sandra; here it is `join_asof` in Polars. Same concept as kdb+ `aj`."

---

## 10. Next session checklist

- [x] LOBSTER file sanity check (3.1), compare with the zip's README
- [ ] Decide NaN handling for empty-touch rows (this file has none, but ingest should still map ±9999999999 to null for other samples)
- [ ] `scripts/gil_check.py` committed, run in both envs
- [ ] `scripts/ingest_lobster.py` (standard env) writes book Parquet
- [ ] `scripts/build_features.py` writes features Parquet
- [ ] `io.py` loads features in `.venv-ft` without importing Polars
- [ ] `sim_py.py` + `sweep.py` + `run_sweep.py`, first benchmark row
- [ ] Commit and push after each step

# Detector Fault Detection — Causal Telemetry Benchmark

A Python fault detection benchmark and interactive web dashboard for **simulated detector/sensor telemetry** containing **spikes**, **slow drifts**, and **stuck (frozen) values**.

Every feature and detector operates **strictly causally** — using only past and current samples (`t <= i`) so the pipeline mirrors a live online monitor.

## Step-by-Step Pipeline

1. **Simulate Sensor Telemetry (`detector/simulator.py`)**
   - Generates `n = 6000` samples of a slowly varying sinusoidal baseline with Gaussian noise:
     `x(t) = 50 + 2 * sin(t / 300) + Normal(0, 1)`.
   - Injects alternating faults every 450 samples starting at `t = 400`:
     - **Spike** (length 5): instantaneous `+8` step.
     - **Drift** (length 120): linear ramp from `0` to `+6`.
     - **Stuck** (length 80): sensor frozen at `x[start]`.

2. **Causal Feature Extraction (`detector/features.py`)**
   - Uses only `x[:t+1]` for each sample `t`:
     - `f0`: `x[t] - median(past_200)` — instantaneous deviation from recent baseline.
     - `f1`: `mean(win_20) - median(past_200)` — sustained 20-sample window shift.
     - `f2`: `std(win_20)` — local rolling volatility.
     - `f3`: consecutive identical samples ending at `t`.

3. **Fit & Validation Calibration (`detector/models.py`)**
   - All three detectors are fit only on **normal samples (`y == 0`)** from **Seed 1**.
   - Decision thresholds are calibrated on **normal samples (`y == 0`)** from **Seed 2** using the `(1 - target_far)` quantile (default `target_far = 0.01` for ~1% false alarm rate).

4. **Multi-Seed Evaluation (`detector/evaluate.py`)**
   - Evaluated across 10 independent test seeds (`3..12`), reporting mean ± std for Precision, Recall, False Alarm Rate (FAR), per-fault-type Recall, Event Recall, and Mean Detection Delay.

5. **Failure Mode Analysis**
   - **Z-Score**: Catches spikes (100%) and late drifts (~40%), but **completely misses stuck values (0%)** because a sensor frozen at a normal value has near-zero deviation from baseline.
   - **Isolation Forest**: Partially isolates spikes (~61%), but **fails on drifts (~0%) and stuck values (~0%)** in unscaled 3D feature space at a 1% FAR threshold because normal tail fluctuations compete with anomalies.
   - **Rule-Based Checks**: Combines jump z-score, sustained window shift z-score, and consecutive-identical check (`x[t] == x[t-1] == x[t-2]`). Catches **spikes (100%)** and **stuck values (97.5%, 2-sample delay)**, and improves **drift (~46%)**, while still missing the earliest part of slow drifts (`< ~2.5`) where the ramp overlaps normal `2 * sin(t/300) + N(0,1)` background.

## Project Structure

```text
anomaly/
├── detector/
│   ├── simulator.py      # Synthetic sensor data & fault injection
│   ├── features.py       # Strictly causal past-only feature extraction
│   ├── models.py         # ZScoreDetector, IsolationForestDetector, RuleBasedDetector
│   └── evaluate.py       # Per-fault metrics, multi-seed benchmark, failure analysis
├── backend/
│   └── app.py            # FastAPI server (/api/benchmark, /api/signal, static UI)
├── frontend/             # React + Vite interactive telemetry dashboard
├── tests/
│   └── test_detector.py  # Causality, calibration, and fault-detection tests
├── monitor.py            # CLI benchmark runner
└── requirements.txt
```

## Quickstart

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the CLI benchmark & tests
```bash
python monitor.py
python -m pytest -v
```

### 3. Build & run the Web Dashboard + API
```bash
cd frontend
npm install
npm run build
cd ..
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

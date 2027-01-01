import React, { useEffect, useState } from "react";
import TelemetryChart from "./components/TelemetryChart.jsx";

const DETECTORS = ["z-score", "Isolation Forest", "Rule-based checks"];
const FAULTS = ["spike", "drift", "stuck"];

const DETECTOR_ACCENT = {
  "z-score": "#38bdf8",
  "Isolation Forest": "#fb7185",
  "Rule-based checks": "#10b981",
};

const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;

export default function App() {
  const [targetFar, setTargetFar] = useState(0.01);
  const [numTestSeeds, setNumTestSeeds] = useState(10);
  const [inspectSeed, setInspectSeed] = useState(3);
  const [activeDetector, setActiveDetector] = useState("Rule-based checks");
  const [range, setRange] = useState({ start: 350, end: 1500 });

  const [benchmark, setBenchmark] = useState(null);
  const [signalData, setSignalData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    Promise.all([
      fetch(`/api/benchmark?train_seed=1&val_seed=2&num_test_seeds=${numTestSeeds}&target_far=${targetFar}`).then((r) => {
        if (!r.ok) throw new Error(`Benchmark HTTP ${r.status}`);
        return r.json();
      }),
      fetch(`/api/signal?train_seed=1&val_seed=2&test_seed=${inspectSeed}&target_far=${targetFar}`).then((r) => {
        if (!r.ok) throw new Error(`Signal HTTP ${r.status}`);
        return r.json();
      }),
    ])
      .then(([bm, sig]) => {
        if (!cancelled) {
          setBenchmark(bm);
          setSignalData(sig);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err.message);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [targetFar, numTestSeeds, inspectSeed]);

  return (
    <div className="container">
      <header className="header">
        <div>
          <div className="badge">Causal Sensor Telemetry • Online Monitor</div>
          <h1>Detector Fault Detection Benchmark</h1>
          <p className="subtitle">
            Comparing Z-Score, Isolation Forest, and Rule-Based Checks using strictly past &amp; current samples
          </p>
        </div>

        <div className="controls">
          <div className="control-group">
            <label>Validation Target FAR</label>
            <select value={targetFar} onChange={(e) => setTargetFar(Number(e.target.value))}>
              <option value={0.005}>0.5%</option>
              <option value={0.01}>1.0%</option>
              <option value={0.02}>2.0%</option>
              <option value={0.05}>5.0%</option>
            </select>
          </div>

          <div className="control-group">
            <label>Test Seeds</label>
            <select value={numTestSeeds} onChange={(e) => setNumTestSeeds(Number(e.target.value))}>
              <option value={5}>5 seeds (3–7)</option>
              <option value={10}>10 seeds (3–12)</option>
              <option value={15}>15 seeds (3–17)</option>
            </select>
          </div>

          <div className="control-group">
            <label>Inspect Seed</label>
            <select value={inspectSeed} onChange={(e) => setInspectSeed(Number(e.target.value))}>
              {Array.from({ length: numTestSeeds }, (_, i) => i + 3).map((s) => (
                <option key={s} value={s}>
                  Seed {s}
                </option>
              ))}
            </select>
          </div>
        </div>
      </header>

      <section className="steps-grid">
        <div className="step-card">
          <div className="step-num">Step 1 • Simulate</div>
          <h3>Noisy Sine + 3 Faults</h3>
          <p>6,000 samples of 50 + 2·sin(t/300) + N(0,1) with spike (+8), slow drift (0→+6), and stuck values.</p>
        </div>
        <div className="step-card">
          <div className="step-num">Step 2 • Causal Features</div>
          <h3>Past &amp; Current Only</h3>
          <p>Rolling 200-sample median baseline, 20-sample mean shift, rolling std, and consecutive-equal count.</p>
        </div>
        <div className="step-card">
          <div className="step-num">Step 3 • Calibration</div>
          <h3>Validation Quantile</h3>
          <p>Models fit on Seed 1 normal data; thresholds set on Seed 2 normal data to hit {pct(targetFar, 1)} FAR.</p>
        </div>
        <div className="step-card">
          <div className="step-num">Step 4 • Multi-Seed Test</div>
          <h3>{numTestSeeds} Independent Seeds</h3>
          <p>Evaluated across seeds 3–{2 + numTestSeeds} for overall &amp; per-fault precision, recall, FAR, and delay.</p>
        </div>
        <div className="step-card">
          <div className="step-num">Step 5 • Failures</div>
          <h3>Diagnose Blind Spots</h3>
          <p>Z-score is blind to stuck values; Isolation Forest struggles in 3D; rules miss early slow drift.</p>
        </div>
      </section>

      {error && (
        <div className="card" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>
          API Error: {error}. Make sure the FastAPI backend is running on port 8000.
        </div>
      )}

      {loading || !benchmark ? (
        <div className="card loading">Running causal simulation &amp; multi-seed evaluation...</div>
      ) : (
        <>
          <section className="summary-grid">
            {DETECTORS.map((name) => {
              const s = benchmark.summary[name];
              const accent = DETECTOR_ACCENT[name];
              return (
                <div
                  key={name}
                  className="card"
                  style={{
                    marginBottom: 0,
                    borderColor: activeDetector === name ? accent : "var(--border)",
                  }}
                >
                  <div className="card-title">
                    <span style={{ color: accent }}>{name}</span>
                    <span className="mono" style={{ fontSize: 11.5, color: "var(--muted)" }}>
                      thr = {s.threshold.toFixed(3)}
                    </span>
                  </div>

                  <div className="metric-row">
                    <div className="metric-box">
                      <div className="metric-label">Precision</div>
                      <div className="metric-val mono">{pct(s.precision_mean)}</div>
                      <div className="metric-sub mono">±{pct(s.precision_std)}</div>
                    </div>
                    <div className="metric-box">
                      <div className="metric-label">Recall</div>
                      <div className="metric-val mono">{pct(s.recall_mean)}</div>
                      <div className="metric-sub mono">±{pct(s.recall_std)}</div>
                    </div>
                    <div className="metric-box">
                      <div className="metric-label">False Alarm</div>
                      <div className="metric-val mono">{pct(s.false_alarm_rate_mean, 2)}</div>
                      <div className="metric-sub mono">±{pct(s.false_alarm_rate_std, 2)}</div>
                    </div>
                  </div>

                  <div style={{ marginTop: 10 }}>
                    {FAULTS.map((fk) => {
                      const f = s.by_fault[fk];
                      return (
                        <div key={fk} style={{ marginBottom: 8 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                            <span className={`fault-pill pill-${fk}`}>{fk}</span>
                            <span className="mono">
                              {pct(f.sample_recall_mean)} recall •{" "}
                              {f.mean_delay_samples !== null ? `${f.mean_delay_samples.toFixed(1)}s delay` : "missed"}
                            </span>
                          </div>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{
                                width: `${Math.min(100, f.sample_recall_mean * 100)}%`,
                                background: `var(--${fk})`,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </section>

          <section className="card">
            <div className="card-title">
              <span>Signal Explorer &amp; Anomaly Score (Test Seed {inspectSeed})</span>
              <div className="toolbar">
                {DETECTORS.map((name) => (
                  <button
                    key={name}
                    className={activeDetector === name ? "active" : ""}
                    onClick={() => setActiveDetector(name)}
                  >
                    {name}
                  </button>
                ))}
              </div>
            </div>

            <TelemetryChart
              signalData={signalData}
              activeDetector={activeDetector}
              range={range}
              onRangeChange={setRange}
            />
          </section>

          <section className="card">
            <div className="card-title">
              <span>Per-Fault-Type Breakdown (Averaged Across {numTestSeeds} Test Seeds)</span>
            </div>
            <div style={{ overflowX: "auto" }}>
              <table>
                <thead>
                  <tr>
                    <th>Detector</th>
                    <th>Fault Type</th>
                    <th>Sample Recall</th>
                    <th>Event Recall</th>
                    <th>Precision (vs Global FP)</th>
                    <th>False Alarm Rate</th>
                    <th>Mean Detection Delay</th>
                  </tr>
                </thead>
                <tbody className="mono">
                  {DETECTORS.map((name) => {
                    const s = benchmark.summary[name];
                    return FAULTS.map((fk, idx) => {
                      const f = s.by_fault[fk];
                      return (
                        <tr key={`${name}-${fk}`}>
                          <td style={{ fontFamily: "inherit", fontWeight: 600, color: DETECTOR_ACCENT[name] }}>
                            {idx === 0 ? name : ""}
                          </td>
                          <td>
                            <span className={`fault-pill pill-${fk}`}>{fk}</span>
                          </td>
                          <td>{pct(f.sample_recall_mean)} (±{pct(f.sample_recall_std)})</td>
                          <td>{pct(f.event_recall_mean, 0)}</td>
                          <td>{pct(f.precision_mean)} (±{pct(f.precision_std)})</td>
                          <td>{pct(s.false_alarm_rate_mean, 2)}</td>
                          <td>
                            {f.mean_delay_samples !== null
                              ? `${f.mean_delay_samples.toFixed(1)} samples`
                              : "n/a (missed)"}
                          </td>
                        </tr>
                      );
                    });
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="summary-grid">
            {DETECTORS.map((name) => (
              <div key={name} className="card" style={{ marginBottom: 0 }}>
                <div className="card-title" style={{ color: DETECTOR_ACCENT[name] }}>
                  Failure &amp; Behavior Analysis: {name}
                </div>
                {FAULTS.map((fk) => (
                  <div key={fk} className="failure-item">
                    <span className={`fault-pill pill-${fk}`} style={{ marginRight: 8 }}>
                      {fk}
                    </span>
                    <span style={{ color: "var(--muted)" }}>{benchmark.summary[name].failure_analysis[fk]}</span>
                  </div>
                ))}
              </div>
            ))}
          </section>
        </>
      )}
    </div>
  );
}

import React, { useMemo, useState } from "react";

const FAULT_COLORS = {
  spike: "rgba(245, 158, 11, 0.22)",
  drift: "rgba(168, 85, 247, 0.22)",
  stuck: "rgba(6, 182, 212, 0.22)",
};

const DETECTOR_COLORS = {
  "z-score": "#38bdf8",
  "Isolation Forest": "#fb7185",
  "Rule-based checks": "#10b981",
};

export default function TelemetryChart({ signalData, activeDetector, range, onRangeChange }) {
  const [hoverIdx, setHoverIdx] = useState(null);

  const { start, end } = range;
  const width = 1120;
  const sigHeight = 250;
  const scoreHeight = 150;
  const pad = { left: 52, right: 16, top: 14, bottom: 24 };
  const plotW = width - pad.left - pad.right;

  const sliceData = useMemo(() => {
    if (!signalData) return null;
    const xSlice = signalData.x.slice(start, end);
    const len = xSlice.length;
    const minVal = Math.min(...xSlice) - 1;
    const maxVal = Math.max(...xSlice) + 1;

    // Preserve spikes/extremes when downsampling large windows
    const maxBuckets = 900;
    const pts = [];
    if (len <= maxBuckets) {
      for (let i = 0; i < len; i++) {
        pts.push({ idx: start + i, val: xSlice[i] });
      }
    } else {
      const step = len / maxBuckets;
      for (let b = 0; b < maxBuckets; b++) {
        const bStart = Math.floor(b * step);
        const bEnd = Math.min(len, Math.floor((b + 1) * step));
        let lo = xSlice[bStart];
        let hi = xSlice[bStart];
        let loIdx = bStart;
        let hiIdx = bStart;
        for (let j = bStart + 1; j < bEnd; j++) {
          if (xSlice[j] < lo) {
            lo = xSlice[j];
            loIdx = j;
          }
          if (xSlice[j] > hi) {
            hi = xSlice[j];
            hiIdx = j;
          }
        }
        if (loIdx <= hiIdx) {
          pts.push({ idx: start + loIdx, val: lo });
          if (hiIdx !== loIdx) pts.push({ idx: start + hiIdx, val: hi });
        } else {
          pts.push({ idx: start + hiIdx, val: hi });
          pts.push({ idx: start + loIdx, val: lo });
        }
      }
    }

    const det = signalData.detectors[activeDetector];
    const scores = det.scores.slice(start, end);
    const sMax = Math.max(det.threshold * 1.35, ...scores);
    const sMin = Math.min(0, ...scores);

    const scorePts = [];
    if (len <= maxBuckets) {
      for (let i = 0; i < len; i++) {
        scorePts.push({ idx: start + i, val: scores[i] });
      }
    } else {
      const step = len / maxBuckets;
      for (let b = 0; b < maxBuckets; b++) {
        const bStart = Math.floor(b * step);
        const bEnd = Math.min(len, Math.floor((b + 1) * step));
        let hi = scores[bStart];
        let hiIdx = bStart;
        for (let j = bStart + 1; j < bEnd; j++) {
          if (scores[j] > hi) {
            hi = scores[j];
            hiIdx = j;
          }
        }
        scorePts.push({ idx: start + hiIdx, val: hi });
      }
    }

    const alerts = [];
    for (let i = start; i < end; i++) {
      if (det.predictions[i] === 1) {
        alerts.push(i);
      }
    }

    const visibleEvents = signalData.events.filter(
      (ev) => ev.end > start && ev.start < end
    );

    return {
      minVal,
      maxVal,
      pts,
      scorePts,
      sMin,
      sMax,
      threshold: det.threshold,
      alerts,
      visibleEvents,
    };
  }, [signalData, activeDetector, start, end]);

  if (!signalData || !sliceData) return null;

  const toX = (idx) =>
    pad.left + ((idx - start) / Math.max(1, end - start - 1)) * plotW;

  const toSigY = (v) =>
    pad.top +
    (1 - (v - sliceData.minVal) / Math.max(1e-6, sliceData.maxVal - sliceData.minVal)) *
      (sigHeight - pad.top - pad.bottom);

  const toScoreY = (v) =>
    10 +
    (1 - (v - sliceData.sMin) / Math.max(1e-6, sliceData.sMax - sliceData.sMin)) *
      (scoreHeight - 32);

  const sigPath = sliceData.pts
    .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.idx).toFixed(1)},${toSigY(p.val).toFixed(1)}`)
    .join(" ");

  const scorePath = sliceData.scorePts
    .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.idx).toFixed(1)},${toScoreY(p.val).toFixed(1)}`)
    .join(" ");

  const handleMouseMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const ratio = (relX - pad.left) / plotW;
    if (ratio < 0 || ratio > 1) {
      setHoverIdx(null);
      return;
    }
    const idx = Math.round(start + ratio * (end - start - 1));
    setHoverIdx(Math.max(start, Math.min(end - 1, idx)));
  };

  const thrY = toScoreY(sliceData.threshold);
  const detColor = DETECTOR_COLORS[activeDetector] || "#38bdf8";

  return (
    <div>
      <div className="toolbar" style={{ marginBottom: 12, justifyContent: "space-between" }}>
        <div className="toolbar">
          <button
            className={start === 0 && end === signalData.n ? "active" : ""}
            onClick={() => onRangeChange({ start: 0, end: signalData.n })}
          >
            Full Signal (0–{signalData.n})
          </button>
          <button
            className={start === 350 && end === 1500 ? "active" : ""}
            onClick={() => onRangeChange({ start: 350, end: 1500 })}
          >
            1st Cycle: Spike + Drift + Stuck (350–1500)
          </button>
          <button
            className={start === 1700 && end === 2900 ? "active" : ""}
            onClick={() => onRangeChange({ start: 1700, end: 2900 })}
          >
            2nd Cycle (1700–2900)
          </button>
        </div>

        <div className="legend">
          <span className="legend-item">
            <span className="dot" style={{ background: "var(--spike)" }} /> Spike (+8, 5s)
          </span>
          <span className="legend-item">
            <span className="dot" style={{ background: "var(--drift)" }} /> Drift (0→+6, 120s)
          </span>
          <span className="legend-item">
            <span className="dot" style={{ background: "var(--stuck)" }} /> Stuck (frozen, 80s)
          </span>
          <span className="legend-item">
            <span className="dot" style={{ background: "#ef4444" }} /> Predicted Alert
          </span>
        </div>
      </div>

      <div style={{ position: "relative" }}>
        <svg
          viewBox={`0 0 ${width} ${sigHeight}`}
          style={{ width: "100%", height: "auto", display: "block", background: "#090d16", borderRadius: 8, border: "1px solid #1e293b" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {sliceData.visibleEvents.map((ev, i) => {
            const x1 = toX(Math.max(start, ev.start));
            const x2 = toX(Math.min(end - 1, ev.end));
            return (
              <rect
                key={i}
                x={x1}
                y={pad.top}
                width={Math.max(2, x2 - x1)}
                height={sigHeight - pad.top - pad.bottom}
                fill={FAULT_COLORS[ev.kind]}
              />
            );
          })}

          {[0, 0.25, 0.5, 0.75, 1].map((frac, i) => {
            const val = sliceData.minVal + frac * (sliceData.maxVal - sliceData.minVal);
            const y = toSigY(val);
            return (
              <g key={i}>
                <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
                <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#64748b" fontSize="10" className="mono">
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}

          <path d={sigPath} fill="none" stroke="#cbd5e1" strokeWidth="1.35" />

          {sliceData.alerts.map((idx) => (
            <circle
              key={idx}
              cx={toX(idx)}
              cy={toSigY(signalData.x[idx])}
              r={end - start <= 1500 ? 3 : 2}
              fill="#ef4444"
              opacity="0.85"
            />
          ))}

          {hoverIdx !== null && (
            <line
              x1={toX(hoverIdx)}
              x2={toX(hoverIdx)}
              y1={pad.top}
              y2={sigHeight - pad.bottom}
              stroke="#94a3b8"
              strokeDasharray="4 2"
            />
          )}

          <text x={pad.left} y={sigHeight - 6} fill="#64748b" fontSize="10" className="mono">
            t = {start}
          </text>
          <text x={width - pad.right} y={sigHeight - 6} textAnchor="end" fill="#64748b" fontSize="10" className="mono">
            t = {end - 1}
          </text>
        </svg>

        <svg
          viewBox={`0 0 ${width} ${scoreHeight}`}
          style={{ width: "100%", height: "auto", display: "block", marginTop: 8, background: "#090d16", borderRadius: 8, border: "1px solid #1e293b" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          <line
            x1={pad.left}
            x2={width - pad.right}
            y1={thrY}
            y2={thrY}
            stroke="#ef4444"
            strokeDasharray="5 4"
            strokeWidth="1.5"
          />
          <text x={pad.left + 6} y={Math.max(14, thrY - 5)} fill="#ef4444" fontSize="10.5" className="mono">
            Threshold = {sliceData.threshold}
          </text>
          <path d={scorePath} fill="none" stroke={detColor} strokeWidth="1.4" />

          {hoverIdx !== null && (
            <line
              x1={toX(hoverIdx)}
              x2={toX(hoverIdx)}
              y1={8}
              y2={scoreHeight - 16}
              stroke="#94a3b8"
              strokeDasharray="4 2"
            />
          )}
          <text x={pad.left - 8} y={scoreHeight / 2} textAnchor="end" fill="#64748b" fontSize="10">
            Score
          </text>
        </svg>

        {hoverIdx !== null && (
          <div
            className="mono"
            style={{
              marginTop: 8,
              padding: "8px 12px",
              background: "#090d16",
              border: "1px solid #1e293b",
              borderRadius: 8,
              fontSize: 12,
              display: "flex",
              flexWrap: "wrap",
              gap: 18,
            }}
          >
            <span>t = <strong>{hoverIdx}</strong></span>
            <span>x(t) = <strong>{signalData.x[hoverIdx].toFixed(3)}</strong></span>
            <span>
              Ground Truth:{" "}
              <strong style={{ color: signalData.y[hoverIdx] ? "#f59e0b" : "#10b981" }}>
                {signalData.y[hoverIdx] ? signalData.kind[hoverIdx].toUpperCase() : "NORMAL"}
              </strong>
            </span>
            <span>
              {activeDetector} Score:{" "}
              <strong>{signalData.detectors[activeDetector].scores[hoverIdx].toFixed(3)}</strong>{" "}
              ({signalData.detectors[activeDetector].predictions[hoverIdx] ? "ALERT" : "ok"})
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

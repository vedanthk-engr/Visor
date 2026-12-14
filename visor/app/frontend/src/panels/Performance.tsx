// Panel 7 — performance: planning latency histogram, perception time, control-loop jitter, telemetry delay, UI fps.
import { useEffect, useRef, useState } from "react";
import { store, useStore } from "../store";

function hist(vals: number[], bins: number, lo: number, hi: number) {
  const h = new Array(bins).fill(0);
  for (const v of vals) h[Math.min(bins - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * bins)))]++;
  return h;
}
const pct = (a: number[], p: number) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN);

function useFps() {
  const [fps, setFps] = useState(0);
  const n = useRef(0);
  useEffect(() => {
    let raf = 0, t0 = performance.now();
    const loop = () => { n.current++; const t = performance.now(); if (t - t0 > 1000) { setFps((1000 * n.current) / (t - t0)); n.current = 0; t0 = t; } raf = requestAnimationFrame(loop); };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  return fps;
}

export default function Performance() {
  useStore(500);
  const fps = useFps();
  const lat = (store.series["decision"]?.msgs || []).map((d) => d.latency_ms).filter((x) => x > 0);
  const perc = (store.series["perception"]?.msgs || []).map((d) => d.latency_ms).filter((x) => x > 0);
  const js = store.series["joint_state"]?.msgs || [];
  const dts: number[] = [];
  for (let k = Math.max(1, js.length - 400); k < js.length; k++) { const a = js[k].wall, b = js[k - 1].wall; if (a && b) dts.push(1000 * (a - b)); }
  const hi = Math.max(50, pct(lat, 0.99) * 1.1 || 50);
  const h = hist(lat, 24, 0, hi);
  const hm = Math.max(1, ...h);
  const delay = store.wsLatency.map((x) => 1000 * x);
  const simHz = js.length > 2 ? (js.length - 1) / Math.max(1e-3, js[js.length - 1].t - js[0].t) : 0;
  return (
    <div className="perf">
      <div className="kpis">
        <div><b>{mean(lat).toFixed(0)}</b><span>plan mean ms</span></div>
        <div><b>{pct(lat, 0.95).toFixed(0)}</b><span>plan p95 ms</span></div>
        <div><b>{perc.length ? mean(perc).toFixed(0) : "–"}</b><span>perception ms</span></div>
        <div><b>{dts.length ? pct(dts.map((d) => Math.abs(d - pct(dts, 0.5))), 0.95).toFixed(1) : "–"}</b><span>loop jitter p95 ms</span></div>
        <div><b>{simHz.toFixed(0)}</b><span>joint msgs / sim s</span></div>
        <div><b>{delay.length ? pct(delay, 0.5).toFixed(0) : "–"}</b><span>telemetry delay ms</span></div>
        <div><b>{fps.toFixed(0)}</b><span>UI fps</span></div>
      </div>
      <div className="histo" title="planning latency histogram">
        {h.map((v, k) => <i key={k} style={{ height: `${(100 * v) / hm}%` }} title={`${((k * hi) / 24).toFixed(0)}–${(((k + 1) * hi) / 24).toFixed(0)} ms: ${v}`} />)}
      </div>
      <div className="axis"><span>0</span><span>planning latency (ms)</span><span>{hi.toFixed(0)}</span></div>
    </div>
  );
}

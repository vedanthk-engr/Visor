// Panel 5 — joint telemetry: command vs actual, velocity, servo load/current, temperature, voltage, with limits.
import { JOINT_LIMITS, JOINT_NAMES, store, useStore } from "../store";
import Plot from "./Plot";

const WINDOW_S = 20;

export default function Joints() {
  useStore(100);
  const j = store.selectedJoint;
  const all = store.upTo("joint_state");
  const tEnd = all.length ? all[all.length - 1].t : 0;
  let i0 = all.length - 1;
  while (i0 > 0 && all[i0 - 1].t > tEnd - WINDOW_S) i0--;
  const win = all.slice(Math.max(0, i0));
  const t = win.map((m) => m.t);
  const col = (k: string, idx = j, scale = 1) => win.map((m) => (m[k]?.[idx] ?? NaN) * scale);
  const last = win[win.length - 1];
  const lim = JOINT_LIMITS[j], margin = (3 * Math.PI) / 180;
  return (
    <div className="joints">
      <div className="joint-tabs">
        {JOINT_NAMES.map((n, k) => (
          <button key={n} className={k === j ? "on" : ""} onClick={() => { store.selectedJoint = k; store.bump(); }}>{n}</button>
        ))}
      </div>
      {win.length ? (
        <div className="joint-grid">
          <Plot data={[t, col("q_cmd"), col("q")]} title="position (rad)"
            series={[{ label: "command", color: "#ffb020", dash: [4, 3] }, { label: "actual", color: "#4dd2ff" }]}
            hlines={[{ y: lim[0], color: "#ff4d4d" }, { y: lim[1], color: "#ff4d4d" }, { y: lim[0] + margin, color: "#ff4d4d55" }, { y: lim[1] - margin, color: "#ff4d4d55" }]} />
          <Plot data={[t, col("qd")]} title="velocity (rad/s)" series={[{ label: "qd", color: "#3ddc6a" }]}
            hlines={[{ y: 1.5, color: "#ff4d4d" }, { y: -1.5, color: "#ff4d4d" }]} />
          <Plot data={[t, col("load"), col("current")]} title="load (frac) / current (A)"
            series={[{ label: "load", color: "#c77dff" }, { label: "current", color: "#ff8a00" }]}
            hlines={[{ y: 0.85, color: "#ff4d4d" }, { y: -0.85, color: "#ff4d4d" }]} />
          <Plot data={[t, col("temperature"), col("voltage")]} title="temperature (°C) / voltage (V)"
            series={[{ label: "temp", color: "#ff4d4d" }, { label: "voltage", color: "#9aa4ff" }]}
            hlines={[{ y: 60, color: "#ff4d4d" }]} />
        </div>
      ) : <div className="empty">no joint telemetry yet</div>}
      {last && (
        <div className="joint-now">
          {JOINT_NAMES.map((n, k) => (
            <span key={n} className={k === j ? "on" : ""}>
              {n.split("_").map((s) => s[0]).join("")}: {last.q[k]?.toFixed(3)} <small>{last.temperature?.[k]?.toFixed(0)}°C {(100 * Math.abs(last.load?.[k] ?? 0)).toFixed(0)}%</small>
            </span>
          ))}
          <span>{(win.length / Math.max(1e-3, t[t.length - 1] - t[0])).toFixed(0)} Hz</span>
        </div>
      )}
    </div>
  );
}

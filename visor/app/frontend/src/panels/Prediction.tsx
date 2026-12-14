// Panel 4 — prediction vs reality: +8-step prediction error per decision, conformal surprise threshold, markers.
import { CUBE_COLORS, MARKER_COLORS, store, useStore } from "../store";
import Plot from "./Plot";

export default function Prediction() {
  useStore(150);
  const outs = store.upTo("outcome");
  const marks = store.upTo("marker").filter((m) => m.kind === "surprise" || m.kind === "stall");
  const last = outs[outs.length - 1];
  const thr = last?.threshold_m ?? 0;
  const t = outs.map((o) => o.t), err = outs.map((o) => 1000 * o.prediction_error_m), th = outs.map((o) => 1000 * o.threshold_m);
  const ratio = thr > 0 && last ? last.prediction_error_m / thr : 0;
  return (
    <div className="pred">
      <div className="meter">
        <span>surprise</span>
        <div className="meter-bar"><div style={{ width: `${Math.min(100, 50 * ratio)}%`, background: ratio > 1 ? "#ff4dd2" : "#3ddc6a" }} /><i style={{ left: "50%" }} /></div>
        <span>{last ? `${(1000 * last.prediction_error_m).toFixed(1)} / ${(1000 * thr).toFixed(1)} mm` : "–"}</span>
        {last?.surprise && <b className="flag">SURPRISE → replan</b>}
      </div>
      {outs.length ? (
        <Plot height={130} data={[t, err, th]} series={[{ label: "pred. error (mm)", color: "#4dd2ff" }, { label: "threshold", color: "#ff4dd2", dash: [5, 4] }]}
          vlines={marks.map((m) => ({ x: m.t, color: MARKER_COLORS[m.kind] }))} />
      ) : <div className="empty">no world-model predictions (scripted mode or no decisions yet)</div>}
      {last && (
        <table className="mini">
          <thead><tr><th>cube</th><th>predicted (+8)</th><th>actual</th><th>err mm</th></tr></thead>
          <tbody>{last.actual_cubes.map((a: number[], i: number) => {
            const p = last.predicted_cubes[i] || [0, 0, 0];
            return <tr key={i}><td style={{ color: CUBE_COLORS[i] }}>#{i}</td><td>{p.map((v: number) => v.toFixed(3)).join(", ")}</td>
              <td>{a.map((v) => v.toFixed(3)).join(", ")}</td><td>{(1000 * Math.hypot(p[0] - a[0], p[1] - a[1], p[2] - a[2])).toFixed(1)}</td></tr>;
          })}</tbody>
        </table>
      )}
    </div>
  );
}

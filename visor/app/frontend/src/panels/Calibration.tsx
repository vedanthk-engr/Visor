// Panel 8 — calibration: run each hw_calibrate sub-command (on the Mock rig from the app), show residuals + pass/fail.
import { useState } from "react";
import { store, useStore } from "../store";

const STEPS = [
  { name: "intrinsics", what: "ChArUco board → camera matrix + distortion" },
  { name: "table", what: "ArUco markers → table plane / camera extrinsics" },
  { name: "base", what: "wrist marker wiggle → base pose in table frame" },
  { name: "joints", what: "joint zero offsets / signs vs twin" },
  { name: "colors", what: "cube / bin colour model under current light" },
  { name: "wiggle", what: "full episode-start wiggle calibration check" },
];

export default function Calibration() {
  useStore(300);
  const [busy, setBusy] = useState<string | null>(null);
  const [res, setRes] = useState<Record<string, any>>({});
  const run = async (name: string) => {
    setBusy(name);
    try {
      const r = await fetch(`/api/calibrate/${name}`, { method: "POST" });
      const j = await r.json();
      setRes((p) => ({ ...p, [name]: j }));
    } finally { setBusy(null); }
  };
  const fromBus = Object.fromEntries(store.calib.map((m) => [m.name, m]));
  return (
    <div className="calib">
      <p className="hint">From the app these run against the <b>Mock rig</b>; on the real arm use <code>scripts/hw_calibrate.py &lt;step&gt; --real</code> (results appear here too).</p>
      <table className="mini">
        <thead><tr><th>step</th><th></th><th>result</th><th>residuals</th></tr></thead>
        <tbody>{STEPS.map((s) => {
          const r = res[s.name] || fromBus[s.name];
          return (
            <tr key={s.name}>
              <td title={s.what}><b>{s.name}</b><br /><small>{s.what}</small></td>
              <td><button disabled={!!busy} onClick={() => run(s.name)}>{busy === s.name ? "running…" : "run"}</button></td>
              <td>{r ? <span className={r.ok ? "ok" : "bad"}>{r.ok ? "PASS" : "FAIL"}</span> : "–"}{r?.error && <small className="bad"> {r.error}</small>}</td>
              <td><small>{r ? Object.entries(r.residuals || {}).map(([k, v]) => `${k}=${typeof v === "number" ? (v as number).toFixed(3) : v}`).join("  ") : ""}</small></td>
            </tr>
          );
        })}</tbody>
      </table>
    </div>
  );
}

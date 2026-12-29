/** Pre-flight in the app: the same checks as scripts/preflight.py (cameras, camera moved, servos, calibration age,
 *  models vs freeze, safety devices, disk), green / amber / red, each failure with its fix. Runs on the rig this window
 *  is connected to; with the simulation, on a Mock rig. */
import { CheckCircle2, CircleAlert, CircleX, Play, RotateCcw } from "lucide-react";
import { useState } from "react";
import { useUi } from "../core/store";
import { Badge, Empty, Panel } from "../design/ui";
import { useApi } from "./api";

interface Check { id: string; name: string; level: "pass" | "warn" | "fail"; value: string; fix: string }
interface Result { verdict: "pass" | "warn" | "fail" | "none" | "error"; checks: Check[]; mode?: string; backend?: string; at?: string; seconds?: number; injected?: string | null; error?: string }

const FAULTS: [string, string][] = [["camera_unplugged", "Overhead camera unplugged"], ["wrist_unplugged", "Wrist camera unplugged"], ["stale_calibration", "Calibration 3 days old"],
  ["wrong_checkpoint", "Other mode's models in the folder"], ["hot_servo", "Servo at 66 °C"]];
const VERDICT: Record<string, [string, "ok" | "warn" | "danger" | "info"]> = {
  pass: ["READY", "ok"], warn: ["READY, with warnings", "warn"], fail: ["NOT READY", "danger"], none: ["Not run yet", "info"], error: ["Could not run", "danger"],
};
const Icon = ({ l }: { l: Check["level"] }) => l === "pass" ? <CheckCircle2 className="ok" /> : l === "warn" ? <CircleAlert className="warn" /> : <CircleX className="danger" />;

export default function Preflight() {
  const mode = useUi((x) => x.status.camera_mode), st = useUi((x) => x.status.station), src = useUi((x) => x.status.source), { data: last, reload } = useApi<Result>("/api/preflight");
  const [res, setRes] = useState<Result | null>(null), [busy, setBusy] = useState(false), [inject, setInject] = useState("");
  const r = res ?? last;
  const run = async () => {
    setBusy(true);
    try {
      const x = await fetch("/api/preflight/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode, inject: inject || undefined }) }).then((q) => q.json());
      setRes(x); if (!inject) reload();
    } catch (e) { setRes({ verdict: "error", checks: [], error: String(e) }); } finally { setBusy(false); }
  };
  const [vt, tone] = VERDICT[r?.verdict ?? "none"] ?? VERDICT.none;
  const bad = (r?.checks ?? []).filter((c) => c.level !== "pass");
  return (
    <div className="preflight" data-testid="preflight">
      <Panel title="Pre-flight" sub="before every run: cameras, servos, calibration, models, safety devices, disk" pad
        actions={<div className="row gap">
          <select className="field" aria-label="Rehearse a fault" value={inject} onChange={(e) => setInject(e.target.value)}>
            <option value="">No fault (the real check)</option>{FAULTS.map(([k, l]) => <option key={k} value={k}>Rehearse: {l}</option>)}
          </select>
          <button className="btn primary" onClick={run} disabled={busy || (!!st && st.phase !== "placing")} data-testid="pf-run">{busy ? <RotateCcw className="spin" /> : <Play />}{busy ? "Checking…" : st && !inject ? (src === "real" ? "Check the real arm" : "Check the rehearsal rig") : "Run on the Mock rig"}</button>
        </div>}>
        <div className={`pf-verdict ${tone}`} data-testid="pf-verdict" data-verdict={r?.verdict ?? "none"}>
          <b>{vt}</b>
          <span>{r?.verdict === "none" ? "Press the button. With the real arm connected it checks the real arm; nothing moves." :
            r?.error ? r.error : <>{r?.backend === "real" ? "Real rig" : "Mock rig"} · {r?.mode} · {r?.at ?? "just now"}{r?.seconds != null && <> · {r.seconds} s</>}{r?.injected && <> · <Badge tone="warn">rehearsed fault: {r.injected.replaceAll("_", " ")}</Badge></>}</>}</span>
          {bad.length > 0 && <span className="t2">{bad.length} to look at</span>}
        </div>
        {!r?.checks?.length ? <Empty title="No checks to show yet" /> : <div className="pf-list" role="list">
          {[...r.checks].sort((a, b) => ({ fail: 0, warn: 1, pass: 2 }[a.level] - { fail: 0, warn: 1, pass: 2 }[b.level])).map((c) => (
            <div key={c.id} className={`pf-row ${c.level}`} role="listitem" data-check={c.id} data-level={c.level}>
              <Icon l={c.level} /><b>{c.name}</b><span className="num t2">{c.value}</span>
              {c.fix && <p className="fix"><span>Fix:</span> {c.fix}</p>}
            </div>
          ))}
        </div>}
      </Panel>
    </div>
  );
}

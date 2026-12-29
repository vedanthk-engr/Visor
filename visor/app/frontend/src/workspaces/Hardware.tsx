import { Check, Circle, LoaderCircle, X } from "lucide-react";
import { useState } from "react";
import { command, live, MODE_NAME, modeLock, setCameraMode, useUi } from "../core/store";
import { JOINTS } from "../core/types";
import { Badge, Empty, fmt, Live, LiveBar, loadTone, Panel } from "../design/ui";
import { ArmTools } from "../shell/Arm";
import { Devices } from "../shell/Devices";
import { Split } from "../shell/Split";
import { useApi } from "./api";

const GATES = [
  { name: "Connect", what: "Choose Real arm at the top. The arm is limp and the live picture tells you where the cubes and bins may lie." },
  { name: "Slow", what: "Press Start and confirm. The arm moves at 30 % speed. Use it for the first run after anything was changed." },
  { name: "Medium and full", what: "Chosen in the start dialog. Every command still goes through the safety layer." },
  { name: "Trials", what: "Judge page: new session, place, start, confirm the score." },
];
const show = (v: unknown): string => typeof v === "number" ? fmt(v, Math.abs(v) < 1 ? 4 : 2) : Array.isArray(v) ? (v.length > 6 ? `${v.length} values` : v.map(show).join(", ")) : typeof v === "object" && v ? Object.entries(v).slice(0, 4).map(([k, x]) => `${k} ${show(x)}`).join(", ") : String(v);

export default function Hardware() {
  const { data: h, reload } = useApi<any>("/api/hardware"), s = useUi((x) => x.status);
  const { data: wz } = useApi<{ steps: { id: string; name: string; what: string; real: string; motion: boolean; wrist?: boolean }[] }>("/api/wizard");
  const [busy, setBusy] = useState(""), [res, setRes] = useState<Record<string, any>>({}), [at, setAt] = useState(0);
  const run = async (id: string) => {
    setBusy(id);
    try { const r = await fetch(`/api/wizard/${id}`, { method: "POST" }).then((x) => x.json()); setRes((p) => ({ ...p, [id]: r })); }
    catch (e) { setRes((p) => ({ ...p, [id]: { ok: false, error: String(e) } })); }
    setBusy(""); reload();
  };
  const mode = s.camera_mode ?? "overhead_wrist", two = mode === "overhead_wrist", steps = (wz?.steps ?? []).filter((x) => two || !x.wrist), dead = two && !!s.wrist_unplugged, lock = modeLock(s);
  const real = h?.calib?.["unlock.json"]?.data ?? h?.calib?.["slow_unlock.json"]?.data, unlock = real ?? h?.calib?.["mock/unlock.json"]?.data;
  return (
    <Split id="hardware" sizes={[58, 42]}>
      <Split id="hw-l" dir="col" sizes={[66, 34]}>
        <Panel title="Bring-up wizard" sub={`step ${Math.min(at + 1, steps.length)} of ${steps.length} · practice on the Mock rig; the tools for the real arm are on the right`}
          actions={<span className="num t3">{steps.filter((x) => res[x.id]?.ok).length} passed</span>}>
          <ol className="steps wizard" data-testid="wizard">{steps.map((x, i) => { const r = res[x.id], open = i === at; return (
            <li key={x.id} className={open ? "open" : ""} aria-current={open ? "step" : undefined}>
              <span className={`st ${r ? (r.ok ? "ok" : "danger") : ""}`}>{busy === x.id ? <LoaderCircle className="spin" /> : r ? (r.ok ? <Check /> : <X />) : <Circle />}</span>
              <div><h3><button className="linkish" onClick={() => setAt(i)}>{i + 1}. {x.name}</button>{x.motion && <Badge tone="warn">moves the arm</Badge>}</h3>
                {open && <><p className="t2">{x.what}</p><code className="cmd">{x.real}</code></>}
                {r && (open || !r.ok) && <dl className="kv resid">{r.error ? <div><dt className="danger">{r.error}</dt><dd /></div> : Object.entries(r.residuals ?? {}).filter(([, v]) => typeof v !== "object").map(([k, v]) => <div key={k}><dt>{k.replaceAll("_", " ")}</dt><dd className="num">{show(v)}</dd></div>)}</dl>}
                {r && open && r.fixes?.length ? <ul className="fixes">{r.fixes.map((f: string) => <li key={f} className="t2">{f}</li>)}</ul> : null}</div>
              {open ? <div className="wzbtns"><button className={`btn ${r?.ok ? "" : "primary"}`} disabled={!!busy} onClick={() => run(x.id)}>{busy === x.id ? "Running" : r ? "Run again" : "Run on Mock"}</button>
                <button className={`btn ${r?.ok ? "primary" : ""}`} disabled={!!busy || i === steps.length - 1} onClick={() => setAt(i + 1)} data-testid="wizard-next">{r?.ok ? "Next" : "Skip"}</button></div> : <span />}
            </li>); })}</ol>
        </Panel>
        <Panel title="Servos" sub={s.source === "arm" ? (s.arm?.demo ? "emulated servo bus, no hardware" : "read live from the servos of the real arm") : s.source === "mock" ? "Mock rig: synthesised bus readings with hidden offsets and noise" : "twin values; the Mock rig and the real arm report bus readings"}>
          <table className="tbl"><thead><tr><th className="r">ID</th><th>Joint</th><th className="r">Position</th><th className="r">Load</th><th></th><th className="r">Current</th><th className="r">Voltage</th><th className="r">Temp.</th></tr></thead>
            <tbody>{JOINTS.map((j, i) => <tr key={j}><td className="r">{i + 1}</td><td>{j}</td><td className="r"><Live get={() => fmt(live.value(`q.${i}`) * 57.2958, 1)} unit="°" /></td><td className="r"><Live get={() => fmt(live.value(`load.${i}`) * 100, 0)} unit="%" /></td><td style={{ width: 90 }}><LiveBar get={() => live.value(`load.${i}`)} lo={-1} hi={1} center tone={loadTone} /></td>
              <td className="r"><Live get={() => fmt(live.value(`current.${i}`), 2)} unit="A" /></td><td className="r"><Live get={() => fmt(live.value(`voltage.${i}`), 1)} unit="V" /></td><td className="r"><Live get={() => fmt(live.value(`temperature.${i}`), 0)} unit="°C" /></td></tr>)}</tbody></table>
        </Panel>
      </Split>
      <Split id="hw-r" dir="col" sizes={[46, 22, 32]}>
        <Panel title="Arm and cameras" sub="recognised automatically; choose yourself if something is wrong" pad><Devices /><h3 className="h">{`Used in ${MODE_NAME[mode]}`}</h3><div className="stack" data-testid="hw-cameras">
          <dl className="kv">{(s.cameras ?? []).map((c) => { const need = c.camera === "overhead" || two, out = c.camera === "wrist" && s.wrist_unplugged; return (
            <div key={c.camera}><dt>{c.camera === "wrist" ? "Wrist" : "Overhead"}: {c.name}</dt><dd>{s.source === "arm" ? (s.live_cameras?.[c.camera]?.real ? <Badge tone="ok">live</Badge> : <span title={s.live_cameras?.[c.camera]?.error}><Badge tone="warn">virtual</Badge></span>) : !need ? <Badge>not needed</Badge> : out ? <Badge tone="danger">no pictures</Badge> : <Badge tone="ok">ready</Badge>}</dd></div>); })}</dl>
          {dead ? <div className="warnbox" role="alert"><p>An episode with both cameras does not start while the wrist camera is silent.</p><button className="btn primary sm" disabled={!!lock} onClick={() => setCameraMode("overhead_only")}>Use Overhead only</button></div>
            : <p className="t2">The real programs check the wrist stream before the arm may move, and offer Overhead only if it is not healthy.</p>}
          {!s.external && <button className="btn sm" onClick={() => command("wrist_plug", { value: !!s.wrist_unplugged })}>{s.wrist_unplugged ? "Plug the simulated wrist camera in" : "Unplug the simulated wrist camera"}</button>}
        </div></Panel>
        <Panel title="Getting to full speed" sub="everything from this window" pad><div className="stack">
          {GATES.map((g, i) => <div key={g.name} className="gate"><Badge tone={i === 0 ? "info" : undefined}>{i + 1}</Badge><div><h3>{g.name}</h3><p className="t2">{g.what}</p></div></div>)}
          <dl className="kv"><div><dt>Clean slow episodes so far{unlock && !real ? " (Mock rig)" : ""}</dt><dd className="num">{unlock?.clean_slow_episodes ?? 0} / 3</dd></div><div><dt>Port in use</dt><dd className="num">{s.engine?.port ?? "–"}</dd></div></dl>
        </div></Panel>
        <Panel title="Tools for the real arm" sub="calibration and checks"><div className="pad-x"><ArmTools /></div><h3 className="h pad-x">Saved calibration</h3>{h && Object.keys(h.calib).length ? <div className="files">{Object.entries<any>(h.calib).map(([k, v]) => <details key={k}><summary><span className="num">{k}</span><span className="t3">{new Date(v.mtime * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}</span></summary>
          <dl className="kv">{Object.entries(v.data ?? {}).slice(0, 14).map(([a, b]) => <div key={a}><dt>{a.replaceAll("_", " ")}</dt><dd className="num clip" title={show(b)}>{show(b)}</dd></div>)}</dl></details>)}</div> : <Empty title="No calibration files">Run the steps on the left.</Empty>}</Panel>
      </Split>
    </Split>
  );
}

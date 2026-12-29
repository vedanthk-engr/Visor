/** Everything around the arm that is not a run: which engine is behind the window, the placing buttons, today's numbers, the tools. */
import { AlertTriangle, LoaderCircle, Plug, SunMedium, Wrench } from "lucide-react";
import { useEffect, useState } from "react";
import { command, engineTo, go, openTool, useUi } from "../core/store";
import type { EngineKind } from "../core/types";
import { Badge, Switch, Tip } from "../design/ui";

export const ENGINES: Record<EngineKind, [string, string]> = {
  sim: ["Simulation", "The simulated twin. Nothing physical is connected."],
  mock: ["Rehearsal", "The program of the real arm on a simulated rig: practise starts, stops and trials. Nothing physical moves."],
  real: ["Real arm", "The SO-101 and its cameras. The arm stays limp until you press Start and confirm."],
};

export function EngineSwitch() {
  const s = useUi((x) => x.status), up = useUi((x) => x.link.main), e = s.engine;
  if (!e) return null;
  const busy = !!s.station && !["placing", "checking"].includes(s.station.phase) || !!s.station?.trial;
  return (
    <Tip text={busy ? "Finish the run or leave the trials first" : ENGINES[e.kind][1]}>
      <div className="modesw" data-testid="engine" data-kind={e.kind}>
        <div className="seg" role="radiogroup" aria-label="What Mission Control is connected to">
          {(Object.keys(ENGINES) as EngineKind[]).map((k) => <button key={k} role="radio" aria-checked={k === e.kind} disabled={!up || (busy && k !== e.kind)} onClick={() => k !== e.kind && engineTo(k)} data-testid={`engine-${k}`}>{ENGINES[k][0]}</button>)}
        </div>
      </div>
    </Tip>
  );
}

/** Why the simulation runs instead of the arm, and the way back; or: please wait. */
export function EngineBanner() {
  const e = useUi((x) => x.status.engine), sw = useUi((x) => x.switching);
  if (sw) return <div className="fallback" role="status" data-testid="switching"><LoaderCircle size={16} className="spin" /><span><b>{sw}</b></span></div>;
  if (!e?.note) return null;
  return (
    <div className="fallback" role="alert" data-testid="engine-note">
      <AlertTriangle size={16} /><span>{e.note}</span><span className="grow" />
      <button className="btn sm" onClick={() => go("hardware")} data-testid="choose-devices">Choose port and cameras</button>
      <button className="btn primary sm" onClick={() => engineTo("real")}><Plug />Connect the real arm</button>
    </div>
  );
}

/** Above the live picture while the objects are being placed. */
export function PlacingButtons() {
  const s = useUi((x) => x.status), t = s.station, real = s.source === "real";
  if (!t || t.phase !== "placing") return null;
  return (
    <span className="row gap" data-testid="placing-buttons">
      <Tip text="Switch this on when another table top or another lamp is there on purpose. The arm is as careful as before, but the table is no longer compared with the calibration picture: look for forgotten objects yourself."><span><Switch on={t.loose} label="Changed table or light" onChange={(v) => command("surface", { value: v })} /></span></Tip>
      {real && <Tip text={`Press once after the light has changed, when cubes are not found. Do it on the wooden table.${t.light ? ` Last time: ${t.light}` : ""}`}><button className="btn sm" onClick={() => command("fit_light")}><SunMedium />Fit to the light</button></Tip>}
    </span>
  );
}

export function StationToday() {
  const t = useUi((x) => x.status.station)!, p = t.preflight;
  return (
    <dl className="kv" data-testid="today">
      <div><dt>Free runs today</dt><dd className="num">{t.tally.success} of {t.tally.runs} complete</dd></div>
      <div><dt>Cubes sorted</dt><dd className="num">{t.tally.cubes} of {3 * t.tally.runs}</dd></div>
      <div><dt>Clean slow runs</dt><dd className="num">{t.clean} of {t.need}</dd></div>
      <div><dt>Pre-flight</dt><dd>{!p ? "–" : <button className="linkish" onClick={() => go("preflight")}><Badge tone={p.verdict === "pass" ? "ok" : p.verdict === "warn" ? "warn" : "danger"}>{p.verdict === "pass" ? "ready" : `${p.bad.length} to look at`}</Badge></button>}</dd></div>
    </dl>
  );
}

/** Calibration and checks on the real arm: a console window of their own, then back here. */
export function ArmTools() {
  const [d, set] = useState<{ tools: { id: string; name: string; what: string }[]; available: boolean } | null>(null), [ask, setAsk] = useState("");
  useEffect(() => { fetch("/api/tools").then((r) => r.json()).then(set).catch(() => {}); }, []);
  if (!d) return null;
  return (
    <div className="stack" data-testid="arm-tools">
      <p className="t2">{d.available ? "Mission Control lets the arm go, opens the tool in a black window and connects again when you are finished there. Not needed before normal runs." : "Start VISOR with Start_VISOR.bat to open these from here."}</p>
      {d.tools.map((t) => <div key={t.id} className="gate"><Wrench size={16} /><div><h3>{t.name}</h3><p className="t2">{t.what}</p>
        {ask === t.id ? <span className="row gap"><button className="btn primary sm" onClick={() => { setAsk(""); openTool(t.id, t.name); }}>Open it now</button><button className="btn sm" onClick={() => setAsk("")}>Cancel</button></span>
          : <button className="btn sm" disabled={!d.available} onClick={() => setAsk(t.id)} data-testid={`tool-${t.id}`}>Open</button>}</div></div>)}
    </div>
  );
}

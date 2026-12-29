import { type ReactNode, useState } from "react";
import { toast } from "../core/notify";
import { ACCENTS, command, go, MODE_NAME, modeLock, type Prefs, PREFS0, setCameraMode, useUi } from "../core/store";
import type { CameraMode } from "../core/types";
import { Badge, Empty, Panel, Seg } from "../design/ui";
import { Split } from "../shell/Split";
import { useApi } from "./api";

const Row = ({ name, what, children }: { name: string; what: string; children: ReactNode }) => (
  <div className="setrow"><div><b>{name}</b><p className="t2">{what}</p></div><div className="ctl">{children}</div></div>
);

export default function Settings() {
  const { prefs, pref, set, status: s } = useUi(), { data: A, error } = useApi<any>("/api/about"), [sure, setSure] = useState(false);
  const p = <K extends keyof Prefs>(k: K) => (v: Prefs[K]) => pref({ [k]: v } as Partial<Prefs>);
  const video = (v: Prefs["video"]) => { pref({ video: v }); command("display", v === "full" ? { fps: 30, quality: 80 } : { fps: 15, quality: 60 }); };
  const reset = () => {
    Object.keys(localStorage).filter((k) => k.startsWith("react-resizable-panels")).forEach((k) => localStorage.removeItem(k));
    toast.success("Panel sizes are back to their defaults");
    setSure(false);
    set({ layout: useUi.getState().layout + 1 });
  };
  return (
    <Split id="settings" sizes={[56, 44]}>
      <Panel title="Settings" sub="kept in this browser" pad>
        <Row name="Camera mode at start" what="Used when this window connects and nothing is running. The control in the command bar changes it at any time between episodes.">
          <Seg<Prefs["camera"]> label="Camera mode at start" value={prefs.camera} onChange={(v) => { pref({ camera: v }); if (v !== "keep" && !modeLock(s)) setCameraMode(v); }}
            options={[{ value: "keep", label: "As configured" }, { value: "overhead_wrist", label: MODE_NAME.overhead_wrist }, { value: "overhead_only", label: MODE_NAME.overhead_only }]} /></Row>
        <Row name="3-D quality" what="Adaptive lowers the resolution when the display rate drops.">
          <Seg<Prefs["quality"]> label="3-D quality" value={prefs.quality} onChange={p("quality")} options={[{ value: "adaptive", label: "Adaptive" }, { value: "high", label: "High" }, { value: "low", label: "Low" }]} /></Row>
        <Row name="Camera pictures" what="Rate and compression of the pictures sent to this window. The robot's own pictures do not change.">
          <Seg<Prefs["video"]> label="Camera pictures" value={prefs.video} onChange={video} options={[{ value: "full", label: "30 per second" }, { value: "light", label: "15 per second, smaller" }]} /></Row>
        <Row name="Numbers" what="How often live values are rewritten.">
          <Seg<Prefs["rate"]> label="Numbers" value={prefs.rate} onChange={p("rate")} options={[{ value: 5, label: "5 Hz" }, { value: 15, label: "15 Hz" }, { value: 30, label: "30 Hz" }]} /></Row>
        <Row name="Angles" what="Joint angles in the inspector, the twin and the telemetry workspace. Lengths are always in millimetres.">
          <Seg<Prefs["angle"]> label="Angles" value={prefs.angle} onChange={p("angle")} options={[{ value: "deg", label: "Degrees" }, { value: "rad", label: "Radians" }]} /></Row>
        <Row name="Accent" what="Colour of controls and selections. Cubes and status colours stay as they are.">
          <div className="accents" role="radiogroup" aria-label="Accent">{Object.entries(ACCENTS).map(([k, [l, c]]) => <button key={k} role="radio" aria-checked={prefs.accent === k} aria-label={l} title={l} style={{ background: c }} onClick={() => pref({ accent: k as Prefs["accent"] })} />)}</div></Row>
        <Row name="Projector" what="Text size of Judge Mode for a screen read from a few metres away. The Theatre has its own size buttons.">
          <Seg<Prefs["text"]> label="Projector text size" value={prefs.text} onChange={p("text")} options={[{ value: 1, label: "Normal" }, { value: 1.25, label: "125 %" }, { value: 1.5, label: "150 %" }]} /></Row>
        <Row name="Contrast" what="High contrast uses a black background and brighter text and lines, for a washed-out projector.">
          <Seg<Prefs["contrast"]> label="Contrast" value={prefs.contrast} onChange={p("contrast")} options={[{ value: "normal", label: "Normal" }, { value: "high", label: "High" }]} /></Row>
        <Row name="Layout" what="Panels can be resized by dragging the gaps between them.">
          {sure ? <><button className="btn sm" onClick={reset}>Reset all panel sizes</button><button className="btn ghost sm" onClick={() => setSure(false)}>Cancel</button></> : <button className="btn sm" onClick={() => setSure(true)}>Reset layout</button>}</Row>
        <Row name="Everything" what="Puts every setting on this page back.">
          <button className="btn sm" onClick={() => { pref(PREFS0); video("full"); }}>Restore defaults</button><button className="btn sm" onClick={() => set({ welcome: true })}>Show the welcome sheet</button></Row>
      </Panel>
      <Split id="settings-r" dir="col" sizes={[46, 54]}>
        <Panel title="Cameras" sub="as the robot uses them">
          <table className="tbl"><thead><tr><th>Camera</th><th>Device</th><th className="r">Capture</th><th className="r">Used at</th><th>Exposure</th><th>Now</th></tr></thead><tbody>{(s.cameras ?? []).map((c) => (
            <tr key={c.camera}><td>{c.camera === "wrist" ? "Wrist" : "Overhead"}</td><td className="wrap">{c.name}{!s.external && <span className="t3"> (simulated)</span>}</td><td className="r">{c.capture.join(" × ")}, {c.fps} fps</td><td className="r">{c.w} × {c.h}</td>
              <td>{c.exposure_locked == null ? <Badge>unknown</Badge> : c.exposure_locked ? <Badge tone="ok">locked</Badge> : <Badge tone="warn">automatic</Badge>}</td><td>{c.active ? <Badge tone="info">in use</Badge> : <Badge>off</Badge>}</td></tr>))}</tbody></table>
          <p className="t2 hint">Resolution, lens and USB index are part of <code>config.yaml</code> and <code>calib/cameras.yaml</code>, because the models were trained for them.</p>
          <button className="btn sm" onClick={() => go("hardware")}>Choose the COM port and the cameras</button>
        </Panel>
        <Panel title="About this system" pad>{error ? <Empty title="System information is not available">Error {error}. Check that the runtime is running.</Empty> : !A ? <Empty title="Loading" /> : (
          <div className="stack">
            <dl className="kv">{([["Version", A.version], ["Git commit", A.commit], ["Python", A.python], ["MuJoCo", A.mujoco], ["ONNX Runtime", A.onnxruntime], ["PyTorch", A.torch], ["Processor threads", A.cpus], ["Serial ports found", A.serial_ports?.length ? A.serial_ports.join(", ") : "none: no arm connected"]] as [string, string][]).map(([k, v]) => <div key={k}><dt>{k}</dt><dd className="num">{v ?? "–"}</dd></div>)}</dl>
            <table className="tbl"><thead><tr><th>Camera mode</th><th>Models</th><th>Inputs</th><th>Made</th></tr></thead><tbody>{Object.entries(s.packs ?? {}).map(([m, k]) => (
              <tr key={m}><td>{MODE_NAME[m as CameraMode]}</td><td className="num">{k.error ? <Badge tone="danger">missing</Badge> : k.name}</td><td className="wrap">{k.error ?? k.inputs?.join(", ")}</td><td className="num">{k.created}</td></tr>))}</tbody></table>
          </div>)}</Panel>
      </Split>
    </Split>
  );
}

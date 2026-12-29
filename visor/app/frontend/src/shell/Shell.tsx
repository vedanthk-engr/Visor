/** App frame: workspace rail, command bar, status bar, command palette, shortcut sheet and the inspector. */
import { Command } from "cmdk";
import { Hand, Activity, AlertTriangle, Database, FlaskConical, ClipboardCheck, Clapperboard, Gavel, BarChart3, Camera, Box, BrainCircuit, CircleStop, Cpu, Eye, Gauge, History, Keyboard, ListTree, Pause, Play, Presentation, Radio, Search, ShieldCheck, Settings as Cog, SidebarClose, SidebarOpen, Square, StepForward, X, Zap } from "lucide-react";
import { confirmZone, useGuard, useGuardPoll } from "../core/guard";
import { lazy, type ReactNode, Suspense, useEffect, useState } from "react";
import { Toaster } from "sonner";
import { command, FLAG_INFO, go, isBusy, live, MODE_NAME, modeLock, setCameraMode, start, useUi, type Workspace } from "../core/store";
import type { CameraMode } from "../core/types";
import { Badge, fmt, Live, Tip } from "../design/ui";
import { EngineBanner, EngineSwitch } from "./Arm";
import { ArmDialog, Inbell, Notifications, useTrap, Welcome } from "./Dialogs";
import { Inspector } from "./Inspector";
import { RunState } from "./RunState";
import { CONDITIONS, MODES } from "./labels";

export const WORKSPACES: { id: Workspace; label: string; icon: typeof Box; hot: string; about: string }[] = [
  { id: "operate", label: "Operate", icon: Gauge, hot: "1", about: "Run episodes and watch the decision being made" },
  { id: "twin", label: "Twin", icon: Box, hot: "2", about: "Full-screen 3-D with physics overlays" },
  { id: "planner", label: "Planner", icon: ListTree, hot: "3", about: "Every candidate, its imagined future and its score" },
  { id: "model", label: "World model", icon: BrainCircuit, hot: "4", about: "Prediction against reality" },
  { id: "telemetry", label: "Telemetry", icon: Activity, hot: "5", about: "Joints, servos and signals" },
  { id: "perception", label: "Perception", icon: Eye, hot: "6", about: "What the cameras see and what the robot believes" },
  { id: "safety", label: "Safety", icon: ShieldCheck, hot: "7", about: "Rules, limits and recent refusals" },
  { id: "hardware", label: "Hardware", icon: Cpu, hot: "8", about: "SO-101 connection, calibration and gating" },
  { id: "preflight", label: "Pre-flight", icon: ClipboardCheck, hot: "/", about: "Before every run: cameras, servos, calibration, models, safety devices" },
  { id: "whatif", label: "What-If", icon: FlaskConical, hot: "\\", about: "Fork one decision: run the chosen action and its rivals from the same moment" },
  { id: "realdata", label: "Real data", icon: Database, hot: "]", about: "Recorded arm data, fine-tunes, the freeze and the arm runs" },
  { id: "replay", label: "Replay", icon: History, hot: "9", about: "Scrub, compare and export recorded runs" },
  { id: "results", label: "Results", icon: BarChart3, hot: "0", about: "Every version and both camera modes, measured side by side" },
  { id: "present", label: "Present", icon: Presentation, hot: "`", about: "The scrolling story for judges" },
  { id: "judge", label: "Judge", icon: Gavel, hot: "-", about: "Finale trials: placement guide, scoring and the live scoreboard" },
  { id: "theatre", label: "Theatre", icon: Clapperboard, hot: "=", about: "Audience display for a projector: imagined futures, narration, big numbers" },
];
export const DISTURB: [string, string][] = [["push_mid_grasp", "Push the cube during a grasp"], ["knock_carry", "Knock the carried cube away"], ["bin_moved", "Move a bin"], ["cube_on_rim", "Cube starts on a bin rim"],
  ["cubes_touching", "Two cubes start touching"], ["wrong_bin", "Cube starts in a wrong bin"], ["lighting_change", "Dim the lights"], ["occlusion", "Pass a hand over the table"]];
export const LIVE_DISTURB = DISTURB.filter(([k]) => !["cube_on_rim", "cubes_touching"].includes(k));

const STATE: Record<string, { text: string; tone?: "ok" | "warn" | "danger" | "info" }> = {
  booting: { text: "Starting up", tone: "info" }, idle: { text: "Ready" }, starting: { text: "Setting the scene", tone: "info" }, running: { text: "Running", tone: "ok" },
  paused: { text: "Paused", tone: "warn" }, done: { text: "Finished" }, stopped: { text: "Stopped" }, error: { text: "Error", tone: "danger" }, estop: { text: "E-stopped", tone: "danger" },
};

/** Segmented camera mode control with the model set it uses; locked while an episode runs. */
export function ModeSwitch() {
  const s = useUi((x) => x.status), up = useUi((x) => x.link.main), lock = modeLock(s), mode = s.camera_mode;
  if (!mode) return null;
  const pack = s.packs?.[mode];
  return (
    <Tip text={lock || "Which cameras the robot uses, with the models trained for them (M)"}>
      <div className="modesw" data-testid="camera-mode" data-mode={mode} aria-disabled={!!lock}>
        <div className="seg" role="radiogroup" aria-label="Camera mode" onKeyDown={(e) => { if (!lock && /^Arrow/.test(e.key)) { e.preventDefault(); setCameraMode(mode === "overhead_wrist" ? "overhead_only" : "overhead_wrist"); } }}>
          {(Object.keys(MODE_NAME) as CameraMode[]).map((m) => (
            <button key={m} role="radio" aria-checked={m === mode} tabIndex={m === mode ? 0 : -1} disabled={!up || (!!lock && m !== mode)} onClick={() => setCameraMode(m)} data-testid={`mode-${m}`}>{MODE_NAME[m]}</button>
          ))}
        </div>
        <span className={`pack num ${pack?.error ? "danger" : ""}`}>{pack?.error ? "no models" : pack?.name ?? "–"}</span>
      </div>
    </Tip>
  );
}

/** Shown when the wrist camera was lost, until the operator switches back or dismisses it. */
/** The arm is being held by the safety guard: why, and what the operator has to do. */
function HoldBanner() {
  const g = useGuard((s) => s.g), h = g.holding ?? [];
  if (!h.length) return null;
  const zone = h.includes("zone"), busy = g.zone?.state === "intrusion", left = Math.max(0, (g.zone_picture?.clear_s ?? 1) - (g.zone?.clear_for ?? 0));
  return (
    <div className="hold" role="alert" data-testid="hold">
      <Hand size={20} /><span><b>The arm is holding.</b> {!zone ? "A joint met more resistance than expected. It goes on when the load is gone." : busy ? "Something is in the workspace. Take it out to continue." : g.can_resume ? "The workspace looks clear. Check it yourself, then confirm." : `The workspace looks clear. Confirm in ${left.toFixed(1)} s.`}</span>
      <span className="grow" />
      {zone && <button className="btn primary" disabled={!g.can_resume} onClick={confirmZone} data-testid="hold-confirm">Workspace is clear <kbd>C</kbd></button>}
    </div>
  );
}

/** Watching the physical arm: what is real, what is not, and what the operator can do about the link. */
function ArmBanner() {
  const s = useUi((x) => x.status), a = s.arm;
  if (s.source !== "arm" || !a) return null;
  return (
    <div className={`fallback armlink ${a.ok ? "" : "lost"}`} role={a.ok ? "status" : "alert"} data-testid="arm-banner" data-ok={a.ok}>
      {a.ok ? <Radio size={16} /> : <AlertTriangle size={16} />}
      <span>{!a.ok ? <><b>No signal from the arm.</b> {a.error} The twin shows the last pose; it reconnects by itself.</>
        : <><b>{a.demo ? "Demo arm: no hardware is connected." : "The twin follows the real arm."}</b> The cubes in the twin are virtual{Object.values(s.live_cameras ?? {}).some((c) => c?.real) ? ", the camera pictures are real" : " and so are the camera pictures"}, and the app cannot move the arm. {a.warning || (a.torque ? "Torque is on, so the joints are stiff." : "Torque is off: move the arm by hand and the model replans from its pose.")}</>}</span>
      <span className="grow" /><span className="num t2">{a.port} · {fmt(a.hz, 0)}<em> Hz</em></span>
    </div>
  );
}

function FallbackBanner() {
  const s = useUi((x) => x.status), [seen, setSeen] = useState("");
  const f = s.fallback, key = f ? `${f.run_id}${f.reason}` : "";
  if (!f || seen === key) return null;
  return (
    <div className="fallback" role="alert" data-testid="fallback">
      <AlertTriangle size={16} /><span><b>The wrist camera {f.reason === "frozen" ? "froze" : f.reason === "stale" ? "stopped sending pictures" : "dropped out"}.</b> VISOR switched to the overhead camera and its own models{f.age_ms ? <> after <span className="num">{fmt(f.age_ms, 0)}<em>ms</em></span></> : null} and kept working.</span>
      <span className="grow" />
      <button className="btn sm" disabled={!!modeLock(s)} title={modeLock(s)} onClick={() => setCameraMode("overhead_wrist")}>Back to Overhead + Wrist</button>
      <button className="btn ghost icon sm" aria-label="Dismiss" onClick={() => setSeen(key)}><X /></button>
    </div>
  );
}

/** The arm is worked from here: what to do now, Start and Stop. */
function StationBar() {
  const s = useUi((x) => x.status), up = useUi((x) => x.link.main), t = s.station!, placing = t.phase === "placing", moving = ["countdown", "running", "parking"].includes(t.phase), u = t.trial;
  return (
    <span className="ext station" data-testid="station" data-phase={t.phase} data-ready={t.ready}>
      {placing ? <button className="btn primary big" onClick={start} disabled={!up || !t.ready} data-testid="start"><Play />{u ? `Start trial ${u.trial_id}` : "Start the arm"}</button>
        : !moving ? null : <button className="btn big" onClick={() => command("stop")} disabled={!up} data-testid="stop"><Square />Stop</button>}
      <b className={placing ? (t.ready ? "ok" : "warn") : ""}>{placing ? (t.ready ? "Ready" : `Not ready: ${t.hint || "measuring"}`) : t.phase === "countdown" ? `Hands off! ${t.left ?? 0}` : t.phase === "parking" ? "Folding down" : t.phase === "checking" ? `One moment: ${t.hint}` : t.phase === "scoring" ? "Confirm the score" : "Sorting"}</b>
      {u && <button className="btn sm" onClick={() => go("judge")} data-testid="trial-chip">Trial {u.done + 1} of {u.total}</button>}
    </span>
  );
}

function CommandBar() {
  const { status: s, form, set, link } = useUi();
  const f = (p: Partial<typeof form>) => set({ form: { ...form, ...p } });
  const busy = s.state === "running" || s.state === "paused" || s.state === "starting";
  const st = link.main ? STATE[s.state] ?? { text: s.state } : { text: "Reconnecting", tone: "warn" as const };
  return (
    <div className="cmdbar" role="toolbar" aria-label="Run controls">
      <RunState />
      <EngineSwitch />
      <ModeSwitch />
      {s.station ? <StationBar /> : s.external ? <span className="ext"><Badge tone="info">{s.source === "real" ? "Real arm" : "Mock rig"}</Badge><span className="t2">Run by the robot program. You can watch and stop it here.</span></span> : <>
      {!s.engine && <select className="field" aria-label="Source" value={form.source} onChange={(e) => f({ source: e.target.value })}>
        <option value="sim">Twin</option><option value="mock">Mock rig</option><option value="arm">Real arm (watch)</option>
      </select>}
      <select className="field" aria-label="Scenario" value={form.condition} onChange={(e) => f({ condition: e.target.value })}>
        {CONDITIONS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
      </select>
      <input className="field num seed" aria-label="Scene seed" placeholder="Seed" inputMode="numeric" value={form.seed} onChange={(e) => f({ seed: e.target.value.replace(/\D/g, "") })} />
      <select className="field" aria-label="Controller" value={form.mode} onChange={(e) => f({ mode: e.target.value })}>
        {MODES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
      </select>
      <select className="field wide-only" aria-label="Disturbance at start" value={form.disturb} onChange={(e) => f({ disturb: e.target.value })}>
        <option value="">No disturbance</option>{DISTURB.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
      </select>
      <button className="btn primary" onClick={start} disabled={!link.main || s.state === "booting"} data-testid="start"><Play />{busy ? "Restart" : "Start"}</button>
      <div className="grp">
        {s.state === "paused"
          ? <Tip text="Resume (Space)"><button className="btn icon" aria-label="Resume" onClick={() => command("resume")} data-testid="pause"><Play /></button></Tip>
          : <Tip text="Pause (Space)"><button className="btn icon" aria-label="Pause" disabled={s.state !== "running"} onClick={() => command("pause")} data-testid="pause"><Pause /></button></Tip>}
        <Tip text="Run one decision, then pause (.)"><button className="btn icon" aria-label="Step one decision" disabled={s.state !== "paused"} onClick={() => command("step")}><StepForward /></button></Tip>
        <Tip text="Stop the episode"><button className="btn icon" aria-label="Stop" disabled={!busy} onClick={() => command("stop")} data-testid="stop"><Square /></button></Tip>
      </div>
      <select className="field num speed" aria-label="Simulation speed" value={s.speed} onChange={(e) => command("speed", { value: +e.target.value })}>
        {[0.25, 0.5, 1, 2, 4].map((v) => <option key={v} value={v}>{v}×</option>)}
      </select>
      </>}
      <div className="state" role="status" aria-live="polite">
        <Badge tone={st.tone}><span className={`dot ${st.tone ?? ""}`} />{st.text}</Badge>
        <span className="t3 msg">{s.seed != null && busy ? `${CONDITIONS.find(([k]) => k === s.condition)?.[1] ?? s.condition} · ${s.seed}` : s.message}</span>
      </div>
      <button className="estop" onClick={() => command("estop")} data-testid="estop" aria-keyshortcuts="Shift+Space"><CircleStop />E-STOP</button>
    </div>
  );
}

/** Health of one camera: rate, lost pictures, delay, exposure lock. */
function CameraChip({ id, want, fps, lost, delay, locked, live: on }: { id: string; want: number; fps: number; lost: number; delay?: number; locked?: boolean; live: boolean }) {
  const tone = fps >= 0.8 * want ? "ok" : fps > 0 ? "warn" : on ? "danger" : "", name = id === "wrist" ? "Wrist" : "Overhead";
  return (
    <Tip text={`${name} camera: ${fps} of ${want} pictures per second, ${lost} lost since the start${delay != null ? `, ${fmt(delay, 0)} ms from exposure to screen` : ""}${locked === false ? ". Exposure is automatic: lock it with scripts/hw_cameras.py" : ". Exposure is locked."}`}>
      <span className="camchip" data-testid={`cam-${id}`} tabIndex={0}><span className={`dot ${tone}`} /><Camera size={13} /><i>{name}</i><span className="num">{fmt(fps, 0)}<em>fps</em></span>{lost > 0 && <span className="num t3">{lost}<em>lost</em></span>}{delay != null && <span className="num t3">{fmt(delay, 0)}<em>ms</em></span>}</span>
    </Tip>
  );
}

function StatusBar() {
  const { status: s, perf: p, fps, link, replayRun, ws } = useUi();
  const cam = p.camera_fps ?? {};
  return (
    <footer className="statusbar">
      {s.camera_mode && <span><Badge tone={s.fallback ? "warn" : "info"}>{MODE_NAME[s.camera_mode]}{s.fallback ? " (fallback)" : ""}</Badge></span>}
      <span><i>Source</i>{ws === "replay" && replayRun ? "Replay" : s.source === "arm" ? (s.arm?.demo ? "Demo arm, virtual cubes" : "Real arm, virtual cubes") : s.source === "real" ? "Real arm" : s.source === "mock" ? "Mock rig" : "Twin"}</span>
      <span><i>Sim time</i><Live get={() => { const t = live.latest?.t ?? NaN; return fmt(t > 1e6 ? NaN : t, 1); }} unit="s" /></span>
      <span title="Simulated time divided by wall-clock time"><i>Real-time factor</i><Live get={() => fmt(live.value("rtf"), 2)} /></span>
      <span><i>Display</i><span className="num">{fps}<em>fps</em></span></span>
      {(s.cameras ?? []).filter((c) => c.active).map((c) => <CameraChip key={c.camera} id={c.camera} want={c.fps} fps={cam[c.camera] ?? 0} lost={p.camera_dropped?.[c.camera] ?? 0} delay={p.camera_delay_ms?.[c.camera]} locked={c.exposure_locked} live={isBusy(s)} />)}
      <span><i>Decision</i><span className="num">{p.latency_mean ?? "–"}<em>ms mean</em> {p.latency_p95 ?? "–"}<em>ms p95</em></span></span>
      <span className="end wide-only">{Object.entries(p.procs ?? {}).map(([k, v]) => <span key={k}><span className={`dot ${v ? "ok" : "danger"}`} />{k}</span>)}</span>
      <span><span className={`dot ${link.main ? "ok" : "danger"}`} />{link.main ? "Connected" : "Offline"}</span>
    </footer>
  );
}

function Palette() {
  const { palette, set, flag, flags } = useUi();
  if (!palette) return null;
  const run = (f: () => void) => () => { set({ palette: false }); f(); };
  const Item = ({ children, on, k }: { children: ReactNode; on: () => void; k?: string }) => <Command.Item onSelect={run(on)}>{children}{k && <kbd>{k}</kbd>}</Command.Item>;
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) set({ palette: false }); }}>
      <Command className="dialog palette" label="Command palette" loop>
        <div className="q"><Search size={15} /><Command.Input autoFocus placeholder="Search workspaces, actions and overlays" /></div>
        <Command.List>
          <Command.Empty>No command matches.</Command.Empty>
          <Command.Group heading="Run">
            <Item on={start} k="Ctrl Enter">Start an episode</Item>
            <Item on={() => command("pause")} k="Space">Pause</Item>
            <Item on={() => command("resume")} k="Space">Resume</Item>
            <Item on={() => command("stop")}>Stop</Item>
            <Item on={() => command("estop")} k="Shift Space">Emergency stop</Item>
            <Item on={() => setCameraMode("overhead_wrist")}>Use both cameras</Item>
            <Item on={() => setCameraMode("overhead_only")}>Use the overhead camera only</Item>
            <Item on={() => command("wrist_fault", { kind: "drop" })}>Unplug the wrist camera (demo)</Item>
            <Item on={() => command("wrist_fault", { kind: "freeze" })}>Freeze the wrist camera (demo)</Item>
            <Item on={() => command("autoplay", { value: true })}>Keep running new scenes</Item>
            <Item on={() => command("autoplay", { value: false })}>Stop after this scene</Item>
          </Command.Group>
          <Command.Group heading="Disturb the scene">{LIVE_DISTURB.map(([k, l]) => <Item key={k} on={() => command("disturb", { kind: k })}>{l}</Item>)}</Command.Group>
          <Command.Group heading="Go to">{WORKSPACES.map((w) => <Item key={w.id} on={() => go(w.id)} k={w.hot}>{w.label}</Item>)}<Item on={() => go("settings")} k=";">Settings and system information</Item><Item on={() => set({ inbox: true })}>Notifications</Item><Item on={() => set({ welcome: true })}>Welcome sheet</Item><Item on={() => go("styleguide")}>Style guide</Item></Command.Group>
          <Command.Group heading="Show in the twin">{FLAG_INFO.map((f) => <Item key={f.key} on={() => flag(f.key)} k={f.hot}>{flags[f.key] ? "Hide" : "Show"} {f.label.toLowerCase()}</Item>)}</Command.Group>
        </Command.List>
      </Command>
    </div>
  );
}

function Help() {
  const { help, set } = useUi(), trap = useTrap(help);
  if (!help) return null;
  const Row = ({ k, children }: { k: string; children: ReactNode }) => <div><span>{k.split(" ").map((x) => <kbd key={x}>{x}</kbd>)}</span>{children}</div>;
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) set({ help: false }); }}>
      <div className="dialog help" role="dialog" aria-label="Keyboard shortcuts" ref={trap}>
        <button className="btn sm rewelcome" onClick={() => set({ help: false, welcome: true })}>What is VISOR?</button>
        <section><h3>Run</h3><Row k="Ctrl Enter">Start or restart</Row><Row k="Space">Pause or resume</Row><Row k=".">One decision</Row><Row k="Shift Space">E-STOP</Row><Row k="M">Switch the camera mode (between episodes)</Row></section>
        <section><h3>Navigate</h3><Row k="Ctrl K">Command palette</Row><Row k="[">Toggle the inspector</Row><Row k=";">Settings</Row>{WORKSPACES.map((w) => <Row key={w.id} k={w.hot}>{w.label}</Row>)}</section>
        <section><h3>3-D twin</h3>{FLAG_INFO.map((f) => <Row key={f.key} k={f.hot}>{f.label}</Row>)}</section>
      </div>
    </div>
  );
}

function useShortcuts() {
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const ui = useUi.getState(), t = e.target as HTMLElement;
      if (e.key === " " && e.shiftKey) { e.preventDefault(); command("estop"); return; }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); ui.set({ palette: !ui.palette, help: false }); return; }
      if (e.key === "Escape") { ui.set({ palette: false, help: false, welcome: false, inbox: false, armDialog: false }); return; }
      if (e.key === " " && ui.status.station && ["countdown", "running", "parking"].includes(ui.status.station.phase)) { e.preventDefault(); command("estop"); return; }     // like in the terminal
      if (ui.welcome || ui.inbox || ui.armDialog) return;
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); start(); return; }
      if (ui.palette || e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(t.tagName)) return;
      if (e.key === " ") {
        if (t.tagName === "BUTTON" || ui.ws === "replay") return;
        e.preventDefault();
        command(ui.status.state === "paused" ? "resume" : "pause");
        return;
      }
      if (e.key.toLowerCase() === "c" && useGuard.getState().g.holding?.includes("zone")) { confirmZone(); return; }
      if (e.key === "?") { ui.set({ help: !ui.help }); return; }
      if (e.key === ".") { command("step"); return; }
      if (e.key.toLowerCase() === "m" && !e.repeat) { const c = ui.status.camera_mode; if (c) setCameraMode(c === "overhead_wrist" ? "overhead_only" : "overhead_wrist"); return; }
      if (e.key === "[") { ui.set({ inspector: !ui.inspector }); return; }
      if (e.key === ";") { go("settings"); return; }
      const w = WORKSPACES.find((x) => x.hot === e.key);
      if (w) { go(w.id); return; }
      const f = FLAG_INFO.find((x) => x.hot === e.key.toUpperCase());
      if (f && !e.repeat) ui.flag(f.key);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);
}

const VIEWS: Record<Workspace, React.LazyExoticComponent<() => ReactNode>> = {
  judge: lazy(() => import("../workspaces/Judge")), theatre: lazy(() => import("../workspaces/Theatre")), preflight: lazy(() => import("../workspaces/Preflight")), whatif: lazy(() => import("../workspaces/WhatIf")), realdata: lazy(() => import("../workspaces/RealData")), operate: lazy(() => import("../workspaces/Operate")), twin: lazy(() => import("../workspaces/Twin")),
  planner: lazy(() => import("../workspaces/Planner")), model: lazy(() => import("../workspaces/Model")),
  telemetry: lazy(() => import("../workspaces/Telemetry")), perception: lazy(() => import("../workspaces/Perception")),
  safety: lazy(() => import("../workspaces/Safety")), hardware: lazy(() => import("../workspaces/Hardware")),
  replay: lazy(() => import("../workspaces/Replay")), results: lazy(() => import("../workspaces/Results")),
  present: lazy(() => import("../workspaces/Present")), settings: lazy(() => import("../workspaces/Settings")), styleguide: lazy(() => import("../workspaces/Styleguide")),
};

export function App() {
  const { ws, inspector, set, link, everUp, prefs, layout, switching } = useUi();
  useShortcuts();
  useGuardPoll();
  const View = VIEWS[ws] ?? VIEWS.operate, bare = ws === "present" || ws === "theatre", solo = ws === "theatre" && /[?&]solo=1/.test(location.hash);
  return (
    <div className={`app ${bare ? "bare" : ""} ${solo ? "solo" : ""}`}>
      <nav className="rail" aria-label="Workspaces">
        <button className="mark" onClick={() => go("present")} aria-label="VISOR, open the story"><svg viewBox="0 0 24 24" width="22" height="22" aria-hidden><path d="M2.5 6.5 12 20.5 21.5 6.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" /><circle cx="12" cy="8.2" r="2.6" fill="var(--accent)" /></svg></button>
        {WORKSPACES.map((w) => (
          <button key={w.id} className="nav" aria-current={ws === w.id ? "page" : undefined} onClick={() => go(w.id)} title={`${w.about} (${w.hot})`} data-ws={w.id}><w.icon /><span>{w.label}</span></button>
        ))}
        <span className="grow" />
        <Inbell />
        <button className="nav" aria-current={ws === "settings" ? "page" : undefined} onClick={() => go("settings")} title="Settings and system information (;)" data-ws="settings"><Cog /><span>Settings</span></button>
        <button className="nav" onClick={() => set({ help: true })} title="Keyboard shortcuts (?)"><Keyboard /><span>Keys</span></button>
      </nav>
      <header className="topbar">
        <CommandBar />
        <Tip text="Command palette (Ctrl K)"><button className="btn ghost icon" aria-label="Command palette" onClick={() => set({ palette: true })}><Zap /></button></Tip>
        <Tip text="Inspector ([)"><button className="btn ghost icon" aria-label="Toggle inspector" aria-pressed={inspector} onClick={() => set({ inspector: !inspector })}>{inspector ? <SidebarClose /> : <SidebarOpen />}</button></Tip>
      </header>
      <main key={`${ws}${prefs.angle}${layout}`}>
        {!link.main && switching ? null : everUp && !link.main && <div className="offline" role="alert">Connection to the runtime lost. Values are frozen; reconnecting.</div>}
        {ws !== "present" && <HoldBanner />}
        {!bare && <EngineBanner />}
        {!bare && <ArmBanner />}
        {!bare && <FallbackBanner />}
        <Suspense fallback={<div className="empty">Loading</div>}><View /></Suspense>
      </main>
      {inspector && !bare && <Inspector />}
      <StatusBar />
      <Palette />
      <Help />
      <Notifications />
      <ArmDialog />
      {!bare && <Welcome />}
      <Toaster theme="dark" position={bare ? "top-center" : "bottom-right"} offset={40} toastOptions={{ style: { background: "var(--raised)", border: "1px solid var(--line-strong)", color: "var(--text)", font: "13px var(--ui)" } }} />
    </div>
  );
}

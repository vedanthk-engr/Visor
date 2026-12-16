/** App frame: workspace rail, command bar, status bar, command palette, shortcut sheet and the inspector. */
import { Command } from "cmdk";
import { Activity, BarChart3, Box, BrainCircuit, CircleStop, Cpu, Eye, Gauge, History, Keyboard, ListTree, Pause, Play, Presentation, Search, ShieldCheck, SidebarClose, SidebarOpen, Square, StepForward, Zap } from "lucide-react";
import { lazy, type ReactNode, Suspense, useEffect } from "react";
import { Toaster } from "sonner";
import { command, FLAG_INFO, go, live, start, useUi, type Workspace } from "../core/store";
import { Badge, fmt, Live, Tip } from "../design/ui";
import { Inspector } from "./Inspector";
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
  { id: "replay", label: "Replay", icon: History, hot: "9", about: "Scrub, compare and export recorded runs" },
  { id: "results", label: "Results", icon: BarChart3, hot: "0", about: "v1, v2 and v3 measured side by side" },
  { id: "present", label: "Present", icon: Presentation, hot: "`", about: "The scrolling story for judges" },
];
export const DISTURB: [string, string][] = [["push_mid_grasp", "Push the cube during a grasp"], ["knock_carry", "Knock the carried cube away"], ["bin_moved", "Move a bin"], ["cube_on_rim", "Cube starts on a bin rim"],
  ["cubes_touching", "Two cubes start touching"], ["wrong_bin", "Cube starts in a wrong bin"], ["lighting_change", "Dim the lights"], ["occlusion", "Pass a hand over the table"]];
export const LIVE_DISTURB = DISTURB.filter(([k]) => !["cube_on_rim", "cubes_touching"].includes(k));

const STATE: Record<string, { text: string; tone?: "ok" | "warn" | "danger" | "info" }> = {
  booting: { text: "Starting up", tone: "info" }, idle: { text: "Ready" }, starting: { text: "Setting the scene", tone: "info" }, running: { text: "Running", tone: "ok" },
  paused: { text: "Paused", tone: "warn" }, done: { text: "Finished" }, stopped: { text: "Stopped" }, error: { text: "Error", tone: "danger" }, estop: { text: "E-stopped", tone: "danger" },
};

function CommandBar() {
  const { status: s, form, set, link } = useUi();
  const f = (p: Partial<typeof form>) => set({ form: { ...form, ...p } });
  const busy = s.state === "running" || s.state === "paused" || s.state === "starting";
  const st = link.main ? STATE[s.state] ?? { text: s.state } : { text: "Reconnecting", tone: "warn" as const };
  return (
    <div className="cmdbar" role="toolbar" aria-label="Run controls">
      {s.external ? <span className="ext"><Badge tone="info">{s.source === "real" ? "Real arm" : "Mock rig"}</Badge><span className="t2">Run by scripts/run_real.py. You can watch and stop it here.</span></span> : <>
      <select className="field" aria-label="Source" value={form.source} onChange={(e) => f({ source: e.target.value })}>
        <option value="sim">Twin</option><option value="mock">Mock rig</option>
      </select>
      <select className="field" aria-label="Scenario" value={form.condition} onChange={(e) => f({ condition: e.target.value })}>
        {CONDITIONS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
      </select>
      <input className="field num seed" aria-label="Scene seed" placeholder="Random seed" inputMode="numeric" value={form.seed} onChange={(e) => f({ seed: e.target.value.replace(/\D/g, "") })} />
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
      <select className="field num" aria-label="Simulation speed" value={s.speed} onChange={(e) => command("speed", { value: +e.target.value })}>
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

function StatusBar() {
  const { status: s, perf: p, fps, link, replayRun, ws } = useUi();
  const cam = p.camera_fps ?? {};
  return (
    <footer className="statusbar">
      <span><i>Source</i>{ws === "replay" && replayRun ? "Replay" : s.source === "real" ? "Real arm" : s.source === "mock" ? "Mock rig" : "Twin"}</span>
      <span><i>Sim time</i><Live get={() => fmt(live.latest?.t ?? NaN, 1)} unit="s" /></span>
      <span title="Simulated time divided by wall-clock time"><i>Real-time factor</i><Live get={() => fmt(live.value("rtf"), 2)} /></span>
      <span><i>Display</i><span className="num">{fps}<em>fps</em></span></span>
      <span><i>Cameras</i><span className="num">{cam.overhead ?? 0}<em>/</em> {cam.wrist ?? 0}<em>fps</em></span></span>
      <span><i>Decision</i><span className="num">{p.latency_mean ?? "–"}<em>ms mean</em> {p.latency_p95 ?? "–"}<em>ms p95</em></span></span>
      <span className="end">{Object.entries(p.procs ?? {}).map(([k, v]) => <span key={k}><span className={`dot ${v ? "ok" : "danger"}`} />{k}</span>)}</span>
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
            <Item on={() => command("autoplay", { value: true })}>Keep running new scenes</Item>
            <Item on={() => command("autoplay", { value: false })}>Stop after this scene</Item>
          </Command.Group>
          <Command.Group heading="Disturb the scene">{LIVE_DISTURB.map(([k, l]) => <Item key={k} on={() => command("disturb", { kind: k })}>{l}</Item>)}</Command.Group>
          <Command.Group heading="Go to">{WORKSPACES.map((w) => <Item key={w.id} on={() => go(w.id)} k={w.hot}>{w.label}</Item>)}<Item on={() => go("styleguide")}>Style guide</Item></Command.Group>
          <Command.Group heading="Show in the twin">{FLAG_INFO.map((f) => <Item key={f.key} on={() => flag(f.key)} k={f.hot}>{flags[f.key] ? "Hide" : "Show"} {f.label.toLowerCase()}</Item>)}</Command.Group>
        </Command.List>
      </Command>
    </div>
  );
}

function Help() {
  const { help, set } = useUi();
  if (!help) return null;
  const Row = ({ k, children }: { k: string; children: ReactNode }) => <div><span>{k.split(" ").map((x) => <kbd key={x}>{x}</kbd>)}</span>{children}</div>;
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) set({ help: false }); }}>
      <div className="dialog help" role="dialog" aria-label="Keyboard shortcuts">
        <section><h3>Run</h3><Row k="Ctrl Enter">Start or restart</Row><Row k="Space">Pause or resume</Row><Row k=".">One decision</Row><Row k="Shift Space">E-STOP</Row></section>
        <section><h3>Navigate</h3><Row k="Ctrl K">Command palette</Row><Row k="[">Toggle the inspector</Row>{WORKSPACES.map((w) => <Row key={w.id} k={w.hot}>{w.label}</Row>)}</section>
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
      if (e.key === "Escape") { ui.set({ palette: false, help: false }); return; }
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); start(); return; }
      if (ui.palette || e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(t.tagName)) return;
      if (e.key === " ") {
        if (t.tagName === "BUTTON" || ui.ws === "replay") return;
        e.preventDefault();
        command(ui.status.state === "paused" ? "resume" : "pause");
        return;
      }
      if (e.key === "?") { ui.set({ help: !ui.help }); return; }
      if (e.key === ".") { command("step"); return; }
      if (e.key === "[") { ui.set({ inspector: !ui.inspector }); return; }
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
  operate: lazy(() => import("../workspaces/Operate")), twin: lazy(() => import("../workspaces/Twin")),
  planner: lazy(() => import("../workspaces/Planner")), model: lazy(() => import("../workspaces/Model")),
  telemetry: lazy(() => import("../workspaces/Telemetry")), perception: lazy(() => import("../workspaces/Perception")),
  safety: lazy(() => import("../workspaces/Safety")), hardware: lazy(() => import("../workspaces/Hardware")),
  replay: lazy(() => import("../workspaces/Replay")), results: lazy(() => import("../workspaces/Results")),
  present: lazy(() => import("../workspaces/Present")), styleguide: lazy(() => import("../workspaces/Styleguide")),
};

export function App() {
  const { ws, inspector, set, link, everUp } = useUi();
  useShortcuts();
  const View = VIEWS[ws] ?? VIEWS.operate, bare = ws === "present";
  return (
    <div className={`app ${bare ? "bare" : ""}`}>
      <nav className="rail" aria-label="Workspaces">
        <button className="mark" onClick={() => go("present")} aria-label="VISOR, open the story"><svg viewBox="0 0 24 24" width="22" height="22" aria-hidden><path d="M2.5 6.5 12 20.5 21.5 6.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinejoin="round" /><circle cx="12" cy="8.2" r="2.6" fill="var(--accent)" /></svg></button>
        {WORKSPACES.map((w) => (
          <button key={w.id} className="nav" aria-current={ws === w.id ? "page" : undefined} onClick={() => go(w.id)} title={`${w.about} (${w.hot})`} data-ws={w.id}><w.icon /><span>{w.label}</span></button>
        ))}
        <span className="grow" />
        <button className="nav" onClick={() => set({ help: true })} title="Keyboard shortcuts (?)"><Keyboard /><span>Keys</span></button>
      </nav>
      <header className="topbar">
        <CommandBar />
        <Tip text="Command palette (Ctrl K)"><button className="btn ghost icon" aria-label="Command palette" onClick={() => set({ palette: true })}><Zap /></button></Tip>
        <Tip text="Inspector ([)"><button className="btn ghost icon" aria-label="Toggle inspector" aria-pressed={inspector} onClick={() => set({ inspector: !inspector })}>{inspector ? <SidebarClose /> : <SidebarOpen />}</button></Tip>
      </header>
      <main key={ws}>
        {everUp && !link.main && <div className="offline" role="alert">Connection to the runtime lost. Values are frozen; reconnecting.</div>}
        <Suspense fallback={<div className="empty">Loading</div>}><View /></Suspense>
      </main>
      {inspector && !bare && <Inspector />}
      <StatusBar />
      <Palette />
      <Help />
      <Toaster theme="dark" position="bottom-right" offset={40} toastOptions={{ style: { background: "var(--raised)", border: "1px solid var(--line-strong)", color: "var(--text)", font: "13px var(--ui)" } }} />
    </div>
  );
}

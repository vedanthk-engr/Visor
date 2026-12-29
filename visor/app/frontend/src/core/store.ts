/** Slow UI state (zustand) and the live connection. High-rate data stays in `live` (see feed.ts). */
import { useEffect, useRef, useSyncExternalStore } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { note, toast } from "./notify";
import { Feed, LiveFeed } from "./feed";
import type { CameraMode, EngineKind, Manifest, Perf, Status } from "./types";

export const live = new LiveFeed();

export type Workspace = "judge" | "theatre" | "preflight" | "whatif" | "realdata" | "operate" | "twin" | "planner" | "model" | "telemetry" | "perception" | "safety" | "hardware"
  | "replay" | "results" | "present" | "settings" | "styleguide";

export interface Flags {
  contacts: boolean; forces: boolean; frames: boolean; axes: boolean; com: boolean; sites: boolean; effort: boolean;
  collision: boolean; transparent: boolean; wireframe: boolean; cameras: boolean; reach: boolean; geofence: boolean;
  grid: boolean; shadows: boolean; ghosts: boolean; paths: boolean; candidates: boolean; errors: boolean; badges: boolean;
  detail: boolean; estimates: boolean; coverage: boolean;
}
export const FLAG_INFO: { key: keyof Flags; label: string; hot: string; group: "Physics" | "Robot" | "World model" | "Scene" }[] = [
  { key: "contacts", label: "Contact points", hot: "C", group: "Physics" },
  { key: "forces", label: "Contact forces", hot: "F", group: "Physics" },
  { key: "com", label: "Centre of mass", hot: "Y", group: "Physics" },
  { key: "collision", label: "Collision geometry", hot: "G", group: "Physics" },
  { key: "effort", label: "Servo effort heat", hot: "A", group: "Robot" },
  { key: "axes", label: "Joint axes", hot: "J", group: "Robot" },
  { key: "frames", label: "Body frames", hot: "B", group: "Robot" },
  { key: "sites", label: "Grasp site", hot: "I", group: "Robot" },
  { key: "detail", label: "Detail on zoom", hot: "D", group: "Robot" },
  { key: "ghosts", label: "Imagined arms", hot: "H", group: "World model" },
  { key: "paths", label: "Imagined cube paths", hot: "P", group: "World model" },
  { key: "candidates", label: "Candidate paths", hot: "K", group: "World model" },
  { key: "errors", label: "Prediction error", hot: "E", group: "World model" },
  { key: "badges", label: "Cube status", hot: "L", group: "World model" },
  { key: "estimates", label: "Camera estimates", hot: "N", group: "World model" },
  { key: "cameras", label: "Camera frustums", hot: "U", group: "Scene" },
  { key: "coverage", label: "What each camera sees", hot: "V", group: "Scene" },
  { key: "reach", label: "Reach ring", hot: "R", group: "Scene" },
  { key: "geofence", label: "Geofence", hot: "O", group: "Scene" },
  { key: "grid", label: "Table grid", hot: "X", group: "Scene" },
  { key: "shadows", label: "Shadows", hot: "S", group: "Scene" },
  { key: "transparent", label: "Transparent arm", hot: "T", group: "Scene" },
  { key: "wireframe", label: "Wireframe", hot: "W", group: "Scene" },
];
export const FLAGS0: Flags = {
  contacts: false, forces: false, frames: false, axes: false, com: false, sites: false, effort: false, collision: false,
  transparent: false, wireframe: false, cameras: false, reach: false, geofence: false, grid: false, shadows: true,
  ghosts: true, paths: true, candidates: false, errors: true, badges: true, detail: true, estimates: false, coverage: false,
};

export interface Prefs {
  camera: "keep" | CameraMode; quality: "adaptive" | "high" | "low"; video: "full" | "light"; rate: 5 | 15 | 30; angle: "deg" | "rad"; accent: "cyan" | "violet" | "teal" | "gold";
  text: 1 | 1.25 | 1.5; contrast: "normal" | "high";
}
export const PREFS0: Prefs = { camera: "keep", quality: "adaptive", video: "full", rate: 15, angle: "deg", accent: "cyan", text: 1, contrast: "normal" };
export const ACCENTS: Record<Prefs["accent"], [string, string, string]> = { cyan: ["Cyan", "#3bc8ff", "#10394a"], violet: ["Violet", "#b79bff", "#2b2348"], teal: ["Teal", "#4fd9c0", "#0f3b35"], gold: ["Gold", "#ffcb6b", "#43330f"] };
/** Factor, unit and extra digits for joint angles as the operator wants them. */
export const ang = () => (useUi.getState().prefs.angle === "rad" ? { k: 1, u: " rad", d: 2 } : { k: 180 / Math.PI, u: "°", d: 0 });

interface Ui {
  prefs: Prefs; pref: (p: Partial<Prefs>) => void; welcome: boolean; inbox: boolean; layout: number;
  ws: Workspace; inspector: boolean; flags: Flags; palette: boolean; help: boolean; armDialog: boolean; switching: string; sections: Record<string, boolean>;
  selected: string | null; form: { source: string; condition: string; seed: string; mode: string; disturb: string };
  link: { main: boolean; frames: boolean }; status: Status; perf: Perf; everUp: boolean; fps: number; replayRun: string | null;
  set: (p: Partial<Ui>) => void; flag: (k: keyof Flags, v?: boolean) => void;
}
const hashWs = (): Workspace => (location.hash.replace(/^#\/?/, "").split("?")[0] || "operate") as Workspace;

export const useUi = create<Ui>()(persist((set) => ({
  ws: hashWs(), inspector: innerWidth >= 1440, flags: FLAGS0, palette: false, help: false, armDialog: false, switching: "",
  sections: { Overview: true, Episode: true, "Scene objects": true, Joints: true }, selected: null, prefs: PREFS0, welcome: true, inbox: false, layout: 0,
  pref: (p) => set((s) => ({ prefs: { ...s.prefs, ...p } })),
  form: { source: "sim", condition: "combined", seed: "", mode: "full", disturb: "" },
  link: { main: false, frames: false }, everUp: false, fps: 0, replayRun: null,
  status: { state: "booting", source: "sim", condition: "combined", seed: null, mode: "full", run_id: "", message: "",
    stepping: false, autoplay: false, speed: 1, success: null },
  perf: {},
  set: (p) => set(p),
  flag: (k, v) => set((s) => ({ flags: { ...s.flags, [k]: v ?? !s.flags[k] } })),
}), { name: "visor-ui-4", partialize: (s) => ({ inspector: s.inspector, flags: s.flags, sections: s.sections, form: s.form, prefs: s.prefs, welcome: s.welcome }) as Ui,
  merge: (p: any, c) => ({ ...c, ...p, prefs: { ...PREFS0, ...p?.prefs }, flags: { ...FLAGS0, ...p?.flags } }) }));
const paint = (p: Prefs) => { const [, a, d] = ACCENTS[p.accent] ?? ACCENTS.cyan; document.documentElement.style.setProperty("--accent", a); document.documentElement.style.setProperty("--accent-dim", d); document.documentElement.style.setProperty("--proj", String(p.text)); document.documentElement.dataset.contrast = p.contrast; };
paint(useUi.getState().prefs);
useUi.subscribe((s, o) => { if (s.prefs !== o.prefs) paint(s.prefs); });

export const go = (ws: Workspace) => { if (location.hash !== `#/${ws}`) location.hash = `/${ws}`; };
window.addEventListener("hashchange", () => useUi.getState().set({ ws: hashWs() }));

// ---------------------------------------------------------------------- connection
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
/** First contact with the runtime: apply the operator's preferences. */
let greeted = false;
function greet(s: Status) {
  greeted = true;
  const p = useUi.getState().prefs;
  if (p.camera !== "keep" && p.camera !== s.camera_mode && !isBusy(s) && !s.external) setTimeout(() => command("camera_mode", { value: p.camera }), 300);
  if (p.video === "light") setTimeout(() => command("display", { fps: 15, quality: 60 }), 300);
}
function tell(s: Status) {
  if (s.state === "done") note(s.success ? "success" : "warning", `Scene ${s.seed}: ${s.message || "finished"}.`, "run");
  else if (s.state === "error") note("error", s.message || "The run ended with an error.", "run");
  else if (s.state === "estop") note("error", s.message || "Emergency stop.", "safety");
}
const acks = new Map<number, (r: { ok: boolean; error?: string; [k: string]: unknown }) => void>();
let id = 0;
worker.onmessage = (e: MessageEvent) => {
  const m = e.data;
  const ui = useUi.getState();
  if (m.type === "link") {
    ui.set({ link: { ...ui.link, [m.name]: m.up } });
    if (m.name === "main") {
      if (m.up && ui.everUp && !ui.switching) toast.success("Reconnected to the runtime");
      if (!m.up && ui.link.main && !ui.switching) toast.error("Connection to the runtime lost. Reconnecting…");
      if (m.up) ui.set({ everUp: true });
    }
  } else if (m.type === "ack") { acks.get(m.id)?.(m.result); acks.delete(m.id); }
  else if (m.type === "pong") pongs.get(m.id)?.(m.wall);
  else if (m.type === "status" || m.type === "hello") {
    live.onMessage(m);
    if (m.type === "hello") { live.reset(); if (ui.switching) ui.set({ switching: "" }); if (!greeted) greet(m.status); }
    if (m.type === "status" && m.status.state !== ui.status.state) tell(m.status);
    if (m.status.run_id !== ui.status.run_id && m.type === "status") live.reset();
    ui.set({ status: m.status, perf: m.perf });
  } else {
    live.onMessage(m);
    if (m.type === "mode_fallback") toast.error(`Wrist camera ${m.reason}. Continuing with the overhead camera.`, "camera");
    if (m.type === "outcome" && m.surprise) note("warning", `Surprise at decision ${m.step ?? 0}: the cubes ended up ${((m.prediction_error_m ?? 0) * 1000).toFixed(0)} mm from the prediction.`, "surprise");
    if (m.type === "safety" && m.severity !== "info") toast.warning(`Safety: ${String(m.kind).replaceAll("_", " ")} ${m.detail ?? ""}`, "safety");
    if (m.type === "marker" && m.kind === "process_restart") toast.warning(`The ${m.label} process was restarted`);
  }
};
worker.postMessage({ op: "open", base: location.origin.replace(/^http/, "ws") });

export const toastError = (t: string) => toast.error(t);
/** Send a command; resolves with the gateway's answer. Errors are shown to the operator. */
export function command(cmd: string, body: Record<string, unknown> = {}): Promise<{ ok: boolean; error?: string; [k: string]: unknown }> {
  const k = ++id;
  return new Promise((res) => {
    const t = setTimeout(() => { acks.delete(k); toast.error(`No answer from the runtime to "${cmd}"`); res({ ok: false, error: "timeout" }); }, 4000);
    acks.set(k, (r) => { clearTimeout(t); if (!r.ok) toast.error(r.error ?? "The command failed"); res(r); });
    worker.postMessage({ op: "send", body: { cmd, id: k, ...body } });
  });
}
const pongs = new Map<number, (w: number) => void>();
export function ping(): Promise<number> {
  const k = ++id, t0 = performance.now();
  return new Promise((res) => { pongs.set(k, () => { pongs.delete(k); res(performance.now() - t0); }); worker.postMessage({ op: "send", body: { cmd: "ping", id: k } }); });
}
export const start = () => {
  const s = useUi.getState().status;
  if (s.station) {                                                // the arm is real: the operator confirms in a dialog first
    if (s.station.phase === "placing") useUi.getState().set({ armDialog: true });
    return;
  }
  const f = { ...useUi.getState().form };
  if (s.engine) f.source = "sim";                                 // the rig is chosen with the engine switch
  return command("start", { ...f, seed: f.seed.trim() || null });
};

/** Another program behind this window; it stays open and connects again by itself. */
function leaveFor(cmd: string, body: Record<string, unknown>, text: string) {
  return command(cmd, body).then((r) => {
    if (!r.ok) return r;
    useUi.getState().set({ switching: text });
    setTimeout(() => { if (useUi.getState().switching === text && cmd !== "tool") useUi.getState().set({ switching: "" }); }, 120000);
    return r;
  });
}
export const engineTo = (kind: EngineKind, camera_mode?: CameraMode) => leaveFor("engine", { kind, camera_mode }, kind === "real" ? "Connecting the real arm." : kind === "mock" ? "Starting the rehearsal rig." : "Starting the simulation.");
export const openTool = (id: string, name: string) => leaveFor("tool", { id }, `${name}: follow the black window. This window connects again when you are finished there.`);

export const MODE_NAME: Record<CameraMode, string> = { overhead_wrist: "Overhead + Wrist", overhead_only: "Overhead only" };
export const isBusy = (s: Status) => s.state === "running" || s.state === "paused" || s.state === "starting";
/** Why the camera mode cannot change right now ("" if it can). */
export const modeLock = (s: Status) => s.station ? (!s.engine ? "Start VISOR with Start_VISOR.bat to change the camera mode here." : s.station.phase !== "placing" || s.station.trial ? "Finish the run or leave the trials first." : "") : s.external ? "The robot program owns the arm and its cameras. Restart it with --camera-mode to change the mode."
  : isBusy(s) ? "The camera mode changes between episodes. Stop the episode first." : "";
export function setCameraMode(value: CameraMode) {
  const s = useUi.getState().status, lock = modeLock(s);
  if (lock) { toast.info(lock, "camera"); return Promise.resolve({ ok: false } as { ok: boolean; error?: string }); }
  if (value === s.camera_mode) return Promise.resolve({ ok: true } as { ok: boolean; error?: string });
  if (s.station && s.engine) return engineTo(s.engine.kind, value);
  return command("camera_mode", { value });
}

// ---------------------------------------------------------------------- hooks
/** Re-render when the feed's decisions / events / scene change. */
export const useFeed = (f: Feed) => useSyncExternalStore(f.subscribe, f.getVersion);

type Tick = (now: number) => void;
const slow = new Set<Tick>();
let last = 0, frames = 0, fpsAt = performance.now();
const fpsLog: number[] = [];
export const frameTimes = fpsLog;
let prevFrame = performance.now();
const loop = (now: number) => {
  fpsLog.push(now - prevFrame); prevFrame = now;
  if (fpsLog.length > 1200) fpsLog.shift();
  frames++;
  if (now - fpsAt > 1000) { useUi.getState().set({ fps: Math.round((frames * 1000) / (now - fpsAt)) }); frames = 0; fpsAt = now; }
  if (now - last > 1000 / useUi.getState().prefs.rate - 1) { last = now; slow.forEach((f) => f(now)); }           // text and gauges: 15 Hz is what eyes can read
  requestAnimationFrame(loop);
};
requestAnimationFrame(loop);

/** Run `f` at ~15 Hz without React renders (it writes to refs). */
export function useLive(f: Tick) {
  const r = useRef(f);
  r.current = f;
  useEffect(() => { const g: Tick = (n) => r.current(n); slow.add(g); g(performance.now()); return () => { slow.delete(g); }; }, []);
}

let manifest: Promise<Manifest> | null = null;
export const loadManifest = () => (manifest ??= fetch("/twin/scene.json").then((r) => r.json()));

(window as any).__visor = { live, frameTimes: fpsLog, ui: useUi, command, ping };   // for the performance and e2e tests

/** Slow UI state (zustand) and the live connection. High-rate data stays in `live` (see feed.ts). */
import { useEffect, useRef, useSyncExternalStore } from "react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { toast } from "sonner";
import { Feed, LiveFeed } from "./feed";
import type { Manifest, Perf, Status } from "./types";

export const live = new LiveFeed();

export type Workspace = "operate" | "twin" | "planner" | "model" | "telemetry" | "perception" | "safety" | "hardware"
  | "replay" | "results" | "present" | "styleguide";

export interface Flags {
  contacts: boolean; forces: boolean; frames: boolean; axes: boolean; com: boolean; sites: boolean; effort: boolean;
  collision: boolean; transparent: boolean; wireframe: boolean; cameras: boolean; reach: boolean; geofence: boolean;
  grid: boolean; shadows: boolean; ghosts: boolean; paths: boolean; candidates: boolean; errors: boolean; badges: boolean;
  detail: boolean;
}
export const FLAG_INFO: { key: keyof Flags; label: string; hot: string; group: "Physics" | "Robot" | "World model" | "Scene" }[] = [
  { key: "contacts", label: "Contact points", hot: "C", group: "Physics" },
  { key: "forces", label: "Contact forces", hot: "F", group: "Physics" },
  { key: "com", label: "Centre of mass", hot: "M", group: "Physics" },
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
  { key: "cameras", label: "Camera frustums", hot: "U", group: "Scene" },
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
  ghosts: true, paths: true, candidates: false, errors: true, badges: true, detail: true,
};

interface Ui {
  ws: Workspace; inspector: boolean; flags: Flags; palette: boolean; help: boolean; sections: Record<string, boolean>;
  selected: string | null; form: { source: string; condition: string; seed: string; mode: string; disturb: string };
  link: { main: boolean; frames: boolean }; status: Status; perf: Perf; everUp: boolean; fps: number; replayRun: string | null;
  set: (p: Partial<Ui>) => void; flag: (k: keyof Flags, v?: boolean) => void;
}
const hashWs = (): Workspace => (location.hash.replace(/^#\/?/, "").split("?")[0] || "operate") as Workspace;

export const useUi = create<Ui>()(persist((set) => ({
  ws: hashWs(), inspector: innerWidth >= 1440, flags: FLAGS0, palette: false, help: false,
  sections: { Overview: true, Episode: true, "Scene objects": true, Joints: true }, selected: null,
  form: { source: "sim", condition: "combined", seed: "", mode: "full", disturb: "" },
  link: { main: false, frames: false }, everUp: false, fps: 0, replayRun: null,
  status: { state: "booting", source: "sim", condition: "combined", seed: null, mode: "full", run_id: "", message: "",
    stepping: false, autoplay: false, speed: 1, success: null },
  perf: {},
  set: (p) => set(p),
  flag: (k, v) => set((s) => ({ flags: { ...s.flags, [k]: v ?? !s.flags[k] } })),
}), { name: "visor-ui-3", partialize: (s) => ({ inspector: s.inspector, flags: s.flags, sections: s.sections, form: s.form }) as Ui }));

export const go = (ws: Workspace) => { if (location.hash !== `#/${ws}`) location.hash = `/${ws}`; };
window.addEventListener("hashchange", () => useUi.getState().set({ ws: hashWs() }));

// ---------------------------------------------------------------------- connection
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const acks = new Map<number, (r: { ok: boolean; error?: string; [k: string]: unknown }) => void>();
let id = 0;
worker.onmessage = (e: MessageEvent) => {
  const m = e.data;
  const ui = useUi.getState();
  if (m.type === "link") {
    ui.set({ link: { ...ui.link, [m.name]: m.up } });
    if (m.name === "main") {
      if (m.up && ui.everUp) toast.success("Reconnected to the runtime");
      if (!m.up && ui.link.main) toast.error("Connection to the runtime lost. Reconnecting…");
      if (m.up) ui.set({ everUp: true });
    }
  } else if (m.type === "ack") { acks.get(m.id)?.(m.result); acks.delete(m.id); }
  else if (m.type === "pong") pongs.get(m.id)?.(m.wall);
  else if (m.type === "status" || m.type === "hello") {
    live.onMessage(m);
    if (m.status.run_id !== ui.status.run_id && m.type === "status") live.reset();
    ui.set({ status: m.status, perf: m.perf });
  } else {
    live.onMessage(m);
    if (m.type === "safety" && m.severity !== "info") toast.warning(`Safety: ${String(m.kind).replaceAll("_", " ")} ${m.detail ?? ""}`);
    if (m.type === "marker" && m.kind === "process_restart") toast.warning(`The ${m.label} process was restarted`);
  }
};
worker.postMessage({ op: "open", base: location.origin.replace(/^http/, "ws") });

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
  const f = useUi.getState().form;
  return command("start", { ...f, seed: f.seed.trim() || null });
};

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
  if (now - last > 66) { last = now; slow.forEach((f) => f(now)); }           // text and gauges: 15 Hz is what eyes can read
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

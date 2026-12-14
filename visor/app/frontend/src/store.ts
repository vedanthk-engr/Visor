// Telemetry store: every message of the current run, kept outside React for speed.
// Panels render "the state at the cursor": the live tail, or a scrubbed time (timeline / replay).
import { useEffect, useReducer } from "react";

export type Msg = { type: string; t: number; step?: number; wall?: number; source?: string; run_id?: string; [k: string]: any };

export const JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
// SO-101 joint ranges (rad), from the twin; the safety layer adds a 3 deg margin
export const JOINT_LIMITS: [number, number][] = [
  [-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121], [-0.17453, 1.74533],
];
export const CUBE_COLORS = ["#ff4d4d", "#3ddc6a", "#4d8dff"];
export const MARKER_COLORS: Record<string, string> = {
  grasp: "#3ddc6a", place: "#4d8dff", drop: "#ffb020", retry: "#ffb020", surprise: "#ff4dd2", stall: "#ff8a00",
  safety_hold: "#ff4d4d", look: "#9aa4ff", estop: "#ff0000", episode_start: "#888", episode_end: "#ddd", calibration: "#0dd",
};

type Series = { t: number[]; msgs: Msg[] };

class Store {
  version = 0;
  status: any = { state: "idle" };
  runId = "";
  mode: "live" | "replay" = "live";
  cursor: number | null = null; // null = follow live
  selectedCandidate: number | null = null;
  selectedJoint = 1;
  series: Record<string, Series> = {};
  frames: Record<string, { t: number[]; url: string[] }> = {};
  calib: Msg[] = [];
  wsLatency: number[] = [];
  connected = false;
  private listeners = new Set<() => void>();
  private pending = false;

  reset(runId = "") {
    this.series = {};
    for (const cam of Object.keys(this.frames)) this.frames[cam].url.forEach((u) => u.startsWith("blob:") && URL.revokeObjectURL(u));
    this.frames = {};
    this.runId = runId;
    this.cursor = null;
    this.selectedCandidate = null;
    this.bump();
  }

  push(m: Msg, frameUrl?: string) {
    if (m.run_id && m.run_id !== this.runId && this.mode === "live") this.reset(m.run_id);
    if (m.type === "frame") {
      const cam = m.camera || "overhead";
      const f = (this.frames[cam] ||= { t: [], url: [] });
      let url = frameUrl;
      if (!url && m.jpeg) url = "data:image/jpeg;base64," + m.jpeg;
      if (!url) return;
      f.t.push(m.t);
      f.url.push(url);
      if (f.t.length > 4000) { f.t.shift(); f.url.shift(); }
      const s = (this.series["frame:" + cam] ||= { t: [], msgs: [] });
      s.t.push(m.t);
      s.msgs.push({ ...m, jpeg: undefined });
    } else {
      if (m.type === "calibration") this.calib.push(m);
      if (m.wall && this.mode === "live") {
        this.wsLatency.push(Date.now() / 1000 - m.wall);
        if (this.wsLatency.length > 500) this.wsLatency.shift();
      }
      const s = (this.series[m.type] ||= { t: [], msgs: [] });
      s.t.push(m.t);
      s.msgs.push(m);
      if (m.type === "joint_state" && s.t.length > 40000) { s.t.splice(0, 5000); s.msgs.splice(0, 5000); }
    }
    this.bump();
  }

  /** latest message of a type at or before the cursor */
  at(type: string): Msg | undefined {
    const s = this.series[type];
    if (!s || !s.t.length) return undefined;
    if (this.cursor === null) return s.msgs[s.msgs.length - 1];
    const i = upperBound(s.t, this.cursor) - 1;
    return i >= 0 ? s.msgs[i] : undefined;
  }

  /** all messages of a type up to the cursor */
  upTo(type: string): Msg[] {
    const s = this.series[type];
    if (!s) return [];
    if (this.cursor === null) return s.msgs;
    return s.msgs.slice(0, upperBound(s.t, this.cursor));
  }

  frameAt(cam: string): { url: string; msg?: Msg } | undefined {
    const f = this.frames[cam];
    if (!f || !f.t.length) return undefined;
    const i = this.cursor === null ? f.t.length - 1 : upperBound(f.t, this.cursor) - 1;
    if (i < 0) return undefined;
    const s = this.series["frame:" + cam];
    return { url: f.url[i], msg: s?.msgs[i] };
  }

  tMax(): number {
    let m = 0;
    for (const s of Object.values(this.series)) if (s.t.length) m = Math.max(m, s.t[s.t.length - 1]);
    return m;
  }

  now(): number { return this.cursor ?? this.tMax(); }

  setCursor(t: number | null) { this.cursor = t; this.bump(); }

  bump() {
    this.version++;
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {      // coalesce: at most one UI update per animation frame
      this.pending = false;
      this.listeners.forEach((l) => l());
    });
  }

  subscribe(fn: () => void) { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; }
}

export function upperBound(a: number[], x: number): number {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] <= x) lo = mid + 1; else hi = mid; }
  return lo;
}

export const store = new Store();

/** Re-render the calling component when the store changes, at most every `minMs` ms. */
export function useStore(minMs = 0): number {
  const [, force] = useReducer((x: number) => x + 1, 0);
  useEffect(() => {
    let last = 0, timer: any = null;
    const un = store.subscribe(() => {
      const now = performance.now();
      if (now - last >= minMs) { last = now; force(); }
      else if (!timer) timer = setTimeout(() => { timer = null; last = performance.now(); force(); }, minMs - (now - last));
    });
    return () => { un(); if (timer) clearTimeout(timer); };
  }, [minMs]);
  return store.version;
}

// ------------------------------------------------------------------ server connection
let ws: WebSocket | null = null;

export function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => { store.connected = true; store.bump(); };
  ws.onclose = () => { store.connected = false; store.bump(); setTimeout(connect, 1000); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "status" || m.type === "hello" || m.type === "ack") {
      store.status = m.status;
      if (m.type === "ack" && m.result && m.result.ok === false && m.result.error) store.status = { ...m.status, message: m.result.error };
      store.bump();
      return;
    }
    if (store.mode === "live") store.push(m);
  };
}

export function send(cmd: Record<string, any>) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(cmd));
}

export async function loadReplay(run: string) {
  const r = await fetch(`/api/replay/${encodeURIComponent(run)}`);
  const msgs: Msg[] = await r.json();
  store.mode = "replay";
  store.reset(run);
  for (const m of msgs) {
    if (m.type === "frame") {
      const file = m.overlay?.file;
      if (file) store.push(m, `/api/frame/${encodeURIComponent(run)}/${file}`);
    } else store.push(m);
  }
  store.setCursor(0);
}

export function goLive() {
  store.mode = "live";
  store.reset("");
}

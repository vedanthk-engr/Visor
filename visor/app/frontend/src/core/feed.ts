/**
 * A feed is everything the panels and the twin read: world states, decisions, perception, events.
 * LiveFeed is filled by the gateway; ReplayFeed by a recorded run and a cursor. Views never know which one they show.
 * Reads are plain property reads (no React): high-rate views poll them in animation frames.
 */
import { decode } from "@msgpack/msgpack";
import type { Decision, Layout, LogEvent, Outcome, Perception, SceneMsg, StateMsg, WristMsg } from "./types";

export const HIST = 7200;                 // 2 minutes at 60 Hz

/** Column store of scalar signals over time; `keys` are e.g. "q.0", "load.3", "grasp.2", "rtf". */
export class History {
  t = new Float64Array(HIST);
  cols: Record<string, Float32Array> = {};
  n = 0;
  clear() { this.n = 0; }
  push(t: number, get: (k: string) => number, keys: string[]) {
    const i = this.n % HIST;
    this.t[i] = t;
    for (const k of keys) (this.cols[k] ??= new Float32Array(HIST))[i] = get(k);
    this.n++;
  }
  /** The last `seconds` as [times, ...series], oldest first. */
  window(keys: string[], seconds: number, maxPoints = 900): [number[], ...number[][]] {
    const len = Math.min(this.n, HIST), out: number[][] = [[], ...keys.map(() => [] as number[])];
    if (!len) return out as [number[], ...number[][]];
    const end = this.t[(this.n - 1) % HIST];
    let a = 0;
    for (let lo = 0, hi = len - 1; lo <= hi;) {
      const mid = (lo + hi) >> 1;
      if (this.t[(this.n - len + mid) % HIST] < end - seconds) { lo = mid + 1; a = lo; } else hi = mid - 1;
    }
    const stride = Math.max(1, Math.ceil((len - a) / maxPoints));
    for (let j = a; j < len; j += stride) {
      const i = (this.n - len + j) % HIST;
      out[0].push(this.t[i]);
      keys.forEach((k, c) => out[c + 1].push(this.cols[k]?.[i] ?? NaN));
    }
    return out as [number[], ...number[][]];
  }
}

export const VEC = { q: 6, qd: 6, ctrl: 6, load: 6, current: 6, temperature: 6, voltage: 6, grasp: 3 } as const;
export const SIGNALS: string[] = [
  ...Object.entries(VEC).flatMap(([k, n]) => Array.from({ length: n }, (_, i) => `${k}.${i}`)),
  ...[0, 1, 2].flatMap((i) => ["x", "y", "z"].map((a) => `cube${i}.${a}`)), "rtf", "late_ms", "pause_ms", "ncon", "jaw_mm",
];

export interface Sample { b: Float32Array; t: number }

export abstract class Feed {
  layout: Layout | null = null;
  latest: StateMsg | null = null;
  decision: Decision | null = null;
  perception: Perception | null = null;
  outcome: Outcome | null = null;
  wrist: WristMsg | null = null;
  wrists: WristMsg[] = [];
  scene: SceneMsg | null = null;
  decisions: Decision[] = [];
  outcomes: Outcome[] = [];
  events: LogEvent[] = [];
  summary: LogEvent | null = null;
  hist = new History();
  frames: Record<string, { bmp: ImageBitmap; t: number; w: number; h: number; n: number; real?: boolean } | undefined> = {};
  /** Bumped whenever decisions / outcomes / events / scene change; React panels subscribe to it. */
  version = 0;
  private subs = new Set<() => void>();
  subscribe = (f: () => void) => { this.subs.add(f); return () => { this.subs.delete(f); }; };
  getVersion = () => this.version;
  /** The real arm stamps its messages with the clock of the computer: count from the start of the run, as the simulation does. */
  private zero = 0;
  protected rel(m: any) { if (m.t > 1e6) m.t -= (this.zero ||= m.t); return m; }
  protected bump() { this.version++; this.subs.forEach((f) => f()); }

  abstract readonly live: boolean;
  /** World state to draw right now, interpolated. */
  abstract sample(): Sample | null;

  /** View of a state field ("q", "xpos", ...) in a packed state. */
  field(b: Float32Array, k: string): Float32Array {
    const f = this.layout!.fields[k];
    return b.subarray(f[0], f[0] + f[1]);
  }
  misc(b: Float32Array, k: string): number { return b[this.layout!.fields.misc[0] + this.layout!.misc.indexOf(k)]; }
  value(k: string, b = this.latest?.b): number {
    if (!b || !this.layout) return NaN;
    const [f, i] = k.split(".");
    if (f in VEC) return b[this.layout.fields[f][0] + +i];
    if (f.startsWith("cube")) return b[this.layout.fields.xpos[0] + 3 * (11 + +f[4]) + "xyz".indexOf(i)];
    if (k === "jaw_mm") return jawGap(b[this.layout.fields.q[0] + 5]);
    return this.misc(b, k);
  }
  protected interp(a: StateMsg, c: StateMsg, u: number): Sample {
    const L = this.layout!.fields, out = new Float32Array(c.b);
    if (a.epoch !== c.epoch || u >= 1) return { b: out, t: c.t };
    for (const k of ["q", "ctrl", "grasp", "xpos", "mocap"]) {
      const [o, n] = L[k];
      for (let i = o; i < o + n; i++) out[i] = a.b[i] + (c.b[i] - a.b[i]) * u;
    }
    const [o, n] = L.xquat;                       // normalised lerp: samples are 16 ms apart
    for (let i = o; i < o + n; i += 4) {
      const s = a.b[i] * c.b[i] + a.b[i + 1] * c.b[i + 1] + a.b[i + 2] * c.b[i + 2] + a.b[i + 3] * c.b[i + 3] < 0 ? -1 : 1;
      let l = 0;
      for (let j = 0; j < 4; j++) { const v = a.b[i + j] + (s * c.b[i + j] - a.b[i + j]) * u; out[i + j] = v; l += v * v; }
      l = 1 / Math.sqrt(l || 1);
      for (let j = 0; j < 4; j++) out[i + j] *= l;
    }
    return { b: out, t: a.t + (c.t - a.t) * u };
  }
  protected ingest(m: any) {
    switch (m.type) {
      case "decision": m.candidates ??= []; this.decision = m; this.decisions.push(m); break;
      case "perception": m.cubes ??= []; m.cubes.forEach((c: any) => { c.visible ??= true; });      /* true is the default and not sent */ this.perception = m; return;
      case "outcome": this.outcome = m; this.outcomes.push(m); break;
      case "scene": this.scene = m; break;
      case "episode_summary": this.summary = m; this.events.push(m); break;
      case "wrist": this.wrist = m; this.wrists.push(m); return;
      case "mode_fallback": this.wrist = null; this.events.push(m); break;
      case "marker": case "safety": case "stall": case "calibration": this.events.push(m); break;
      default: return;
    }
    this.bump();
  }
  /** The wrist picture a decision was based on. */
  wristAt(step?: number): WristMsg | undefined {
    for (let i = this.wrists.length - 1; i >= 0; i--) if ((this.wrists[i].step ?? 0) === (step ?? 0)) return this.wrists[i];
    return undefined;
  }
  reset() {
    this.zero = 0;
    this.decision = this.perception = this.outcome = this.summary = this.wrist = null;
    this.decisions = []; this.outcomes = []; this.events = []; this.wrists = [];
    this.hist.clear();
    this.bump();
  }
}

const GAP_Q = [-0.17, -0.018, 0.134, 0.287, 0.439, 0.591, 0.743, 0.896, 1.048, 1.2];
const GAP_MM = [2.2, 14.4, 24.4, 34.3, 44.0, 53.5, 62.7, 71.5, 79.9, 87.9];
/** Opening between the finger pads in mm (tabulated from the MuJoCo model's pad distance over the jaw angle). */
export function jawGap(q: number) {
  let i = 1;
  while (i < GAP_Q.length - 1 && q > GAP_Q[i]) i++;
  return Math.max(0, GAP_MM[i - 1] + ((q - GAP_Q[i - 1]) / (GAP_Q[i] - GAP_Q[i - 1])) * (GAP_MM[i] - GAP_MM[i - 1]));
}

export class LiveFeed extends Feed {
  readonly live = true;
  private ring: StateMsg[] = [];
  private offset = Infinity;              // smallest (arrival - server wall): estimates clock offset + minimum delay
  private lastHist = 0;
  stateCount = 0;
  gaps: number[] = [];                    // arrival gaps (ms) for the performance panel
  delays: number[] = [];
  private lastArrival = 0;

  onMessage(m: any) {
    this.rel(m);
    if (m.type === "state") return this.onState(m);
    if (m.type === "frame") {
      const p = this.frames[m.camera];
      p?.bmp.close();
      this.frames[m.camera] = { bmp: m.bmp, t: m.t, w: m.w, h: m.h, n: (p?.n ?? 0) + 1, real: m.real };
      return;
    }
    if (m.type === "hello") { this.layout = m.layout; return; }
    this.ingest(m);
  }
  private onState(m: StateMsg) {
    const now = performance.now();
    if (this.latest && m.epoch !== this.latest.epoch) { this.hist.clear(); this.ring = []; }
    this.latest = m;
    this.ring.push(m);
    if (this.ring.length > 24) this.ring.shift();
    const off = now - m.wall * 1000;
    this.offset = Math.min(this.offset + 0.002, off);       // drifts up slowly so a clock change heals
    if (this.lastArrival) {
      this.gaps.push(now - this.lastArrival); this.delays.push(off - this.offset);
      if (this.gaps.length > 600) { this.gaps.shift(); this.delays.shift(); }
    }
    this.lastArrival = now;
    this.stateCount++;
    if (this.layout && m.t !== this.lastHist) {
      if (m.t < this.lastHist) this.hist.clear();
      this.lastHist = m.t;
      this.hist.push(m.t, (k) => this.value(k, m.b), SIGNALS);
    }
  }
  sample(): Sample | null {
    const r = this.ring;
    if (!r.length) return null;
    const target = (performance.now() - this.offset) / 1000 - 0.034;      // two samples behind: jitter never shows
    let i = r.length - 1;
    while (i > 0 && r[i].wall > target) i--;
    if (i === r.length - 1) return { b: r[i].b, t: r[i].t };
    const a = r[i], c = r[i + 1];
    return this.interp(a, c, Math.min(1, Math.max(0, (target - a.wall) / Math.max(1e-4, c.wall - a.wall))));
  }
}

export class ReplayFeed extends Feed {
  readonly live = false;
  states: StateMsg[] = [];
  jpegs: Record<string, { t: number; data: Uint8Array; real?: boolean }[]> = {};
  all: { i: number; t: number; m: any }[] = [];
  meta: any = null;
  t0 = 0; t1 = 0; cursor = 0; playing = false; speed = 1;
  private lastFrame: Record<string, number> = {};
  private prev = 0;

  static async load(run: string, onProgress?: (f: number) => void): Promise<ReplayFeed> {
    const res = await fetch(`/api/runs/${encodeURIComponent(run)}/stream`);
    if (!res.ok) throw new Error(`Run ${run} could not be loaded (${res.status}).`);
    const total = +(res.headers.get("content-length") ?? 0), reader = res.body!.getReader(), parts: Uint8Array[] = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      if (total) onProgress?.(got / total);
    }
    const buf = new Uint8Array(got);
    let o = 0;
    for (const p of parts) { buf.set(p, o); o += p.length; }
    const f = new ReplayFeed();
    f.parse(buf);
    return f;
  }
  parse(buf: Uint8Array) {
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    let epoch = -1;
    for (let o = 0; o + 4 <= buf.length;) {
      const n = dv.getUint32(o, true);
      o += 4;
      if (o + n > buf.length) break;
      const m = this.rel(decode(buf.subarray(o, o + n)));
      o += n;
      if (m.type === "meta") { this.meta = m; this.layout = m.layout; }
      else if (m.type === "scene") { epoch = m.epoch; this.scene = m; this.states = []; this.all.push({ i: this.all.length, t: 0, m }); }
      else if (m.type === "state") { if (m.epoch === epoch) this.states.push({ ...m, b: new Float32Array(m.b.slice().buffer) }); }
      else if (m.type === "frame") (this.jpegs[m.camera] ??= []).push({ t: m.t, data: m.jpeg, real: !!m.real });
      else if (m.type !== "status") this.all.push({ i: this.all.length, t: m.t ?? this.states.at(-1)?.t ?? 0, m });
    }
    this.t0 = this.states[0]?.t ?? 0;
    this.t1 = this.states.at(-1)?.t ?? 0;
    this.cursor = this.t0;
    for (const s of this.states) this.hist.push(s.t, (k) => this.value(k, s.b), SIGNALS);
    this.seek(this.t0);
  }
  get markers() { return this.all.filter((e) => ["marker", "safety", "stall", "mode_fallback"].includes(e.m.type) || (e.m.type === "outcome" && e.m.surprise)); }
  get steps() { return this.all.filter((e) => e.m.type === "decision"); }
  seek(t: number) {
    this.cursor = Math.min(this.t1, Math.max(this.t0, t));
    this.decisions = []; this.outcomes = []; this.events = []; this.wrists = [];
    this.decision = this.outcome = this.perception = this.summary = this.wrist = null;
    for (const e of this.all) {
      if (e.t > this.cursor + 1e-6) continue;
      const m = e.m;
      if (m.type === "decision") { this.decision = m; this.decisions.push(m); }
      else if (m.type === "perception") this.perception = m;
      else if (m.type === "wrist") { this.wrist = m; this.wrists.push(m); }
      else if (m.type === "outcome") { this.outcome = m; this.outcomes.push(m); }
      else if (m.type === "episode_summary") { this.summary = m; this.events.push(m); }
      else if (m.type !== "scene") this.events.push(m);
    }
    this.latest = this.states[this.index(this.cursor)] ?? null;
    this.loadFrames();
    this.bump();
  }
  private index(t: number) {
    let lo = 0, hi = this.states.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (this.states[m].t <= t) lo = m; else hi = m - 1; }
    return Math.max(0, lo);
  }
  private loadFrames() {
    for (const [cam, l] of Object.entries(this.jpegs)) {
      let i = l.findIndex((f) => f.t > this.cursor);
      i = i < 0 ? l.length - 1 : Math.max(0, i - 1);
      if (!l[i] || this.lastFrame[cam] === i) continue;
      this.lastFrame[cam] = i;
      createImageBitmap(new Blob([l[i].data as BlobPart], { type: "image/jpeg" })).then((bmp) => {
        if (this.lastFrame[cam] === i) this.frames[cam] = { bmp, t: l[i].t, w: bmp.width, h: bmp.height, n: i, real: l[i].real };
      });
    }
  }
  /** Advance the cursor while playing; call once per animation frame. */
  tick(now: number) {
    const dt = this.prev ? Math.min(0.1, (now - this.prev) / 1000) : 0;
    this.prev = now;
    if (!this.playing) return;
    const c0 = this.cursor, c1 = Math.min(this.t1, c0 + dt * this.speed);
    if (this.all.some((e) => e.t > c0 && e.t <= c1)) this.seek(c1);
    else { this.cursor = c1; this.latest = this.states[this.index(c1)] ?? null; this.loadFrames(); }
    if (c1 >= this.t1) { this.playing = false; this.bump(); }
  }
  sample(): Sample | null {
    if (!this.states.length) return null;
    const i = this.index(this.cursor), a = this.states[i], c = this.states[i + 1];
    return c ? this.interp(a, c, (this.cursor - a.t) / Math.max(1e-4, c.t - a.t)) : { b: a.b, t: a.t };
  }
}

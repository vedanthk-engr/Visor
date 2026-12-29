/** Views used by several workspaces. All take a feed, so they work live and in replay. */
import { useGuard } from "../core/guard";
import { Camera, CameraOff, Eye } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Feed } from "../core/feed";
import { loadManifest, MODE_NAME, modeLock, setCameraMode, useFeed, useUi } from "../core/store";
import { type Candidate, CUBE_HEX, CUBE_INK, type Decision, type Manifest, type Status, type WristMsg } from "../core/types";
import { Badge, Bin, Cube, Empty, fmt, Tip } from "../design/ui";

export const TERM_LABEL: Record<string, string> = {
  progress: "Progress", grasp: "Grasp chance", place: "Place chance", collision: "Collision risk", drop: "Drop risk", uncertainty: "Uncertainty",
  commit: "Commitment", value: "Learned value", expert_prior: "Rule prior", boredom: "Stall penalty", info: "Information", time: "Time",
};
const PARAM: Record<string, string> = { dx: "Offset x", dy: "Offset y", dz: "Offset in height", z: "Height", speed: "Speed, share of the maximum", jaw: "Jaw opening, rad", yaw: "Wrist turn, rad" };
export const param = (k: string) => PARAM[k] ?? k.replaceAll("_", " ");
/** Log labels name cubes and bins by index. */
const spoken = (s: string) => s.replace(/cube([012])/g, (_, i) => CN[i]).replace(/ bin([012])/g, (_, i) => ` to ${CN[i]} bin`);
export const term = (k: string) => TERM_LABEL[k] ?? k.replaceAll("_", " ");
export const SOURCE: Record<string, string> = { expert: "Scripted rule", expert_var: "Rule variant", generator: "Generator" };
const KIND: Record<string, string> = { reach: "Reach", descend: "Descend", grasp: "Close jaw", lift: "Lift", carry: "Carry", place: "Lower", release: "Release", recentre: "Re-centre", nudge: "Free the cube", perturb: "Adjust", home: "Fold away", look: "Look" };

const CN = ["red", "green", "blue"];
export const inWords = (c?: Candidate) => !c ? "the next best" : `${(KIND[c.kind] ?? c.kind).toLowerCase()}${(c.cube ?? -1) >= 0 ? ` ${CN[c.cube!]}` : ""}${(c.bin ?? -1) >= 0 ? ` to the ${CN[c.bin!]} bin` : ""}`;
/** The planner's decision as a sentence, built from the same score terms as the chart below it. */
export function why(d: Decision): string {
  const by = new Map(d.candidates.map((c) => [c.id, c])), a = by.get(d.chosen), b = by.get(d.runner_up ?? -1);
  if (!a?.terms || !b?.terms) return d.reason ?? "";
  const diff = [...new Set([...Object.keys(a.terms), ...Object.keys(b.terms)])].map((k) => [k, (a.terms![k] ?? 0) - (b.terms![k] ?? 0)] as const).sort((x, y) => y[1] - x[1]);
  const [up, down] = [diff[0], diff.at(-1)!], same = inWords(a) === inWords(b), s = inWords(a);
  const m = (a.score ?? 0) - (b.score ?? 0), sign = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(2)}`;
  return `${s[0].toUpperCase()}${s.slice(1)} scored ${Math.abs(m).toFixed(2)} ${m < 0 ? "below" : "above"} ${same ? "the next best variant of the same move" : inWords(b)}.`
    + (up && up[1] > 0.005 ? ` ${term(up[0])} helped most (${sign(up[1])})` : "") + (down && down[1] < -0.05 ? `${up && up[1] > 0.005 ? "; " : " "}${term(down[0]).toLowerCase()} counted against it (${sign(down[1])}).` : up && up[1] > 0.005 ? "." : "")
    + (a.kind === "carry" && (a.bin ?? -1) >= 0 && a.bin !== a.cube ? " The arm runs only the first part of a move and then decides again, so a carry towards another bin is not where the cube ends up." : "");
}

export const Action = ({ c }: { c?: Candidate }) => c ? (
  <span className="action"><b>{KIND[c.kind] ?? c.kind}</b><Cube i={c.cube ?? -1} />{(c.bin ?? -1) >= 0 && <><span className="t3">to</span><Bin i={c.bin!} /></>}</span>
) : <span className="t3">–</span>;

/** Jaw axis, fitted outlines and offset vectors over a wrist picture (w x h canvas pixels, `q` canvas pixels per screen pixel). */
function drawWrist(g: CanvasRenderingContext2D, w: number, h: number, m: WristMsg, q: number) {
  const P = (p: number[]): [number, number] => [p[0] * w, p[1] * h], mono = `500 ${11 * q}px "JetBrains Mono Variable"`;
  for (const o of m.outlines ?? []) {
    g.beginPath(); o.uv.forEach((p, i) => g[i ? "lineTo" : "moveTo"](...P(p))); g.closePath();
    g.lineWidth = (o.kind === "bin" ? 1.25 : 2) * q; g.setLineDash(o.kind === "bin" ? [5 * q, 4 * q] : []);
    g.strokeStyle = o.kind === "bin" ? CUBE_INK[o.id] : "#fff"; g.stroke(); g.setLineDash([]);
  }
  const ax = m.axis;
  if (!ax || ax.length < 3) return;
  const [c, a, b] = ax.map(P);
  g.lineWidth = 1.5 * q; g.strokeStyle = "#3bc8ff"; g.globalAlpha = 0.9;
  g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
  const n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, u = [(b[0] - a[0]) / n, (b[1] - a[1]) / n], r = 9 * q;
  g.beginPath(); g.moveTo(c[0] - u[1] * r, c[1] + u[0] * r); g.lineTo(c[0] + u[1] * r, c[1] - u[0] * r); g.stroke(); g.globalAlpha = 1;
  // held: ring around the grasp point that fills with the confidence
  const k = m.held.indexOf(Math.max(...m.held)), p = m.held[k] ?? 0;
  if (p > 0.15) {
    g.lineWidth = 3.5 * q; g.strokeStyle = "rgb(255 255 255 / 0.25)"; g.beginPath(); g.arc(...c, 20 * q, 0, 7); g.stroke();
    g.strokeStyle = "#fff"; g.beginPath(); g.arc(...c, 20 * q, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * p); g.stroke();
  }
  m.visible.forEach((v, i) => {                                          // how far the cube is from the jaw axis
    const o = m.outlines?.find((x) => x.kind === "cube" && x.id === i);
    if (!v || !o) return;
    const e = P([o.uv.reduce((s, x) => s + x[0], 0) / o.uv.length, o.uv.reduce((s, x) => s + x[1], 0) / o.uv.length]), L = Math.hypot(e[0] - c[0], e[1] - c[1]);
    if (L < 4 * q) return;
    g.lineWidth = 1.5 * q; g.strokeStyle = "#fff"; g.beginPath(); g.moveTo(...c); g.lineTo(...e); g.stroke();
    g.fillStyle = "#fff"; g.beginPath(); g.arc(...e, 2.5 * q, 0, 7); g.fill();
    const t = `${Math.hypot(...m.offset_mm[i]).toFixed(0)} mm`;
    g.font = mono; const tw = g.measureText(t).width + 8 * q, x = Math.min(w - tw - 2, Math.max(2, (c[0] + e[0]) / 2 - tw / 2)), y = (c[1] + e[1]) / 2;
    g.fillStyle = "rgb(10 12 16 / 0.82)"; g.fillRect(x, y - 8 * q, tw, 16 * q); g.fillStyle = "#e6eaf0"; g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(t, x + 4 * q, y);
  });
}

const WKIND: Record<string, string> = { release_gate: "gate", grasp_check: "check", nudge: "check", mode_fallback: "lost" };
/** Moments in which the wrist camera changed or checked something, over the episode so far. */
function WristTimeline({ feed }: { feed: Feed }) {
  useFeed(feed);
  const ev = feed.events.filter((e) => WKIND[String(e.kind ?? e.type)] && !(e.type === "mode_fallback" && feed.events.some((x) => x.kind === "mode_fallback")));
  const shifts = feed.wrists.filter((w) => w.shift_mm?.some((x) => x > 1.5)), T = Math.max(1, feed.latest?.t ?? 0, feed.decision?.t ?? 0);
  const x = (t?: number) => `${Math.min(100, (100 * (t ?? 0)) / T)}%`;
  return <div className="wtl" aria-label="Wrist camera events"><span>Wrist events</span><span className="tr">
    {shifts.map((w, i) => <i key={`s${i}`} className="shift" style={{ left: x(w.t) }} title={`${fmt(w.t ?? 0, 1)} s  position corrected by ${fmt(Math.max(...w.shift_mm), 1)} mm`} />)}
    {ev.map((e, i) => <i key={i} className={WKIND[String(e.kind ?? e.type)]} style={{ left: x(e.t) }} title={`${fmt(e.t ?? 0, 1)} s  ${String(e.kind ?? e.type).replaceAll("_", " ")}: ${e.label ?? ""}`} />)}
  </span><span className="num">{shifts.length + ev.length}</span></div>;
}

/** The wrist camera with everything it measures, or why it is off. */
export function WristPanel({ feed, mode }: { feed: Feed; mode?: string }) {
  useFeed(feed);
  const s = useUi((x) => x.status), on = (mode ?? s.camera_mode ?? "overhead_wrist") === "overhead_wrist", lock = modeLock(s), [, tick] = useState(0);
  useEffect(() => { const t = setInterval(() => tick((x) => x + 1), 400); return () => clearInterval(t); }, []);
  if (!on && feed.live && s.station?.wrist_view) return <div className="wristp" data-testid="wrist-view"><div className="camera"><CameraView feed={feed} camera="wrist" overlay={false} /></div><p className="t3 small pad-x">Live picture for you. In this mode the robot decides from the overhead camera alone.</p></div>;
  if (!on) return (
    <div className="wristoff" data-testid="wrist-off"><CameraOff size={26} /><b>{feed.live && s.fallback ? "Wrist camera lost" : "Wrist camera off"}</b>
      <p>In {MODE_NAME.overhead_only} the robot works from the overhead picture alone, with models trained for one camera. It cannot check a grasp or a release from close up.</p>
      {feed.live && !s.external && (s.wrist_unplugged ? <p className="t3">The wrist camera is unplugged (Hardware).</p> : <button className="btn sm" disabled={!!lock} title={lock} onClick={() => setCameraMode("overhead_wrist")}><Camera />Use both cameras</button>)}</div>
  );
  const w = feed.wrist, k = w ? w.held.indexOf(Math.max(...w.held)) : -1, p = w?.held[k] ?? 0;
  const near = w ? [0, 1, 2].filter((i) => w.visible[i] && i !== (p > 0.6 ? k : -1) && Math.hypot(...w.offset_mm[i]) < 70).sort((a, b) => Math.hypot(...w.offset_mm[a]) - Math.hypot(...w.offset_mm[b]))[0] : undefined;
  return (
    <div className="wristp" data-testid="wrist-panel">
      <div className="camera"><CameraView feed={feed} camera="wrist" />
        {w && !feed.frames.wrist?.real && <div className="hud">
          {w.rim && <span title="Where the cube would come to rest if the gripper opened now"><span className={`rimv ${w.rim}`}>{w.rim === "inside" ? "Lands inside" : w.rim === "rim" ? "Lands on the rim" : "Lands outside"}</span><span className="num t2">{fmt(w.clear_mm ?? 0, 0)}<em>mm free</em></span></span>}
          {p > 0.15 && <span>Held <Cube i={k} /><span className="num">{fmt(p * 100, 0)}<em>%</em></span></span>}
          {near !== undefined && <span title="Cube to jaw axis: along the jaw, across the jaw"><Cube i={near} /><span className="num">{fmt(w.offset_mm[near][0], 1)} <em>/</em> {fmt(w.offset_mm[near][1], 1)}<em>mm</em></span></span>}
        </div>}</div>
      <WristTimeline feed={feed} />
    </div>
  );
}

/** Which cameras a candidate's target was measured with. Cyan: the wrist picture moved it. */
export function Evidence({ c, w, seen }: { c: Candidate; w?: WristMsg; seen?: boolean[] }) {
  const i = c.cube ?? -1, top = i < 0 || seen?.[i] !== false, wr = !!w && i >= 0 && (w.used[i] || (w.held[i] ?? 0) > 0.6), hot = wr && (w!.shift_mm[i] ?? 0) > 1.5;
  const say = `${top ? "Seen by the overhead camera" : "Hidden from the overhead camera"}${w ? (wr ? `; measured by the wrist camera${hot ? `, which moved it by ${fmt(w.shift_mm[i], 1)} mm` : ""}` : "; not in the wrist picture") : ""}.`;
  return <span className="evid" title={say} aria-label={say}><Eye className={top ? "on" : ""} style={{ opacity: top ? 1 : 0.35 }} />{w && <Camera className={hot ? "hot" : wr ? "on" : ""} style={{ opacity: wr ? 1 : 0.35 }} />}{hot && <span className="num hot">{fmt(w!.shift_mm[i], 1)}</span>}</span>;
}

/** A live camera image with perception drawn on top (projected from the base frame with the calibrated camera). */
/** Exclusion zone of a Mock or real run: its border, and boxes around whatever entered. */
function drawZone(g: CanvasRenderingContext2D, w: number, q: number) {
  const z = useGuard.getState().g;
  if (!z.active || !z.zone || !z.zone_picture) return;
  const k = (w / z.zone_picture.w) * z.zone_picture.scale, held = !!z.holding?.includes("zone"), h = (z.zone_picture.h * w) / z.zone_picture.w;
  g.save();
  g.strokeStyle = held ? "#ff4d5e" : "#3ddc97"; g.lineWidth = (held ? 4 : 1.5) * q; g.setLineDash(held ? [] : [8 * q, 6 * q]);
  g.strokeRect(3 * q, 3 * q, w - 6 * q, h - 6 * q); g.setLineDash([]);
  for (const b of z.zone.blobs ?? []) { g.fillStyle = "rgb(255 77 94 / 0.28)"; g.fillRect(b.x * k, b.y * k, b.w * k, b.h * k); g.lineWidth = 2 * q; g.strokeRect(b.x * k, b.y * k, b.w * k, b.h * k); }
  g.restore();
}

/** Panel title of a camera: says when the picture is the twin's although the arm is real. */
export const camTitle = (s: Status, k: "overhead" | "wrist") => `${k === "wrist" ? "Wrist" : "Overhead"} camera${s.source !== "arm" ? "" : s.live_cameras?.[k]?.real ? " (real)" : " (virtual)"}`;

export function CameraView({ feed, camera, overlay = true, showPaths = true, label }: { feed: Feed; camera: "overhead" | "wrist"; overlay?: boolean; showPaths?: boolean; label?: string }) {
  const ref = useRef<HTMLCanvasElement>(null), [has, setHas] = useState(false), man = useRef<Manifest | null>(null);
  useEffect(() => { loadManifest().then((m) => { man.current = m; }); }, []);
  useEffect(() => {
    let raf = 0, seen: unknown = null, wr: unknown = null, dec: unknown = null, per: unknown = null, sized = "", zon: unknown = null;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const f = feed.frames[camera], c = ref.current;
      if (!f || !c) return;
      if (!has) setHas(true);
      const size = `${c.clientWidth}x${c.clientHeight}`;
      if (f.bmp === seen && feed.decision === dec && feed.perception === per && feed.wrist === wr && size === sized && (camera !== "overhead" || useGuard.getState().g === zon)) return;
      zon = useGuard.getState().g;
      seen = f.bmp; dec = feed.decision; per = feed.perception; wr = feed.wrist; sized = size;
      if (c.width !== f.w) { c.width = f.w; c.height = f.h; }
      const g = c.getContext("2d")!;
      try { g.drawImage(f.bmp, 0, 0, f.w, f.h); } catch { return; }                 // the bitmap was replaced mid-frame
      if (f.real) return;                                                          // the overlays belong to the virtual cubes
      if (camera === "overhead" && overlay && feed.live) drawZone(g, f.w, f.w / Math.max(120, Math.min(c.clientWidth || f.w, (c.clientHeight || f.h) * (f.w / f.h))));
      const m = man.current, p = feed.perception;
      if (camera === "wrist") { if (overlay && feed.wrist) drawWrist(g, f.w, f.h, feed.wrist, Math.max(1, f.w / Math.max(120, Math.min(c.clientWidth || f.w, (c.clientHeight || f.h) * (f.w / f.h))))); return; }
      if (camera !== "overhead" || !overlay || !m || !p || p.base_pose?.length !== 3 || Math.abs(f.w / f.h - (feed.live && useUi.getState().status.camera_view ? useUi.getState().status.camera_view!.w / useUi.getState().status.camera_view!.h : m.overhead.w / m.overhead.h)) > 0.02) return;   // older runs: other camera
      const cam = (feed.live && useUi.getState().status.camera_view) || m.overhead, k = f.w / cam.w, b = p.base_pose, co = Math.cos(b[2]), si = Math.sin(b[2]);
      const px = (q: ArrayLike<number>): [number, number] => {
        const w = [b[0] + co * q[0] - si * q[1] - cam.pos[0], b[1] + si * q[0] + co * q[1] - cam.pos[1], q[2] - cam.pos[2]];
        const R = cam.R, x = R[0][0] * w[0] + R[1][0] * w[1] + R[2][0] * w[2], y = R[0][1] * w[0] + R[1][1] * w[1] + R[2][1] * w[2], z = R[0][2] * w[0] + R[1][2] * w[1] + R[2][2] * w[2];
        const X = x / -z, Y = y / z, d = 1 + (cam.dist?.[0] ?? 0) * (X * X + Y * Y);
        return [(cam.cx + cam.fx * X * d) * k, (cam.cy + cam.fy * Y * d) * k];
      };
      const fit = Math.min(c.clientWidth || f.w, (c.clientHeight || f.h) * (f.w / f.h)), q1 = f.w / Math.max(120, fit);   // canvas pixels per screen pixel
      g.lineWidth = 1.5 * q1; g.font = `500 ${11 * q1}px "Inter Variable"`;
      p.cubes.forEach((q, i) => {
        const yaw = q.yaw ?? 0, h = 0.0155, z = q.pos[2] + 0.0125;
        g.beginPath();
        for (let j = 0; j < 4; j++) { const a = yaw + Math.PI / 4 + (j * Math.PI) / 2; g[j ? "lineTo" : "moveTo"](...px([q.pos[0] + h * Math.SQRT2 * Math.cos(a), q.pos[1] + h * Math.SQRT2 * Math.sin(a), z])); }
        g.closePath();
        g.setLineDash(q.visible ? [] : [6, 5]);
        g.strokeStyle = "#fff"; g.stroke(); g.setLineDash([]);
        const [u, v] = px([q.pos[0], q.pos[1], z]), t = q.held ? "held" : q.sorted ? "sorted" : q.visible ? "" : "remembered";
        if (t) { const w = g.measureText(t).width + 8 * q1, y = v - 0.75 * 25 * (f.w / 960) - 12 * q1; g.fillStyle = "rgb(10 12 16 / 0.82)"; g.fillRect(u - w / 2, y - 8 * q1, w, 16 * q1); g.fillStyle = "#e6eaf0"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(t, u, y); }
      });
      if (showPaths) for (const u of [...(feed.decision?.futures ?? [])].reverse()) for (let i = 0; i < 3; i++) {
        const pts = (u.cube_traj ?? []).map((t) => px(t[i]));
        if (pts.length < 2 || Math.hypot(pts[0][0] - pts.at(-1)![0], pts[0][1] - pts.at(-1)![1]) < 6) continue;
        g.beginPath(); pts.forEach((q, j) => g[j ? "lineTo" : "moveTo"](...q));
        const top = u.candidate_id === feed.decision?.chosen;
        g.strokeStyle = top ? "#fff" : CUBE_INK[i]; g.globalAlpha = top ? 1 : 0.6; g.stroke(); g.globalAlpha = 1;
        g.beginPath(); g.arc(pts.at(-1)![0], pts.at(-1)![1], 5, 0, 7); g.fillStyle = CUBE_HEX[i]; g.fill(); g.strokeStyle = "#fff"; g.stroke();
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [feed, camera, overlay, showPaths, has]);
  return (
    <div className="camera">
      <canvas ref={ref} role="img" aria-label={`${camera} camera`} style={{ visibility: has ? "visible" : "hidden" }} />
      {!has && <Empty title="No camera image yet">{feed.live ? "Start an episode to see the cameras." : "This run has no recorded frames."}</Empty>}
      {label && has && <span className="camlabel">{label}</span>}
    </div>
  );
}

/** Score terms of the chosen action next to the runner-up, with the difference that decided it. */
export function Waterfall({ d, a, b, vs = "Runner-up" }: { d: Decision; a?: Candidate; b?: Candidate; vs?: string }) {
  if (!a?.terms || !Object.keys(a.terms).length) return <Empty title="No scores">{d.mode === "full" ? "This step had no scored alternatives." : "This controller does not score actions, so there is nothing to compare."}</Empty>;
  const keys = [...new Set([...Object.keys(a.terms), ...Object.keys(b?.terms ?? {})])].filter((k) => Math.abs(a.terms![k] ?? 0) > 5e-4 || Math.abs(b?.terms?.[k] ?? 0) > 5e-4)
    .sort((x, y) => Math.abs((a.terms![y] ?? 0) - (b?.terms?.[y] ?? 0)) - Math.abs((a.terms![x] ?? 0) - (b?.terms?.[x] ?? 0)));
  const m = Math.max(0.05, ...keys.flatMap((k) => [Math.abs(a.terms![k] ?? 0), Math.abs(b?.terms?.[k] ?? 0)]));
  const Bar = ({ v, cls }: { v: number; cls: string }) => <i className={cls} style={{ left: `${50 + Math.min(0, (50 * v) / m)}%`, width: `${(50 * Math.abs(v)) / m}%` }} />;
  return (
    <div className="waterfall">
      <div className="head"><span>Score term</span><span className="keys"><span><i className="a" />Chosen</span>{b && <span><i className="b" />{vs}</span>}</span><span className="r">Difference</span></div>
      {keys.map((k) => {
        const x = a.terms![k] ?? 0, y = b?.terms?.[k] ?? 0;
        return <div key={k}><span>{term(k)}</span><span className="bars2"><Bar v={x} cls="a" />{b && <Bar v={y} cls="b" />}</span><span className={`num r ${x - y > 0.005 ? "ok" : x - y < -0.005 ? "danger" : "t3"}`}>{x - y >= 0 ? "+" : "−"}{Math.abs(x - y).toFixed(2)}</span></div>;
      })}
      <div className="total"><span>Total</span><span className="num">{fmt(a.score ?? NaN, 2)}{b && <em>against {fmt(b.score ?? NaN, 2)}</em>}</span><span className="num r">{b ? `+${fmt((a.score ?? 0) - (b.score ?? 0), 2)}` : ""}</span></div>
    </div>
  );
}

const PK = [["p_grasp", "Grasp"], ["p_place", "Place"], ["p_collision", "Collision"], ["p_drop", "Drop"]] as const;
export const Chances = ({ c }: { c?: Candidate }) => (
  <div className="chances">{PK.map(([k, l]) => { const v = c?.[k] ?? 0; return (
    <div key={k}><span className="t3">{l}</span><span className="num">{c ? fmt(v * 100, 0) : "–"}<em>%</em></span><div className="gauge"><i style={{ width: `${v * 100}%`, background: (k === "p_collision" || k === "p_drop") && v > 0.3 ? "var(--danger)" : undefined }} /></div></div>); })}
  </div>
);

const sayNote = (n: string) => { const t = spoken(n); return t[0].toUpperCase() + t.slice(1); };
/** How the wrist picture changed this decision, if it did. */
export const WristWhy = ({ d }: { d: Decision }) => d.why ? <p className="reason wristwhy" data-testid="wrist-why"><Badge tone="info">Wrist camera</Badge> {d.why.split("; ").map(sayNote).join(". ")}.</p> : null;

/** What was decided, why, and how it compares. */
export function DecisionSummary({ feed }: { feed: Feed }) {
  useFeed(feed);
  const d = feed.decision, running = useUi((x) => x.status.state === "running");
  if (!d && feed.live && running) return <Empty title="Looking at the table">The first decision follows as soon as the robot knows where the cubes are.</Empty>;
  if (!d) return <Empty title="No decision yet">{feed.live ? "Press Start. Each decision scores about 80 candidate actions by the future the world model predicts for them." : "Move the timeline to a decision."}</Empty>;
  const by = new Map(d.candidates.map((c) => [c.id, c])), a = by.get(d.chosen), b = by.get(d.runner_up), ex = d.candidates.find((c) => c.source === "expert");
  return (
    <div className="decision">
      <div className="top"><Action c={a} />
        <Tip text={a?.source === "expert" ? "The world model agreed with the scripted rule's proposal." : ex ? "The world model preferred another action over the scripted rule's proposal." : "No scripted proposal was available for this decision."}>
          <span className="badges">{a?.source === "expert" ? <Badge>Agrees with rule</Badge> : ex ? <Badge tone="info">Overrode rule</Badge> : null}</span></Tip>
        <span className="num t2 end">#{d.step ?? 0}</span></div>
      <p className="reason">{why(d)}</p>
      <WristWhy d={d} />
      <Chances c={a} />
      <Waterfall d={d} a={a} b={b} />
    </div>
  );
}

/** Prediction error against its threshold, over the last decisions. */
export function SurpriseMeter({ feed }: { feed: Feed }) {
  useFeed(feed);
  const o = feed.outcome, last = feed.outcomes.slice(-48), thr = (o?.threshold_m ?? 0.02) * 1000;
  const e = (o?.prediction_error_m ?? 0) * 1000, m = Math.max(thr * 1.5, ...last.map((x) => Math.min(80, (x.prediction_error_m ?? 0) * 1000)));
  if (!o) return <Empty title="No prediction checked yet">After every action the predicted cube positions are compared with what the camera sees.</Empty>;
  return (
    <div className="surprise">
      <div className="big"><span className={`num ${o.surprise ? "danger" : ""}`}>{fmt(e, 1)}<em>mm</em></span><span className="t2">{o.surprise ? "Surprise: the world did not follow the prediction. Looking again and replanning." : "The world followed the prediction."}</span></div>
      <div className="strip" role="img" aria-label={`Prediction error of the last ${last.length} decisions`}>
        <u style={{ bottom: `${(100 * thr) / m}%` }} />
        {last.map((x, i) => <i key={i} className={x.surprise ? "s" : ""} style={{ height: `${Math.max(2, (100 * Math.min(m, (x.prediction_error_m ?? 0) * 1000)) / m)}%` }} />)}
      </div>
      <div className="foot t3"><span>Last {last.length} decisions</span><span>Surprise above <span className="num">{fmt(thr, 1)}<em>mm</em></span></span></div>
    </div>
  );
}

/** Twin Divergence Monitor: is the twin still a faithful copy of the arm and the table?  Two signals:
 *  joint tracking (commanded against measured joint angles, median over the last 2 s: a blocked arm or a slipping servo;
 *  amber above 10 deg, red above 16 deg: free motion in sim has p99 8 deg, p99.9 15 deg, results/v5/perf/tracking_probe_*.json)
 *  and model tracking (surprise rate and median prediction error over the last 8 decisions: the world stopped following
 *  the world model: camera moved, lighting, an object the model never saw). */
export function TwinDivergence({ feed }: { feed: Feed }) {
  useFeed(feed);
  const buf = useRef<{ t: number; e: number }[]>([]);
  const state = useUi((x) => x.status.state), live = state === "running" || state === "paused";
  const b = feed.latest?.b, L = feed.layout;
  let jointNow = 0;
  if (!live) buf.current = [];                 // between runs the command is not meaningful: judge only a live run
  else if (b && L) {
    const q = feed.field(b, "q"), c = feed.field(b, "ctrl");
    for (let j = 0; j < 5; j++) jointNow = Math.max(jointNow, Math.abs(q[j] - c[j]));
    const t = feed.latest!.t, B = buf.current;
    if (!B.length || t > B[B.length - 1].t) B.push({ t, e: (jointNow * 180) / Math.PI });
    else if (t < B[B.length - 1].t) buf.current = [{ t, e: (jointNow * 180) / Math.PI }];
    while (buf.current.length && buf.current[0].t < t - 2) buf.current.shift();
  }
  const es = buf.current.map((x) => x.e).sort((a, z) => a - z), joint = es.length ? es[Math.floor(es.length / 2)] : 0;
  const last = feed.outcomes.slice(-8), thr = (feed.outcome?.threshold_m ?? 0.02) * 1000;
  const errs = last.map((o) => (o.prediction_error_m ?? 0) * 1000).sort((a, z) => a - z), med = errs.length ? errs[Math.floor(errs.length / 2)] : 0;
  const surprises = last.filter((o) => o.surprise).length;
  const jl = joint > 16 ? 2 : joint > 10 ? 1 : 0, ml = last.length >= 4 && (surprises >= 4 || med > thr) ? 2 : surprises >= 2 || med > 0.6 * thr ? 1 : 0;
  // lock-step twin (real / Mock arm only): twin replayed the sent commands; divergence of the arm links and the cubes
  const tw = [...feed.outcomes].reverse().find((o) => o.twin_link_mm?.length), twLink = tw ? Math.max(...tw.twin_link_mm!) : 0;
  const twCube = tw ? Math.max(0, ...tw.twin_cube_mm!.filter((x): x is number => x != null)) : 0;
  const tl = !tw ? 0 : twCube > 40 || twLink > 30 ? 2 : twCube > 20 || twLink > 15 ? 1 : 0;
  const lvl = Math.max(jl, ml, tl);
  const [word, tone] = ([["In step", "ok"], ["Drifting", "warn"], ["Diverged", "danger"]] as const)[lvl];
  const advice = lvl === 0 ? "Arm follows its commands; table follows the predictions." :
    tl > Math.max(jl, ml) ? "The lock-step twin and the measured arm/table disagree: a push, a slip, or a calibration drift." :
    jl >= ml ? "The arm lags its commands: blocked, or a servo slips. Pause if it is pushing." :
      "The table stopped following the predictions: camera moved, light, or a stray object?";
  if (!b || !live) return <Empty title="Judged during a run">Compares the arm with its commands and the table with the predictions while an episode runs.</Empty>;
  return (
    <div className={`divergence ${tone}`} data-testid="divergence" data-level={lvl}>
      <div className="dv-head"><b>{word}</b><span className="t2">{advice}</span></div>
      <div className="dv-sig">
        <span>Joint tracking</span><span className={`num ${["", "warn", "danger"][jl]}`}>{fmt(joint, 1)}°</span>
        <div className="dv-bar"><i style={{ width: `${Math.min(100, (100 * joint) / 20)}%` }} className={["ok", "warn", "danger"][jl]} /><u style={{ left: "50%" }} /><u style={{ left: "80%" }} /></div>
        {tw && <><span>Lock-step twin</span><span className={`num ${["", "warn", "danger"][tl]}`}>arm {fmt(twLink, 0)} mm · cubes {tw.twin_cube_mm!.map((x) => (x == null ? "–" : fmt(x, 0))).join(" / ")} mm</span>
          <div className="dv-bar"><i style={{ width: `${Math.min(100, (100 * Math.max(twCube, twLink)) / 50)}%` }} className={["ok", "warn", "danger"][tl]} /><u style={{ left: "40%" }} /><u style={{ left: "80%" }} /></div></>}
        <span>Model tracking</span><span className={`num ${["", "warn", "danger"][ml]}`}>{fmt(med, 1)} mm · {surprises}/{last.length}</span>
        <div className="dv-bar"><i style={{ width: `${Math.min(100, (100 * med) / (1.5 * thr))}%` }} className={["ok", "warn", "danger"][ml]} /><u style={{ left: `${100 * 0.6 / 1.5}%` }} /><u style={{ left: `${100 / 1.5}%` }} /></div>
      </div>
      <div className="foot t3"><span>median of the last 2 s / last 8 decisions</span> <span>· surprise above {fmt(thr, 1)} mm</span></div>
    </div>
  );
}

/** Seconds of sim time with one mark per notable event. */
export function EventList({ feed, n = 30 }: { feed: Feed; n?: number }) {
  useFeed(feed);
  const ev = useMemo(() => feed.events.filter((e) => e.kind !== "episode_start").slice(-n).reverse(), [feed.version, n]);
  if (!ev.length) return <Empty title="No events yet" />;
  const tone = (e: (typeof ev)[number]) => (e.type === "safety" || e.kind === "disturbed" ? "warn" : ["surprise", "estop", "drop"].includes(String(e.kind)) ? "danger" : e.kind === "place" || (e.kind === "episode_end" && e.label === "success") ? "ok" : undefined);
  return <ol className="log pad">{ev.map((e, i) => <li key={ev.length - i}><span className="num t3">{fmt(e.t ?? 0, 1)}<em>s</em></span><Badge tone={tone(e)}>{String(e.kind ?? "summary").replaceAll("_", " ")}</Badge><span className="t2">{e.type === "episode_summary" ? `${e.cubes_correct}/3 sorted, ${fmt(e.time_s as number, 0)} s` : spoken(String(e.label ?? e.detail ?? ""))}</span></li>)}</ol>;
}

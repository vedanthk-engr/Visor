import { Download, Pause, Play, SkipBack, SkipForward, SplitSquareHorizontal, X } from "lucide-react";
import { type PointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "../core/notify";
import { ReplayFeed } from "../core/feed";
import { go, MODE_NAME, useFeed, useLive, useUi } from "../core/store";
import type { CameraMode } from "../core/types";
import { Badge, type Col, Empty, fmt, Panel, Seg, Table } from "../design/ui";
import { CONDITIONS, MODES } from "../shell/labels";
import { Split } from "../shell/Split";
import type { TwinEngine } from "../twin/engine";
import { TwinView } from "../twin/TwinView";
import { useApi } from "./api";
import { ModelView } from "./Model";
import { PlannerView } from "./Planner";
import { CameraView, DecisionSummary, EventList, SurpriseMeter, WristPanel } from "./shared";
import { TelemetryView } from "./Telemetry";

interface Run { run: string; bytes: number; mtime: number; live: boolean; source: string; condition: string; seed: number; mode: string; disturb: string; camera_mode?: string | null; pack?: string | null }
const name = (l: [string, string][], k: string) => l.find(([a]) => a === k)?.[1] ?? k;

const cams = (m?: string | null) => MODE_NAME[m as CameraMode] ?? "v3, depth camera";

function Browser({ onOpen, title }: { onOpen: (r: string) => void; title: string }) {
  const [cm, setCm] = useState<"all" | CameraMode>("all");
  const { data, error, reload } = useApi<Run[]>("/api/runs"), [q, setQ] = useState("");
  const rows = useMemo(() => (data ?? []).filter((r) => !r.live && (cm === "all" || r.camera_mode === cm) && `${r.run} ${name(CONDITIONS, r.condition)} ${name(MODES, r.mode)} ${r.disturb} ${r.seed}`.toLowerCase().includes(q.toLowerCase())), [data, q, cm]);
  const cols: Col<Run>[] = [
    { key: "mtime", label: "Recorded", get: (r) => new Date(r.mtime * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }), sort: (r) => r.mtime }, { key: "condition", label: "Scenario", get: (r) => name(CONDITIONS, r.condition), sort: (r) => r.condition },
    { key: "seed", label: "Seed", num: true, get: (r) => r.seed, sort: (r) => r.seed }, { key: "mode", label: "Controller", get: (r) => name(MODES, r.mode), sort: (r) => r.mode }, { key: "camera_mode", label: "Cameras", get: (r) => cams(r.camera_mode), sort: (r) => r.camera_mode ?? "" }, { key: "source", label: "Source", get: (r) => (r.source === "arm" ? "Real arm, virtual cubes" : r.source === "mock" ? "Mock rig" : "Twin"), sort: (r) => r.source },
    { key: "disturb", label: "Disturbance", get: (r) => r.disturb?.replaceAll("_", " ") || "–" }, { key: "bytes", label: "Size", num: true, get: (r) => `${fmt(r.bytes / 1e6, 1)} MB`, sort: (r) => r.bytes }];
  return <Panel title={title} sub={data ? `${rows.length}` : ""} actions={<><Seg label="Camera mode" value={cm} onChange={setCm} options={[{ value: "all", label: "All" }, { value: "overhead_wrist", label: MODE_NAME.overhead_wrist }, { value: "overhead_only", label: MODE_NAME.overhead_only }]} /><input className="field" placeholder="Filter by scenario, seed, controller" aria-label="Filter runs" value={q} onChange={(e) => setQ(e.target.value)} style={{ width: 260 }} /><button className="btn sm" onClick={reload}>Refresh</button></>}>
    {error ? <Empty title="The run list could not be loaded">Error {error}. Check that the runtime is running.</Empty> : !data ? <Empty title="Loading" /> : rows.length ? <div data-testid="runs"><Table cols={cols} rows={rows} rowKey={(r) => r.run} onRow={(r) => onOpen(r.run)} initial={["mtime", -1]} /></div> : <Empty title="No recorded runs">{q ? "Nothing matches the filter." : "Every episode started from this app is recorded automatically."}</Empty>}
  </Panel>;
}

function Timeline({ feed, range, setRange }: { feed: ReplayFeed; range: [number, number] | null; setRange: (r: [number, number] | null) => void }) {
  const ref = useRef<HTMLDivElement>(null), head = useRef<HTMLElement>(null), lab = useRef<HTMLSpanElement>(null), drag = useRef<number | null>(null);
  const L = feed.t1 - feed.t0 || 1, pos = (t: number) => `${(100 * (t - feed.t0)) / L}%`, at = (e: PointerEvent) => { const r = ref.current!.getBoundingClientRect(); return feed.t0 + (Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))) * L; };
  useLive(() => { if (head.current) head.current.style.left = pos(feed.cursor); if (lab.current) lab.current.textContent = `${feed.cursor.toFixed(2)} / ${feed.t1.toFixed(1)}`; });
  const tone = (m: any) => (m.type === "outcome" || ["drop", "estop"].includes(m.kind) ? "danger" : m.type === "safety" || String(m.kind).startsWith("distur") ? "warn" : m.kind === "place" ? "ok" : "");
  return (
    <div className="timeline">
      <span className="num" ref={lab} />
      <div className="track" ref={ref} role="slider" tabIndex={0} aria-label="Time" aria-valuemin={feed.t0} aria-valuemax={feed.t1} aria-valuenow={feed.cursor} data-testid="timeline"
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); if (e.shiftKey) { drag.current = at(e); setRange(null); } else { drag.current = null; feed.seek(at(e)); } }}
        onPointerMove={(e) => { if (!e.buttons) return; if (drag.current !== null) { const t = at(e); setRange([Math.min(drag.current, t), Math.max(drag.current, t)]); } else feed.seek(at(e)); }}
        onKeyDown={(e) => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (d) { e.preventDefault(); feed.seek(feed.cursor + d * (e.shiftKey ? 1 : 0.05)); } }}>
        {feed.steps.map((s) => <i key={s.i} className="stepm" style={{ left: pos(s.t) }} />)}
        {range && <b style={{ left: pos(range[0]), width: `calc(${pos(range[1])} - ${pos(range[0])})` }} />}
        {feed.markers.map((m) => <i key={m.i} className={`mk ${tone(m.m)}`} style={{ left: pos(m.t) }} title={`${m.t.toFixed(1)} s  ${m.m.type === "outcome" ? "surprise" : m.m.kind} ${m.m.label ?? m.m.detail ?? ""}`} />)}
        <em ref={head} />
      </div>
    </div>
  );
}

const TABS = [{ value: "twin", label: "Twin" }, { value: "planner", label: "Planner" }, { value: "model", label: "World model" }, { value: "telemetry", label: "Telemetry" }] as const;

function Player({ a, b, onClose, onCompare, onCloseB, onTwin }: { a: ReplayFeed; b: ReplayFeed | null; onClose: () => void; onCompare: () => void; onCloseB: () => void; onTwin?: () => void }) {
  useFeed(a);
  const [tab, setTab] = useState<(typeof TABS)[number]["value"]>("twin"), [speed, setSpeed] = useState(1), [range, setRange] = useState<[number, number] | null>(null), [rec, setRec] = useState(false), eng = useRef<TwinEngine | null>(null);
  const [, force] = useState(0), play = (on: boolean) => { if (on && a.cursor >= a.t1) a.seek(a.t0); a.playing = on; force((x) => x + 1); };
  useEffect(() => {
    let raf = 0;
    const f = (n: number) => { raf = requestAnimationFrame(f); a.speed = speed; a.tick(n); if (b) { const t = b.t0 + (a.cursor - a.t0); if (Math.abs(t - b.cursor) > 1e-3) { b.playing = false; b.seek(t); } } };
    raf = requestAnimationFrame(f);
    return () => cancelAnimationFrame(raf);
  }, [a, b, speed]);
  const step = (d: number) => { const s = a.steps, k = d > 0 ? s.find((x) => x.t > a.cursor + 1e-3) : [...s].reverse().find((x) => x.t < a.cursor - 1e-3); if (k) { a.playing = false; a.seek(k.t); } };
  useEffect(() => {
    const on = (e: KeyboardEvent) => { if (/INPUT|SELECT|TEXTAREA/.test((e.target as HTMLElement).tagName) || e.ctrlKey) return; if (e.key === " " && !e.shiftKey) { e.preventDefault(); play(!a.playing); } else if (e.key === ",") step(-1); else if (e.key === ".") { step(1); e.stopImmediatePropagation(); } };
    window.addEventListener("keydown", on, true);
    return () => window.removeEventListener("keydown", on, true);
  }, [a]);
  /** Records the twin canvas while the selected range plays. */
  const clip = async () => {
    const cv = eng.current?.r.domElement, [t0, t1] = range ?? [Math.max(a.t0, a.cursor - 4), Math.min(a.t1, a.cursor + 4)];
    if (!cv || !("MediaRecorder" in window)) { toast.error("This browser cannot record the twin."); return; }
    const type = ["video/mp4;codecs=avc1.640028", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t))!;
    // H.264 needs even sizes and at most 1080p: record a copy that the engine fills right after each frame
    const k = Math.min(1, 1920 / cv.width, 1080 / cv.height), out = document.createElement("canvas"), g = out.getContext("2d")!;
    out.width = 2 * Math.round((cv.width * k) / 2); out.height = 2 * Math.round((cv.height * k) / 2);
    eng.current!.onFrame = () => g.drawImage(cv, 0, 0, out.width, out.height);
    const r = new MediaRecorder(out.captureStream(30), { mimeType: type, videoBitsPerSecond: 8e6 }), parts: Blob[] = [];
    r.ondataavailable = (e) => { if (e.data.size) parts.push(e.data); };
    const done = new Promise<void>((res) => { r.onstop = () => res(); });
    setRec(true); a.seek(t0); play(true); r.start(500);
    await new Promise<void>((res) => { const t = setInterval(() => { if (a.cursor >= t1 || !a.playing) { clearInterval(t); res(); } }, 30); });
    play(false); r.stop(); await done; setRec(false); eng.current && (eng.current.onFrame = null);
    if (!parts.length) { toast.error("The browser produced an empty video. Try a smaller window."); return; }
    const u = URL.createObjectURL(new Blob(parts, { type })), l = document.createElement("a");
    l.href = u; l.download = `${a.meta.run_id}_${t0.toFixed(1)}-${t1.toFixed(1)}s.${type.includes("mp4") ? "mp4" : "webm"}`; l.click(); setTimeout(() => URL.revokeObjectURL(u), 5000);
    toast.success(`Clip saved: ${fmt(t1 - t0, 1)} s`);
  };
  const title = (f: ReplayFeed) => `${name(CONDITIONS, f.meta.condition)} ${f.meta.seed} · ${f.meta.camera_mode ? `${cams(f.meta.camera_mode)}${f.meta.mode === "full" ? "" : `, ${name(MODES, f.meta.mode)}`}` : name(MODES, f.meta.mode)}`;
  const End = ({ f }: { f: ReplayFeed }) => { const e = f.all.find((x) => x.m.type === "episode_summary")?.m; return e ? <Badge tone={e.success ? "ok" : "danger"}>{e.cubes_correct}/3 sorted in {fmt(e.time_s, 0)} s</Badge> : <Badge tone="warn">ended early</Badge>; };
  return (
    <div className="player">
      <div className="pbar"><button className="btn sm" onClick={onClose}>All runs</button><b>{title(a)}</b><End f={a} /><Seg label="View" value={tab} onChange={setTab} options={[...TABS]} /><span className="grow" />
        {b ? <button className="btn sm" onClick={onCloseB}><X />End comparison</button> : <>{onTwin && <button className="btn sm" onClick={onTwin} data-testid="other-mode" title="The same scene recorded in the other camera mode">Same scene, other mode</button>}<button className="btn sm" onClick={onCompare}><SplitSquareHorizontal />Compare with…</button></>}
        <button className="btn sm" onClick={clip} disabled={rec || tab !== "twin"} title="Shift-drag on the timeline to choose the range" data-testid="clip"><Download />{rec ? "Recording" : range ? `Export ${fmt(range[1] - range[0], 1)} s` : "Export 8 s"}</button></div>
      <div className="pmain">
        {tab === "twin" ? (b ? <Split id="replay-ab" sizes={[50, 50]}>{[a, b].map((f, i) => <Split key={i} id={`replay-ab${i}`} dir="col" sizes={[66, 34]}><Panel title={`${"AB"[i]}: ${title(f)}`} actions={<End f={f} />} fit><TwinView feed={f} ref={i ? undefined : eng} /></Panel><Panel title="Decision" pad><DecisionSummary feed={f} /></Panel></Split>)}</Split>
          : <Split id="replay-1" sizes={[64, 36]}><Panel title="Twin" fit><TwinView feed={a} ref={eng} /></Panel><Split id="replay-r" dir="col" sizes={[34, 40, 26]}>{a.meta.camera_mode === "overhead_wrist" ? <Split id="replay-cams" sizes={[50, 50]}><Panel title="Overhead camera" fit><CameraView feed={a} camera="overhead" /></Panel><Panel title="Wrist camera" fit><WristPanel feed={a} mode="overhead_wrist" /></Panel></Split> : <Panel title="Overhead camera" fit><CameraView feed={a} camera="overhead" /></Panel>}<Panel title="Decision" pad><DecisionSummary feed={a} /></Panel><Split id="replay-rb" sizes={[50, 50]}><Panel title="Surprise" pad><SurpriseMeter feed={a} /></Panel><Panel title="Events"><EventList feed={a} /></Panel></Split></Split></Split>)
          : tab === "planner" ? <PlannerView feed={a} /> : tab === "model" ? <ModelView feed={a} /> : <TelemetryView feed={a} />}
      </div>
      <div className="transport">
        <button className="btn icon" aria-label="Previous decision (,)" title="Previous decision (,)" onClick={() => step(-1)}><SkipBack /></button>
        <button className="btn icon primary" aria-label={a.playing ? "Pause" : "Play"} onClick={() => play(!a.playing)} data-testid="play">{a.playing ? <Pause /> : <Play />}</button>
        <button className="btn icon" aria-label="Next decision (.)" title="Next decision (.)" onClick={() => step(1)}><SkipForward /></button>
        <select className="field num" aria-label="Playback speed" value={speed} onChange={(e) => setSpeed(+e.target.value)}>{[0.25, 0.5, 1, 2, 4, 8].map((v) => <option key={v} value={v}>{v}×</option>)}</select>
        <Timeline feed={a} range={range} setRange={setRange} />
      </div>
    </div>
  );
}

export default function Replay() {
  const [a, setA] = useState<ReplayFeed | null>(null), [b, setB] = useState<ReplayFeed | null>(null), [pick, setPick] = useState(false), [load, setLoad] = useState<number | null>(null), set = useUi((s) => s.set), { data: all } = useApi<Run[]>("/api/runs");
  const open = async (run: string, asB = pick) => {
    setLoad(0);
    try { const f = await ReplayFeed.load(run, setLoad); if (!f.states.length) throw new Error("This run ended before the scene was set, so there is nothing to replay."); if (asB) { setB(f); setPick(false); } else { setA(f); set({ replayRun: run }); } }
    catch (e) { toast.error((e as Error).message); }
    setLoad(null);
  };
  useEffect(() => { const r = new URLSearchParams(location.hash.split("?")[1]).get("run"); if (r) open(r); return () => set({ replayRun: null }); }, []);
  if (load !== null) return <Empty title={`Loading the run, ${Math.round(load * 100)} %`} />;
  const m = a?.meta, twin = m?.camera_mode && all?.find((r) => !r.live && r.seed === m.seed && r.condition === m.condition && r.mode === m.mode && r.source === m.source && (r.disturb || "") === (m.disturb || "") && r.camera_mode && r.camera_mode !== m.camera_mode);
  if (a && !pick) return <Player a={a} b={b} onClose={() => { setA(null); setB(null); set({ replayRun: null }); go("replay"); }} onCompare={() => setPick(true)} onCloseB={() => setB(null)} onTwin={twin ? () => open(twin.run, true) : undefined} />;
  return <Browser title={pick ? "Choose the run to compare with" : "Recorded runs"} onOpen={(r) => open(r)} />;
}

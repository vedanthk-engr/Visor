import { Plus, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { type Feed, SIGNALS } from "../core/feed";
import { ang, live, loadManifest, useUi } from "../core/store";
import { JOINTS, type Manifest } from "../core/types";
import { Chart, fmt, INK, Live, LiveBar, loadTone, Panel, Seg, Spark } from "../design/ui";
import { Split } from "../shell/Split";

const kinds = (): Record<string, { label: string; unit: string; k: number; digits: number }> => ({
  q: { label: "Position", unit: ang().u.trim(), k: ang().k, digits: 1 }, ctrl: { label: "Command", unit: ang().u.trim(), k: ang().k, digits: 1 }, qd: { label: "Velocity", unit: `${ang().u.trim()}/s`, k: ang().k, digits: 0 },
  load: { label: "Load", unit: "%", k: 100, digits: 0 }, current: { label: "Current", unit: "A", k: 1, digits: 2 }, temperature: { label: "Temperature", unit: "°C", k: 1, digits: 1 }, voltage: { label: "Voltage", unit: "V", k: 1, digits: 2 },
});
const OTHER: Record<string, [string, string, number]> = { rtf: ["Real-time factor", "", 1], late_ms: ["Control jitter", "ms", 1], pause_ms: ["Pause between actions", "ms", 1], ncon: ["Contact points", "", 1], jaw_mm: ["Jaw gap", "mm", 1] };
export function describe(s: string): { name: string; unit: string; k: number } {
  const [a, b] = s.split("."), KINDS = kinds();
  if (KINDS[a]) return { name: `${JOINTS[+b]} ${KINDS[a].label.toLowerCase()}`, unit: KINDS[a].unit, k: KINDS[a].k };
  if (a === "grasp") return { name: `Grasp point ${"xyz"[+b]}`, unit: "mm", k: 1000 };
  if (a.startsWith("cube")) return { name: `${["Red", "Green", "Blue"][+a[4]]} cube ${b}`, unit: "mm", k: 1000 };
  return { name: OTHER[s][0], unit: OTHER[s][1], k: OTHER[s][2] };
}
const PRESETS: [string, string[][]][] = [
  ["Tracking", [["q.0", "ctrl.0"], ["q.1", "ctrl.1"], ["q.2", "ctrl.2"]]], ["Effort", [["load.0", "load.1", "load.2", "load.3"], ["current.1", "current.2", "current.5"], ["temperature.1", "temperature.2", "temperature.5"]]],
  ["Grasp", [["jaw_mm"], ["grasp.2", "cube0.z", "cube1.z", "cube2.z"], ["load.5"]]], ["Runtime", [["rtf"], ["late_ms"], ["pause_ms"]]],
];

export function TelemetryView({ feed }: { feed: Feed }) {
  const { k: R2D, u: U, d: dg } = ang();
  const [charts, setCharts] = useState<string[][]>(() => { try { return JSON.parse(localStorage.getItem("visor-charts") ?? "") || PRESETS[0][1]; } catch { return PRESETS[0][1]; } });
  const [find, setFind] = useState(""), [win, setWin] = useState(20), [target, setTarget] = useState(0), [m, setM] = useState<Manifest | null>(null);
  const set = useUi((s) => s.set), selected = useUi((s) => s.selected);
  useEffect(() => { loadManifest().then(setM); }, []);
  useEffect(() => localStorage.setItem("visor-charts", JSON.stringify(charts)), [charts]);
  const hits = useMemo(() => SIGNALS.filter((s) => { const d = describe(s); return `${d.name} ${s}`.toLowerCase().includes(find.toLowerCase()); }), [find]);
  const toggle = (c: number, s: string) => setCharts((v) => v.map((x, i) => (i !== c ? x : x.includes(s) ? x.filter((y) => y !== s) : x.length < 6 ? [...x, s] : x)));
  const body = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"];
  return (
    <Split id="telemetry" sizes={[46, 38, 16]}>
      <Panel title="Joints and servos" sub="white tick: command; bars span the safe range">
        <div className="jgrid">
          {JOINTS.map((n, i) => (
            <section key={n} className={selected === body[i] ? "sel" : ""} onClick={() => set({ selected: body[i] })}>
              <header><h3>{n}</h3><Live className="big" get={() => fmt(feed.value(`q.${i}`) * R2D, 1 + dg)} unit={U} /><Spark get={() => feed.hist.window([`q.${i}`], win, 120)[1]} w={120} h={24} color="#3bc8ff" /></header>
              <LiveBar get={() => feed.value(`q.${i}`)} mark={() => feed.value(`ctrl.${i}`)} lo={m?.safe_limits[i][0]} hi={m?.safe_limits[i][1]} center />
              <div className="lims num t3"><span>{fmt((m?.safe_limits[i][0] ?? NaN) * R2D, dg)}{U}</span><span>{fmt((m?.safe_limits[i][1] ?? NaN) * R2D, dg)}{U}</span></div>
              <div className="sig">
                <div><span>Tracking error</span><Live get={() => fmt((feed.value(`ctrl.${i}`) - feed.value(`q.${i}`)) * R2D, 2 + dg)} unit={U} /><LiveBar get={() => feed.value(`ctrl.${i}`) - feed.value(`q.${i}`)} lo={-0.2} hi={0.2} center /></div>
                <div><span>Velocity</span><Live get={() => fmt(feed.value(`qd.${i}`) * R2D, dg)} unit={`${U}/s`} /><LiveBar get={() => feed.value(`qd.${i}`)} lo={i < 5 ? -1.5 : -4} hi={i < 5 ? 1.5 : 4} center /></div>
                <div><span>Load</span><Live get={() => fmt(feed.value(`load.${i}`) * 100, 0)} unit="%" /><LiveBar get={() => feed.value(`load.${i}`)} lo={-1} hi={1} center tone={loadTone} /></div>
                <div><span>Current</span><Live get={() => fmt(feed.value(`current.${i}`), 2)} unit="A" /><LiveBar get={() => feed.value(`current.${i}`)} hi={2.7} /></div>
                <div><span>Temperature</span><Live get={() => fmt(feed.value(`temperature.${i}`), 1)} unit="°C" /><LiveBar get={() => feed.value(`temperature.${i}`)} lo={20} hi={60} tone={(v) => (v > 55 ? "var(--danger)" : v > 45 ? "var(--warn)" : "#7f95ad")} /></div>
                <div><span>Voltage</span><Live get={() => fmt(feed.value(`voltage.${i}`), 2)} unit="V" /><LiveBar get={() => feed.value(`voltage.${i}`)} lo={10} hi={13} /></div>
              </div>
            </section>))}
        </div>
      </Panel>
      <Panel title="Charts" fit actions={<><Seg label="Time window" value={win} onChange={setWin} options={[10, 20, 60, 120].map((v) => ({ value: v, label: `${v} s` }))} />
        <select className="field" aria-label="Chart preset" value="" onChange={(e) => setCharts(PRESETS.find(([n]) => n === e.target.value)![1])}><option value="" disabled>Preset</option>{PRESETS.map(([n]) => <option key={n}>{n}</option>)}</select></>}>
        <div className="charts">{charts.map((c, i) => {
          const D = c.map(describe);
          return (
            <section key={i} className={i === target ? "target" : ""} onClick={() => setTarget(i)} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { const s = e.dataTransfer.getData("text"); if (SIGNALS.includes(s) && !c.includes(s)) toggle(i, s); }}>
              {charts.length > 1 && <button className="btn ghost icon sm x" aria-label="Remove chart" onClick={(e) => { e.stopPropagation(); setCharts(charts.filter((_, k) => k !== i)); setTarget(0); }}><X /></button>}
              <Chart live sync="tel" key={c.join() + win} unit={D[0]?.unit} digits={2} version={feed.version} series={D.map((d, k) => ({ label: d.name, color: INK[k % INK.length] }))} xlabel={(v) => `${+v.toFixed(1)} s`}
                data={() => { const w = feed.hist.window(c, win); return [w[0], ...w.slice(1).map((y, k) => (y as number[]).map((v) => v * D[k].k))] as [number[], ...number[][]]; }} />
            </section>);
        })}{charts.length < 5 && <button className="btn ghost" onClick={() => { setCharts([...charts, []]); setTarget(charts.length); }}><Plus />Add chart</button>}</div>
      </Panel>
      <Panel title="Signals">
        <div className="filter"><input className="field" placeholder="Find a signal" aria-label="Find a signal" value={find} onChange={(e) => setFind(e.target.value)} /></div>
        <ul className="signals">{hits.map((s) => { const d = describe(s), on = charts[target]?.includes(s); return (
          <li key={s}><button aria-pressed={on} draggable onDragStart={(e) => e.dataTransfer.setData("text", s)} onClick={() => toggle(target, s)} title="Click to add to the selected chart, or drag onto a chart"><span>{d.name}</span><Live get={() => fmt(feed.value(s) * d.k, d.unit === "mm" ? 0 : 2)} unit={d.unit} /></button></li>); })}</ul>
      </Panel>
    </Split>
  );
}
export default function Telemetry() { return <TelemetryView feed={live} />; }

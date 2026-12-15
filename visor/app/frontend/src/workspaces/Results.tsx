import { type ReactNode, useMemo, useState } from "react";
import { Badge, Chart, Empty, fmt, INK, Panel, Seg } from "../design/ui";
import { CONDITIONS } from "../shell/labels";
import { useApi } from "./api";

type Row = Record<string, string>;
export const VARIANT: Record<string, string> = { full: "World model", scripted: "Scripted rules", random: "No prediction", v2: "v2 system", v2_frozen: "v2 system", v1: "v1 system", v1_method: "v1 method", flat_mlp: "Flat model", full_flat: "Flat model", object_centric: "Object-centric model", norecal: "World model, base not recalibrated" };
const label = (v: string) => VARIANT[v] ?? v.replaceAll("_", " ");
const yes = (x: string) => x === "True" || x === "true" || x === "1";

/** 95 % Wilson interval of a proportion. */
export function wilson(k: number, n: number): [number, number] {
  if (!n) return [0, 1];
  const z = 1.96, p = k / n, d = 1 + (z * z) / n, c = (p + (z * z) / (2 * n)) / d, h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}
/** Success rate as a dot with its 95 % interval on a 0-100 % line. */
const Rate = ({ k, n, hi }: { k: number; n: number; hi?: boolean }) => { const [a, b] = wilson(k, n); return (
  <span className="rate" title={`95 % interval ${fmt(a * 100, 0)} to ${fmt(b * 100, 0)} %`}><i style={{ left: `${a * 100}%`, width: `${(b - a) * 100}%` }} /><b className={hi ? "hi" : ""} style={{ left: `${(100 * k) / n}%` }} /></span>); };

const agg = (rows: Row[]) => ({ n: rows.length, k: rows.filter((r) => yes(r.success)).length, cubes: rows.reduce((s, r) => s + +r.cubes_correct, 0), time: rows.reduce((s, r) => s + +r.sim_time_s, 0) / (rows.length || 1), ret: rows.reduce((s, r) => s + +r.retries, 0) });
const group = (rows: Row[], k: string) => { const m = new Map<string, Row[]>(); rows.forEach((r) => m.set(r[k], [...(m.get(r[k]) ?? []), r])); return m; };

function Generalisation({ rows }: { rows: Row[] }) {
  const by = [...group(rows, "variant")];
  return <table className="tbl"><thead><tr><th>Controller</th><th className="r">All 3 sorted</th><th style={{ width: 220 }}>0 % to 100 %, 95 % interval</th><th className="r">Cubes</th><th className="r">Mean time</th><th className="r">Retries</th>{CONDITIONS.map(([k, l]) => <th key={k} className="r">{l}</th>)}</tr></thead>
    <tbody>{by.map(([v, r]) => { const a = agg(r), c = group(r, "condition"); return <tr key={v}><td><b>{label(v)}</b></td><td className="r">{a.k}/{a.n}</td><td><Rate k={a.k} n={a.n} hi={v === "full"} /></td><td className="r">{a.cubes}/{a.n * 3}</td><td className="r">{fmt(a.time, 0)} s</td><td className="r">{a.ret}</td>{CONDITIONS.map(([k]) => { const x = agg(c.get(k) ?? []); return <td key={k} className={`r ${x.n && x.k < x.n ? "" : "t2"}`}>{x.n ? `${x.k}/${x.n}` : "–"}</td>; })}</tr>; })}</tbody></table>;
}
function Pairs({ rows }: { rows: Row[] }) {
  const p = [...group(rows, "pair")].sort((a, b) => +a[0] - +b[0]), vs = [...new Set(rows.map((r) => r.variant))];
  const sum = (v: string) => rows.filter((r) => r.variant === v).reduce((s, r) => s + +r.cubes_correct, 0);
  return <table className="tbl"><thead><tr><th>Scene</th><th>Condition</th>{vs.map((v) => <th key={v}>{label(v)}</th>)}</tr></thead><tbody>{p.map(([k, r]) => <tr key={k}><td className="num">{r[0].seed}</td><td>{r[0].condition.replace("_", " ")}</td>{vs.map((v) => { const c = +(r.find((x) => x.variant === v)?.cubes_correct ?? 0); return <td key={v}><span className="pips">{[0, 1, 2].map((i) => <i key={i} className={i < c ? "on" : ""} />)}</span> <span className="num t2">{c}/3</span></td>; })}</tr>)}
    <tr><td><b>Cubes sorted</b></td><td />{vs.map((v) => <td key={v} className="num"><b>{sum(v)}/{p.length * 3}</b></td>)}</tr></tbody></table>;
}
function Disturb({ rows }: { rows: Row[] }) {
  const t = [...group(rows, "disturb")], vs = [...new Set(rows.map((r) => r.variant))];
  return <table className="tbl"><thead><tr><th>Disturbance</th>{vs.map((v) => <th key={v} className="r">{label(v)}</th>)}</tr></thead><tbody>{t.map(([k, r]) => <tr key={k}><td>{k.replaceAll("_", " ")}</td>{vs.map((v) => { const a = agg(r.filter((x) => x.variant === v)); return <td key={v} className={`r ${a.k === a.n ? "" : a.k === 0 ? "danger" : "warn"}`}>{a.k}/{a.n}</td>; })}</tr>)}
    <tr><td><b>All</b></td>{vs.map((v) => { const a = agg(rows.filter((x) => x.variant === v)); return <td key={v} className="r"><b>{a.k}/{a.n}</b></td>; })}</tr></tbody></table>;
}
const Raw = ({ rows, skip = [] }: { rows: Row[]; skip?: string[] }) => { const k = Object.keys(rows[0] ?? {}).filter((x) => !skip.includes(x)); return <table className="tbl"><thead><tr>{k.map((x) => <th key={x}>{x.replaceAll("_", " ")}</th>)}</tr></thead><tbody>{rows.map((r, i) => <tr key={i}>{k.map((x) => <td key={x} className={/^-?[\d.]+$/.test(r[x]) ? "num" : "wrap"}>{/^-?\d+\.\d{3,}$/.test(r[x]) ? fmt(+r[x], 2) : r[x]}</td>)}</tr>)}</tbody></table>; };
const Block = ({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) => <section className="rblock"><h2>{title}</h2>{note && <p className="t2">{note}</p>}<div className="rbody">{children}</div></section>;

export default function Results() {
  const { data: R, error } = useApi<any>("/api/results"), { data: P } = useApi<any>("/api/perf"), [ver, setVer] = useState<"v3" | "v2" | "v1">("v3");
  const val = useMemo(() => (R?.validation ?? []) as Row[], [R]);
  if (error) return <Empty title="The results could not be loaded">Error {error}.</Empty>;
  if (!R) return <Empty title="Loading results" />;
  for (const v of ["v1"]) for (const k of ["eval_trials", "ablation"]) (R[v]?.[k] ?? []).forEach((x: Row) => { x.variant ??= x.wm === "default" || !x.wm ? x.mode : x.wm; x.pair ??= x.seed; if (x.tag === "generalization") x.tag = "gen"; });
  const r = R[ver] ?? {}, gen = (r.eval_trials ?? []).filter((x: Row) => x.tag === "gen" || !x.tag), tested = gen.length > 0;
  const ablation = (r.ablation ?? []).filter((x: Row) => ver !== "v1" || x.tag === "ablation") as Row[];
  const heads = ["v1", "v2", "v3"].map((v) => { const g = (R[v]?.eval_trials ?? []).filter((x: Row) => (x.tag === "gen" || !x.tag) && (x.variant ?? "full") === "full"); return { v, ...agg(g) }; });
  const tags = [...new Set(val.map((x) => x.tag))], vk = (t: string, s: string, m: string) => val.filter((x) => x.tag === t && x.set === s && x.mode === m).at(-1);
  const full = tags.filter((t) => vk(t, "val60", "full"));
  const base = P?.["baseline/decision_v2.json"], now = P?.["latency/decision_2_fused_pipe1.json"], rt = P?.["runtime/bench.json"]?.runs, app = P?.["app_v3.json"], old = P?.["baseline/app_v2.json"];
  const num = (x: any, ...k: string[]) => k.reduce((a, b) => a?.[b], x);
  return (
    <div className="results">
      <div className="rhead"><div><h1>Results</h1><p className="t2">Every number is read from the files in results/. Test scenes are used once, after the system is frozen.</p></div><Seg label="Version" value={ver} onChange={setVer} options={[{ value: "v1", label: "v1" }, { value: "v2", label: "v2" }, { value: "v3", label: "v3" }]} /></div>
      <Block title="Full system across versions" note="Scenes where all three cubes ended in the right bin. Each version was tested on its own unseen scenes.">
        <div className="tiles">{heads.map((h) => <div key={h.v} className="tile"><span className="t2">{h.v}</span>{h.n ? <><span className="num xl">{h.k}<em>/ {h.n}</em></span><Rate k={h.k} n={h.n} hi /><span className="t2">{h.cubes} of {h.n * 3} cubes</span></> : <span className="t3">Not evaluated yet</span>}</div>)}</div></Block>
      {tested ? <Block title={`Generalisation, ${ver}`}><Generalisation rows={gen} /></Block> : <Block title={`Generalisation, ${ver}`}><Empty title="The frozen test has not been run">Validation results below are from scenes used during development.</Empty></Block>}
      {ablation.length > 0 && <Block title="Does prediction matter?" note="The same scenes, candidate actions and action budget. The only difference is whether the world model chooses."><Pairs rows={ablation} /></Block>}
      {r.disturbance?.length > 0 && <Block title="Disturbances" note="Three scenes per type; scenes with all three cubes sorted."><Disturb rows={r.disturbance} /></Block>}
      {ver === "v3" && full.length > 0 && <Block title="Validation during development" note="60 fixed development scenes, 10 per condition, plus 24 disturbance scenes. The frozen test scenes are separate.">
        <div className="chartbox"><Chart version={full.length} unit="%" min={0} max={100} digits={0} series={[{ label: "World model", color: INK[1], points: true }, { label: "Scripted rules", color: INK[0], points: true, dash: [5, 4] }]} xlabel={(v) => full[Math.round(v)] && Number.isInteger(v) ? full[v].slice(0, 14) : ""}
          data={() => [full.map((_, i) => i), ...["full", "scripted"].map((m) => full.map((t) => { const x = vk(t, "val60", m); return x ? (100 * +x.success) / +x.n : null; }))] as any} /></div>
        <table className="tbl"><thead><tr><th>Run</th><th className="r">World model, 60 scenes</th><th className="r">Disturbances</th><th className="r">Scripted, 60 scenes</th><th className="r">Rule agreed with</th></tr></thead><tbody>{full.map((t) => { const a = vk(t, "val60", "full")!, d = vk(t, "dist", "full"), s = vk(t, "val60", "scripted"); return <tr key={t}><td className="num">{t}</td><td className="r">{a.success}/{a.n}</td><td className="r">{d ? `${d.success}/${d.n}` : "–"}</td><td className="r">{s ? `${s.success}/${s.n}` : "–"}</td><td className="r">{+a.expert_available ? `${fmt((100 * +a.expert_chosen) / +a.expert_available, 0)} %` : "–"}</td></tr>; })}</tbody></table></Block>}
      {r.upgrades_v3?.length > 0 && <Block title="What each change was worth" note="Measured on validation scenes with the change on and off."><Raw rows={r.upgrades_v3} /></Block>}
      {r.upgrades?.length > 0 && <Block title="Upgrades"><Raw rows={r.upgrades} /></Block>}
      {r.model_selection?.length > 0 && <Block title="Model selection" note="All models trained on the same data."><Raw rows={r.model_selection} /></Block>}
      {ver === "v3" && <Block title="Speed, before and after"><table className="tbl"><thead><tr><th>Measure</th><th className="r">v2</th><th className="r">v3</th></tr></thead><tbody>
        {([["Decision time, mean", num(base, "decision_latency_ms", "mean"), num(now, "decision_latency_ms", "mean"), "ms", 1],
        ["Decision time, 95th percentile", num(base, "decision_latency_ms", "p95"), num(now, "decision_latency_ms", "p95"), "ms", 1],
        ["Simulation speed while the app runs", num(old, "sim_realtime_factor"), num(app, "sim_realtime_factor") ?? rt?.[0]?.real_time_factor, "× real time", 3],
        ["Overhead camera", num(old, "ws_messages_per_s", "frame"), rt?.[0]?.camera_fps?.overhead, "fps", 1],
        ["App display rate, median", num(old, "ui_fps_median"), num(app, "ui_fps_median"), "fps", 0]] as [string, number, number, string, number][]).map(([l, a, b, u, d]) => <tr key={l}><td>{l}</td>{[a, b].map((x, i) => <td key={i} className="r">{x == null ? "not measured" : `${fmt(x, d)} ${u}`}</td>)}</tr>)}</tbody></table></Block>}
      {r.plots?.length > 0 && <Block title="Plots"><div className="plots">{r.plots.map((p: string) => <a key={p} href={p} target="_blank" rel="noreferrer"><img src={p} loading="lazy" alt={p.split("/").pop()!.replace(".png", "").replaceAll("_", " ")} /></a>)}</div></Block>}
      {ver === "v3" && R.rounds?.length > 0 && <Block title="Improvement rounds">{R.rounds.map((x: any) => <details key={x.name}><summary><b>{x.name.replace("_", " ")}</b> <span className="t2">{x.summary?.change}</span> {x.summary && <Badge tone={x.summary.accepted ? "ok" : undefined}>{x.summary.accepted ? "kept" : "rejected"}</Badge>}</summary><pre className="num">{x.failures}</pre></details>)}</Block>}
    </div>
  );
}

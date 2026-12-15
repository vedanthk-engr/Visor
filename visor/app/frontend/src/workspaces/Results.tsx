import { type ReactNode, useMemo, useState } from "react";
import { Badge, Empty, fmt, Panel, Seg } from "../design/ui";
import { CONDITIONS } from "../shell/labels";
import { useApi } from "./api";

type Row = Record<string, string>;
export const VARIANT: Record<string, string> = { full: "World model", scripted: "Scripted rules", random: "No prediction", v2: "v2 system", alt_model: "Simpler model", v2_frozen: "v2 system", v1: "v1 system", v1_method: "v1 method", flat_mlp: "Flat model", full_flat: "Flat model", object_centric: "Object-centric model", norecal: "World model, base not recalibrated" };
const UPGRADE: Record<string, string> = { base: "Full system", no_expert: "Without the scripted rule's proposal", no_prior: "Without the bonus for the rule's proposal", no_touch: "Without finger touch sensing", no_conformal: "One surprise limit for all phases", no_stall: "Without stall detection", no_switch: "Without putting a stalled cube aside", no_unjam: "Without the un-jam reflex", no_early: "Without the early look", value: "With a learned value function" };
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
  const base = P?.["baseline/decision_v2.json"], now = P?.["latency/decision_v3_final.json"], rt = P?.["runtime/bench.json"]?.runs, app = P?.["app_v3.json"], old = P?.["baseline/app_v2.json"];
  const num = (x: any, ...k: string[]) => k.reduce((a, b) => a?.[b], x);
  return (
    <div className="results">
      <div className="rhead"><div><h1>Results</h1><p className="t2">Every number is read from the files in results/. Test scenes are used once, after the system is frozen.</p></div><Seg label="Version" value={ver} onChange={setVer} options={[{ value: "v1", label: "v1" }, { value: "v2", label: "v2" }, { value: "v3", label: "v3" }]} /></div>
      <Block title="Full system across versions" note="Scenes where all three cubes ended in the right bin. Each version was tested on its own unseen scenes.">
        <div className="tiles">{heads.map((h) => <div key={h.v} className="tile"><span className="t2">{h.v}</span>{h.n ? <><span className="num xl">{h.k}<em>/ {h.n}</em></span><Rate k={h.k} n={h.n} hi /><span className="t2">{h.cubes} of {h.n * 3} cubes</span></> : <span className="t3">Not evaluated yet</span>}</div>)}</div></Block>
      {tested ? <Block title={`Generalisation, ${ver}`}><Generalisation rows={gen} /></Block> : <Block title={`Generalisation, ${ver}`}><Empty title="The frozen test has not been run">Validation results below are from scenes used during development.</Empty></Block>}
      {ablation.length > 0 && <Block title="Does prediction matter?" note="The same scenes, candidate actions and action budget. The only difference is whether the world model chooses."><Pairs rows={ablation} /></Block>}
      {r.disturbance?.length > 0 && <Block title="Disturbances" note="Three scenes per type; scenes with all three cubes sorted."><Disturb rows={r.disturbance} /></Block>}
      {ver === "v3" && R.rounds?.length > 0 && <Block title="Improvement rounds" note="Each round fixed the biggest failure of the one before, on 98 fixed development scenes (60 generalisation, 14 standard mix, 24 disturbances). The frozen test scenes are separate.">
        <table className="tbl"><thead><tr><th>Round</th><th>Change</th><th className="r">All 3 sorted</th><th className="r">Cubes</th><th className="r">Time touching things it should not</th><th>Kept</th></tr></thead><tbody>{R.rounds.filter((x: any) => x.summary).map(({ name, summary: x }: any) => <tr key={name}><td className="num">{x.round}</td><td className="wrap">{x.fix}</td><td className="r">{x.success}/{x.n}</td><td className="r">{x.cubes}/{x.n * 3}</td><td className="r">{fmt(x.collisions * 0.05, 0)} s</td><td>{x.accepted ? <Badge tone="ok">kept</Badge> : <Badge>rejected</Badge>}</td></tr>)}</tbody></table>
        {full.length > 0 && <details className="allruns"><summary>All {full.length} validation runs</summary><table className="tbl"><thead><tr><th>Run</th><th className="r">World model, 60 scenes</th><th className="r">Disturbances</th><th className="r">Scripted, 60 scenes</th><th className="r">Rule agreed with</th></tr></thead><tbody>{full.map((t) => { const a = vk(t, "val60", "full")!, d = vk(t, "dist", "full"), s = vk(t, "val60", "scripted"); return <tr key={t}><td className="num">{t}</td><td className="r">{a.success}/{a.n}</td><td className="r">{d ? `${d.success}/${d.n}` : "–"}</td><td className="r">{s ? `${s.success}/${s.n}` : "–"}</td><td className="r">{+a.expert_available ? `${fmt((100 * +a.expert_chosen) / +a.expert_available, 0)} %` : "–"}</td></tr>; })}</tbody></table></details>}</Block>}
      {r.upgrades_v3?.length > 0 && <Block title="What each change was worth" note="84 development scenes per row, one change against the full system. p is the chance of a difference this large if the change did nothing.">
        <table className="tbl"><thead><tr><th>Change</th><th className="r">All 3 sorted</th><th className="r">With disturbance</th><th className="r">Cubes</th><th className="r">Mean time</th><th className="r">Stalls</th><th className="r">p</th></tr></thead><tbody>{(r.upgrades_v3 as Row[]).map((x) => <tr key={x.run}><td>{UPGRADE[x.run] ?? x.upgrade}</td><td className="r">{x.scenes}</td><td className="r">{x.disturbance_scenes}</td><td className="r">{x.cubes}</td><td className="r">{fmt(+x.mean_time_s, 1)} s</td><td className="r">{x.stalls}</td><td className="r">{x.run === "base" ? "–" : fmt(+x.p_value, 2)}</td></tr>)}</tbody></table></Block>}
      {r.upgrades?.length > 0 && <Block title="Upgrades"><Raw rows={r.upgrades} /></Block>}
      {r.model_selection?.length > 0 && <Block title="Model selection" note={ver === "v3" ? "Each is an ensemble of five. Error: distance between predicted and true position of a moving cube on held-out episodes. Models without a score were not run in closed loop." : "All models trained on the same data."}>{ver !== "v3" ? <Raw rows={r.model_selection} /> :
        <table className="tbl"><thead><tr><th>Model</th><th>Training data</th><th className="r">Parameters each</th><th className="r">Error, 0.8 s</th><th className="r">Error, 1.6 s</th><th className="r">All 3 sorted</th><th className="r">Cubes</th><th>Use</th></tr></thead><tbody>{(r.model_selection as Row[]).map((x) => <tr key={x.model}><td>{x.model.startsWith("oc") ? "Object-centric" : "Flat"} {x.model.match(/\d+/)?.[0]}</td><td>{x.data === "r0" ? "round 0" : "rounds 0 and 1"}{x.surprise_replay === "True" ? ", surprises replayed" : ""}</td><td className="r">{fmt(+x.params_per_member / 1000, 0)} k</td><td className="r">{fmt(+x.val_H16_mm, 1)} mm</td><td className="r">{fmt(+x.test_H32_mm, 1)} mm</td><td className="r">{x.scenes ? `${x.scenes}/98` : "–"}</td><td className="r">{x.cubes ? `${x.cubes}/294` : "–"}</td><td>{x.selected === "planner" ? <Badge tone="ok">planner</Badge> : x.selected ? <Badge>compared in the test</Badge> : ""}</td></tr>)}</tbody></table>}</Block>}
      {ver === "v3" && <Block title="Speed, before and after"><table className="tbl"><thead><tr><th>Measure</th><th className="r">v2</th><th className="r">v3</th></tr></thead><tbody>
        {([["Decision time, mean", num(base, "decision_latency_ms", "mean"), num(now, "decision_latency_ms", "mean"), "ms", 1],
        ["Decision time, 95th percentile", num(base, "decision_latency_ms", "p95"), num(now, "decision_latency_ms", "p95"), "ms", 1],
        ["Simulation speed while the app runs", num(old, "sim_realtime_factor"), num(app, "sim_realtime_factor") ?? rt?.[0]?.real_time_factor, "× real time", 3],
        ["Overhead camera", num(old, "ws_messages_per_s", "frame"), rt?.[0]?.camera_fps?.overhead, "fps", 1],
        ["App display rate, median", num(old, "ui_fps_median"), num(app, "ui_fps_median"), "fps", 0]] as [string, number, number, string, number][]).map(([l, a, b, u, d]) => <tr key={l}><td>{l}</td>{[a, b].map((x, i) => <td key={i} className="r">{x == null ? "not measured" : `${fmt(x, d)} ${u}`}</td>)}</tr>)}</tbody></table></Block>}
      {r.plots?.length > 0 && <Block title="Plots"><div className="plots">{r.plots.map((p: string) => <a key={p} href={p} target="_blank" rel="noreferrer"><img src={p} loading="lazy" alt={p.split("/").pop()!.replace(".png", "").replaceAll("_", " ")} /></a>)}</div></Block>}
    </div>
  );
}

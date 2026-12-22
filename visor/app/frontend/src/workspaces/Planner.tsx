import { Camera as CameraIcon } from "lucide-react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Feed } from "../core/feed";
import { live, useFeed } from "../core/store";
import type { Candidate, Decision, WristMsg } from "../core/types";
import { Badge, Empty, fmt, Panel, Seg } from "../design/ui";
import { Split } from "../shell/Split";
import { Action, Evidence, param, SOURCE, Waterfall, why, WristWhy } from "./shared";
import { FutureMap } from "./FutureMap";

type Key = "score" | "p_grasp" | "p_place" | "p_collision" | "p_drop" | "uncertainty";
const COLS: [Key, string][] = [["score", "Score"], ["p_grasp", "Grasp"], ["p_place", "Place"], ["p_collision", "Collision"], ["p_drop", "Drop"], ["uncertainty", "± mm"]];

function Candidates({ d, sel, onSel, w, seen }: { d: Decision; sel: number; onSel: (i: number) => void; w?: WristMsg; seen?: boolean[] }) {
  const [by, setBy] = useState<Key>("score"), [asc, setAsc] = useState(false), ref = useRef<HTMLDivElement>(null);
  const rows = useMemo(() => [...d.candidates].sort((a, b) => ((a[by] ?? 0) - (b[by] ?? 0)) * (asc ? 1 : -1)), [d, by, asc]);
  const v = useVirtualizer({ count: rows.length, getScrollElement: () => ref.current, estimateSize: () => 28, overscan: 8 });
  const lo = Math.min(...d.candidates.map((c) => c.score ?? 0)), hi = Math.max(...d.candidates.map((c) => c.score ?? 0));
  return (
    <div className="vt" role="table" aria-rowcount={rows.length} aria-label="Candidate actions">
      <div className="vh" role="row"><span role="columnheader">Action</span><span role="columnheader">Proposed by</span><span role="columnheader" title="Which cameras measured the target: eye = overhead, camera = wrist">Evidence</span>
        {COLS.map(([k, l]) => <button key={k} role="columnheader" title={k === "uncertainty" ? "How far the five models disagree about the cube positions" : undefined} aria-sort={by === k ? (asc ? "ascending" : "descending") : "none"} onClick={() => (by === k ? setAsc(!asc) : (setBy(k), setAsc(false)))}>{l}{by === k ? (asc ? " ↑" : " ↓") : ""}</button>)}</div>
      <div className="vb" ref={ref}>
        <div style={{ height: v.getTotalSize(), position: "relative" }}>{v.getVirtualItems().map((it) => {
          const c = rows[it.index];
          return (
            <button key={c.id} role="row" className={`vr ${c.id === sel ? "sel" : ""} ${c.id === d.chosen ? "chosen" : ""}`} style={{ transform: `translateY(${it.start}px)` }} onClick={() => onSel(c.id)}>
              <span><Action c={c} />{c.id === d.chosen && <Badge tone="info">chosen</Badge>}{c.id === d.runner_up && <Badge>runner-up</Badge>}</span>
              <span className="t2">{SOURCE[c.source ?? "generator"]}</span><Evidence c={c} w={w} seen={seen} />
              <span className="num scorecell"><i style={{ width: `${hi > lo ? (100 * ((c.score ?? 0) - lo)) / (hi - lo) : 0}%` }} />{fmt(c.score ?? NaN, 2)}</span>
              {(["p_grasp", "p_place", "p_collision", "p_drop"] as const).map((k) => <span key={k} className={`num ${k === "p_collision" && (c[k] ?? 0) > 0.3 ? "danger" : (c[k] ?? 0) < 0.01 ? "t3" : ""}`}>{fmt((c[k] ?? 0) * 100, 0)}%</span>)}
              <span className="num">{fmt((c.uncertainty ?? 0) * 1000, 1)}</span>
            </button>);
        })}</div>
      </div>
    </div>
  );
}

export function PlannerView({ feed }: { feed: Feed }) {
  useFeed(feed);
  const [pin, setPin] = useState<Decision | null>(null), [filter, setFilter] = useState<"all" | "over" | "surprise" | "wrist">("all"), [sel, setSel] = useState<number | null>(null);
  useEffect(() => { if (pin && !feed.decisions.includes(pin)) setPin(null); }, [feed.version]);
  const d = pin ?? feed.decision;
  useEffect(() => setSel(null), [d]);
  const surprised = useMemo(() => new Set(feed.outcomes.filter((o) => o.surprise).map((o) => o.step ?? 0)), [feed.version]);
  const list = useMemo(() => feed.decisions.filter((x) => {
    const c = x.candidates.find((k) => k.id === x.chosen);
    return filter === "all" || (filter === "wrist" ? !!x.why : filter === "over" ? c?.source !== "expert" && x.candidates.some((k) => k.source === "expert") : surprised.has(x.step ?? 0));
  }).slice(-300).reverse(), [feed.version, filter]);
  if (!d) return <Empty title="No decisions to inspect">{feed.live ? "Start an episode. Every decision is kept here with all of its candidates." : "This run has no decisions before this moment."}</Empty>;
  const by = new Map<number, Candidate>(d.candidates.map((c) => [c.id, c])), a = by.get(d.chosen), s = by.get(sel ?? d.chosen), other = sel != null && sel !== d.chosen ? s : by.get(d.runner_up);
  const ex = d.candidates.find((c) => c.source === "expert"), over = feed.decisions.filter((x) => x.candidates.some((c) => c.source === "expert"));
  const agree = over.filter((x) => x.candidates.find((c) => c.id === x.chosen)?.source === "expert").length;
  const tm = d.timing ?? {}, w = feed.wristAt(d.step);
  return (
    <Split id="planner" sizes={[19, 50, 31]}>
      <Panel title="Decisions" sub={`${feed.decisions.length}`} actions={pin && feed.live && <button className="btn sm" onClick={() => setPin(null)}>Follow live</button>}>
        <div className="filter"><Seg label="Filter decisions" value={filter} onChange={setFilter} options={[{ value: "all", label: "All" }, { value: "over", label: "Overrides" }, { value: "surprise", label: "Surprises" }, { value: "wrist", label: "Wrist" }]} /></div>
        <ol className="dlist">{list.map((x) => { const c = x.candidates.find((k) => k.id === x.chosen); return (
          <li key={x.step ?? 0}><button className={x === d ? "sel" : ""} onClick={() => setPin(x)}><span className="num t3">{x.step ?? 0}</span><Action c={c} />{x.why && <CameraIcon size={13} className="wristmark" aria-label="Changed by the wrist camera" />}{surprised.has(x.step ?? 0) && <span className="dot danger" title="Surprise" />}<span className="num t3 end">{fmt(x.latency_ms ?? NaN, 0)}<em>ms</em></span></button></li>); })}
        </ol>
        {!list.length && <Empty title="None in this run" />}
      </Panel>
      <Split id="planner-m" dir="col" sizes={[58, 42]}>
        <Panel title="Candidates" sub={`decision ${d.step ?? 0}: ${d.candidates.length} futures imagined in ${fmt(d.latency_ms ?? NaN, 0)} ms`} fit><Candidates d={d} sel={sel ?? d.chosen} onSel={setSel} w={w} seen={d === feed.decision ? feed.perception?.cubes.map((c) => !!c.visible) : undefined} /></Panel>
        <Panel title="Imagined futures" sub="seen from above, 0.8 s ahead" pad>
          {d.futures?.some((f) => f.cube_traj?.length) ? <div className="futures">{[...d.futures].sort((x, y) => +(y.candidate_id === d.chosen) - +(x.candidate_id === d.chosen) || y.score - x.score).map((f) => (
            <button key={f.candidate_id} className={f.candidate_id === (sel ?? d.chosen) ? "sel" : ""} onClick={() => setSel(f.candidate_id)}>
              <FutureMap f={f} c={by.get(f.candidate_id)} bins={feed.perception?.bins ?? []} /><span><Action c={by.get(f.candidate_id)} /><span className="num end">{fmt(f.score, 2)}</span></span></button>))}</div>
            : <Empty title="Nothing was imagined">This controller acts without predicting.</Empty>}
        </Panel>
      </Split>
      <Split id="planner-r" dir="col" sizes={[60, 40]}>
        <Panel title="Why it won" sub={sel != null && sel !== d.chosen ? "chosen against your selection" : "chosen against the runner-up"} pad><p className="reason">{why(d)}</p><WristWhy d={d} /><Waterfall d={d} a={a} b={other} vs={sel != null && sel !== d.chosen ? "Selected" : undefined} /></Panel>
        <Panel title="Selected action" pad>
          <div className="stack">
            <div className="top"><Action c={s} /><Badge>{SOURCE[s?.source ?? "generator"]}</Badge></div>
            <dl className="kv">{Object.entries(s?.params ?? {}).map(([k, v]) => <div key={k}><dt>{param(k)}</dt><dd className="num">{["dx", "dy", "dz", "z"].includes(k) ? `${fmt(v * 1000, 1)} mm` : fmt(v, 3)}</dd></div>)}</dl>
            <dl className="kv">
              <div><dt>Camera look and perception</dt><dd className="num">{fmt(tm.observe ?? NaN, 0)} ms</dd></div><div><dt>Planning{d.pipelined ? " (done during the last action)" : ""}</dt><dd className="num">{fmt(tm.plan ?? NaN, 0)} ms</dd></div>
              <div><dt>Scripted rule's proposal</dt><dd>{ex ? <><Action c={ex} /><span className="num">&nbsp;{fmt(ex.score ?? NaN, 2)}</span></> : "none"}</dd></div>
              <div><dt>World model agreed with the rule</dt><dd className="num">{over.length ? `${agree} of ${over.length}` : "–"}</dd></div>
            </dl>
          </div>
        </Panel>
      </Split>
    </Split>
  );
}
export default function Planner() { return <PlannerView feed={live} />; }

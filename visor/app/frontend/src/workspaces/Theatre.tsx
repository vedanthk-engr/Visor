/** Imagination Theatre: the audience display for the finale stage. Live twin with the imagined futures, the chosen path,
 *  surprise pulses, one plain-English narration line and big numbers, legible at 3 m (scale presets, high contrast).
 *  Open it on a second monitor with "Pop out": the window shows the Theatre alone. */
import { Contrast, ExternalLink, Maximize, Minimize, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { go, live, MODE_NAME, useFeed, useUi } from "../core/store";
import { type Candidate, CUBE_HEX, type Decision } from "../core/types";
import { fmt } from "../design/ui";
import { CONDITIONS } from "../shell/labels";
import { RunState } from "../shell/RunState";
import type { TwinEngine } from "../twin/engine";
import { TwinView } from "../twin/TwinView";
import { inWords } from "./shared";

const SCALES = [["S", 0.85], ["M", 1], ["L", 1.25], ["XL", 1.55]] as const;
/** Risks the planner weighs, highest first when explaining the choice against the next best. */
const RISKS: [keyof Candidate, string, 1 | -1][] = [["p_collision", "collision risk", 1], ["p_drop", "drop risk", 1], ["uncertainty", "uncertainty", 1],
  ["p_grasp", "grasp chance", -1], ["p_place", "place chance", -1]];

/** One sentence: what it chose and the single number that made the difference against the runner-up. */
export function narrate(d: Decision | null): string {
  if (!d) return "Waiting for the first decision…";
  const by = new Map(d.candidates.map((c) => [c.id, c])), a = by.get(d.chosen), b = by.get(d.runner_up ?? -1);
  if (!a) return d.reason ?? "";
  const act = inWords(a), head = `Chose to ${act}`;
  if (!b) return `${head}.`;
  let best: [string, number, number, number] | null = null;
  for (const [k, label, dir] of RISKS) {
    const x = a[k] as number | undefined, y = b[k] as number | undefined;
    if (x == null || y == null) continue;
    const gain = dir * (y - x);                              // how much better the chosen one is on this risk
    if (gain > 0.02 && (!best || gain > best[3])) best = [label, y, x, gain];
  }
  const vs = inWords(b) === act ? "a nearby variant" : inWords(b);
  return best ? `${head}: ${best[0]} ${best[1].toFixed(2)} → ${best[2].toFixed(2)} compared with ${vs}.`
    : `${head}: the model predicts the most progress (next best: ${vs}).`;
}

function useSurprisePulse() {
  useFeed(live);
  const o = live.outcome, [on, setOn] = useState(false), last = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!o?.surprise || o.step === last.current) return;
    last.current = o.step; setOn(true);
    const t = setTimeout(() => setOn(false), 1800);
    return () => clearTimeout(t);
  }, [o]);
  return on ? o : null;
}

function Futures({ d }: { d: Decision | null }) {
  // one row per distinct action (its best variant), so five variants of the same move do not fill the list
  const top = useMemo(() => {
    if (!d) return [] as { c: Candidate; n: number; chosen: boolean }[];
    const g = new Map<string, { c: Candidate; n: number; chosen: boolean }>();
    for (const c of [...d.candidates].sort((a, b) => (b.score ?? -1e9) - (a.score ?? -1e9))) {
      const k = inWords(c), e = g.get(k);
      if (e) { e.n++; e.chosen ||= c.id === d.chosen; } else g.set(k, { c, n: 1, chosen: c.id === d.chosen });
    }
    return [...g.values()].slice(0, 5);
  }, [d]);
  if (!d || !top.length) return null;
  const hi = top[0].c.score ?? 0, lo = Math.min(...top.map((x) => x.c.score ?? 0));
  return (
    <div className="th-fut" aria-label="What it imagined">
      <h3>What it imagined <span>{d.candidates.length} futures</span></h3>
      {top.map(({ c, n, chosen }) => {
        const w = hi === lo ? 1 : 0.25 + 0.75 * ((c.score ?? lo) - lo) / (hi - lo);
        return (
          <div key={c.id} className={`row ${chosen ? "on" : ""}`}>
            <span className="dot" style={{ background: (c.cube ?? -1) >= 0 ? CUBE_HEX[c.cube!] : "var(--text-3)" }} />
            <span className="lab">{inWords(c)}{n > 1 && <small> ×{n}</small>}</span>
            <span className="bar"><i style={{ width: `${100 * w}%` }} /></span>
            <span className="num">{fmt(c.score ?? NaN, 1)}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function Theatre() {
  useFeed(live);
  const s = useUi((x) => x.status), perf = useUi((x) => x.perf), eng = useRef<TwinEngine | null>(null);
  const solo = /[?&]solo=1/.test(location.hash);
  const [scale, setScale] = useState<number>(() => +(localStorage.getItem("theatre-scale") ?? 1));
  const [hc, setHc] = useState(() => localStorage.getItem("theatre-hc") === "1");
  const [full, setFull] = useState(!!document.fullscreenElement);
  const root = useRef<HTMLDivElement>(null), pulse = useSurprisePulse();
  useEffect(() => { localStorage.setItem("theatre-scale", String(scale)); localStorage.setItem("theatre-hc", hc ? "1" : "0"); }, [scale, hc]);
  useEffect(() => { const f = () => setFull(!!document.fullscreenElement); document.addEventListener("fullscreenchange", f); return () => document.removeEventListener("fullscreenchange", f); }, []);
  useEffect(() => { const t = setTimeout(() => eng.current?.setView("demo"), 400); return () => clearTimeout(t); }, []);
  const d = live.decision, cubes = live.perception?.cubes ?? [];
  const sorted = cubes.filter((c) => c.sorted).length, surprises = live.outcomes.filter((o) => o.surprise).length;
  const cond = CONDITIONS.find(([k]) => k === s.condition)?.[1] ?? s.condition;
  const busy = s.state === "running" || s.state === "paused" || s.state === "starting";
  return (
    <div ref={root} className={`theatre ${hc ? "hc" : ""} ${pulse ? "pulse" : ""}`} style={{ ["--ts" as string]: scale }} data-testid="theatre">
      <TwinView feed={live} ref={eng} flags={{ ghosts: true, paths: true, candidates: true, badges: true, errors: false, estimates: false, detail: false, grid: false }} />
      <div className="th-top">
        <div className="brand"><b>V.I.S.O.R.</b><span>a robot that imagines before it moves</span></div>
        <span className="grow" />
        <RunState big />
      </div>
      <div className="th-stats" aria-label="Live numbers">
        <div><b className="num" data-testid="th-sorted">{sorted}<em>/3</em></b><span>cubes sorted</span></div>
        <div><b className="num">{fmt(d?.latency_ms ?? perf.latency_mean ?? NaN, 0)}<em>ms</em></b><span>to imagine {d?.candidates.length ?? "–"} futures</span></div>
        <div><b className="num">{surprises}</b><span>surprises, replanned</span></div>
      </div>
      <Futures d={d} />
      <div className="th-cap">
        <div className="meta">{busy ? <>{cond}{s.seed != null ? ` · scene ${s.seed}` : ""} · {s.camera_mode ? MODE_NAME[s.camera_mode] : ""}</> : s.state === "done" ? <>{s.message}</> : <>Waiting for the next run</>}</div>
        <p className="line" data-testid="th-narration" aria-live="polite">{pulse
          ? `Surprise: the cubes ended up ${fmt((pulse.prediction_error_m ?? 0) * 1000, 0)} mm from what it predicted — looking again and replanning.`
          : narrate(d)}</p>
      </div>
      <div className="th-ctl" role="toolbar" aria-label="Theatre display">
        <span className="seg">{SCALES.map(([k, v]) => <button key={k} aria-pressed={scale === v} onClick={() => setScale(v)} title={`Text size ${k}`}>{k}</button>)}</span>
        <button className="btn ghost icon" aria-pressed={hc} onClick={() => setHc(!hc)} title="High contrast"><Contrast /></button>
        <button className="btn ghost icon" onClick={() => (full ? document.exitFullscreen() : root.current?.requestFullscreen())} title={full ? "Leave full screen" : "Full screen (F11 also works)"}>{full ? <Minimize /> : <Maximize />}</button>
        {!solo && <button className="btn ghost icon" title="Pop out: open the Theatre alone in a new window for the projector" onClick={() => window.open(`${location.pathname}#/theatre?solo=1`, "visor-theatre", "popup,width=1280,height=720")}><ExternalLink /></button>}
        {!solo && <button className="btn ghost icon" title="Back to Operate" onClick={() => go("operate")}><X /></button>}
      </div>
    </div>
  );
}

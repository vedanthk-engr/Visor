/** The same scene recorded in both camera modes, played side by side around the moment of the release check. */
import { useEffect, useRef, useState } from "react";
import { ReplayFeed } from "../core/feed";
import { MODE_NAME } from "../core/store";
import { Badge, fmt } from "../design/ui";
import { TwinView } from "../twin/TwinView";
import { useApi } from "./api";
import { CameraView, WristPanel } from "./shared";

export interface Pair { a: ReplayFeed; b: ReplayFeed; ta: number; tb: number; caption?: string }
interface Spec { wrist: string; overhead: string; t_wrist?: number; t_overhead?: number; caption?: string }

const gate = (f: ReplayFeed) => f.all.find((e) => e.m.kind === "release_gate")?.t ?? f.all.find((e) => e.m.kind === "grasp_check")?.t ?? f.all.find((e) => e.m.kind === "place")?.t ?? f.t0 + 6;

/** The pair named in results/v4/two_eyes.json, otherwise the newest scene recorded in both modes. */
export function usePair(spec?: Spec): Pair | null {
  const { data: runs } = useApi<any[]>("/api/runs"), [p, set] = useState<Pair | null>(null);
  useEffect(() => {
    if (!runs || p) return;
    const done = runs.filter((r) => !r.live && r.bytes > 5e5 && r.mode === "full");
    let w = spec && runs.find((r) => r.run === spec.wrist)?.run, o = spec && runs.find((r) => r.run === spec.overhead)?.run, s = w && o ? spec : undefined;
    if (!w || !o) for (const x of done.filter((r) => r.camera_mode === "overhead_wrist")) {
      const y = done.find((r) => r.camera_mode === "overhead_only" && r.seed === x.seed && r.condition === x.condition && r.source === x.source && (r.disturb || "") === (x.disturb || ""));
      if (y) { w = x.run; o = y.run; break; }
    }
    if (!w || !o) return;
    Promise.all([ReplayFeed.load(w), ReplayFeed.load(o)]).then(([a, b]) => { if (a.states.length && b.states.length) set({ a, b, ta: s?.t_wrist ?? gate(a), tb: s?.t_overhead ?? gate(b), caption: s?.caption }); }).catch(() => undefined);
  }, [runs, spec]);
  return p;
}

const BEFORE = 4, AFTER = 4.5;
export function Duo({ pair }: { pair: Pair }) {
  const { a, b, ta, tb } = pair, [hot, setHot] = useState(false), h = useRef(false);
  useEffect(() => {
    let raf = 0, t = -BEFORE, prev = 0;
    const f = (now: number) => {
      raf = requestAnimationFrame(f);
      t += prev ? Math.min(0.1, (now - prev) / 1000) * (Math.abs(t) < 0.8 ? 0.35 : 1) : 0;        // slow motion around the check
      prev = now;
      if (t > AFTER) t = -BEFORE;
      a.seek(ta + t); b.seek(tb + t);
      const x = Math.abs(t) < 0.8;
      if (x !== h.current) { h.current = x; setHot(x); }
    };
    raf = requestAnimationFrame(f);
    return () => cancelAnimationFrame(raf);
  }, [pair]);
  const End = ({ f }: { f: ReplayFeed }) => { const e = f.all.find((x) => x.m.type === "episode_summary")?.m; return e ? <Badge tone={e.success ? "ok" : "danger"}>{e.cubes_correct}/3 sorted in {fmt(e.time_s, 0)} s</Badge> : null; };
  const flags = { candidates: false, badges: true, detail: false, ghosts: false, paths: false, estimates: false, coverage: false, cameras: true, grid: false, contacts: false, forces: false, frames: false, axes: false };
  return <div className="duo" data-testid="duo">{([[a, "overhead_wrist"], [b, "overhead_only"]] as const).map(([f, m]) => (
    <section key={m} className={hot && m === "overhead_wrist" ? "hot" : ""}><header><b>{MODE_NAME[m]}</b><End f={f} /></header>
      <div className="big"><TwinView feed={f} interactive={false} view="gripper" flags={flags} /></div>
      <div className="small">{m === "overhead_wrist" ? <WristPanel feed={f} mode={m} /> : <CameraView feed={f} camera="overhead" showPaths={false} />}</div></section>))}</div>;
}

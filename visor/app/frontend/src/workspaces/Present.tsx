import { ArrowDown } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { ReplayFeed } from "../core/feed";
import { go, useFeed } from "../core/store";
import { Badge, Empty, fmt } from "../design/ui";
import { CONDITIONS } from "../shell/labels";
import type { TwinEngine, View } from "../twin/engine";
import { TwinView } from "../twin/TwinView";
import { useApi } from "./api";
import { VARIANT } from "./Results";
import { wilson } from "./resultsShared";
import { SYSTEM } from "./Modes";
import { Duo, type Pair, usePair } from "./Duo";
import { Action, CameraView, Chances, SOURCE, Waterfall, why } from "./shared";

interface Beat { duo?: boolean; id: string; view: View; t: number; play?: number; ghosts?: number; paths?: number; cand?: number; body: ReactNode }

/** Scroll-driven story. The twin stays pinned and replays one recorded episode; every figure comes from that run or from results/. */
export default function Present() {
  const { data: runs } = useApi<any[]>("/api/runs"), [feed, setFeed] = useState<ReplayFeed | null>(null), [err, setErr] = useState("");
  useEffect(() => {
    if (!runs || feed) return;
    const c = runs.filter((r) => !r.live && r.mode === "full" && r.source === "sim" && r.bytes > 1.5e6);
    (async () => {
      for (const r of c.slice(0, 6)) {                    // newest complete run that succeeded and contains a surprise
        const f = await ReplayFeed.load(r.run).catch(() => null), e = f?.all.find((x) => x.m.type === "episode_summary")?.m;
        if (f && e?.success && f.all.some((x) => x.m.type === "outcome" && x.m.surprise)) { setFeed(f); return; }
      }
      if (c[0]) ReplayFeed.load(c[0].run).then(setFeed).catch((e) => setErr(e.message)); else setErr("none");
    })();
  }, [runs]);
  if (!feed) return <div className="present-empty"><Empty title={err ? "There is no recorded episode to tell the story with" : "Loading a recorded episode"}>{err && <>Run one episode with the world model first. It is recorded automatically. <button className="btn primary" onClick={() => go("operate")}>Open Operate</button></>}</Empty></div>;
  return <Story feed={feed} />;
}

const PairText = ({ pair }: { pair: Pair }) => <><h2>Two eyes against one</h2><p>The same scene twice. On the left the robot also looks through a camera on its wrist; on the right it has only the picture from above.</p><p>{pair.caption || "Before it lets go of a cube, the wrist camera checks where the cube would land. If the answer is the rim, the arm moves first."}</p></>;

function Story({ feed }: { feed: ReplayFeed }) {
  useFeed(feed);
  const { data: R } = useApi<any>("/api/results"), pair = usePair(R?.v4?.two_eyes), eng = useRef<TwinEngine | null>(null), root = useRef<HTMLDivElement>(null), [at, setAt] = useState(0), cur = useRef(0);
  const pick = useMemo(() => {
    const S = feed.steps, cube = (d: any) => (d.futures ?? []).some((f: any) => (f.cube_traj ?? []).length && [0, 1, 2].some((i) => Math.hypot(...[0, 1, 2].map((k) => f.cube_traj.at(-1)[i][k] - f.cube_traj[0][i][k])) > 0.03));
    const carry = S.find((s) => cube(s.m) && s.m.candidates.length > 10) ?? S.find((s) => s.m.candidates.length > 10) ?? S[0];
    const sur = feed.all.find((x) => x.m.type === "outcome" && x.m.surprise), re = sur && S.find((s) => s.t >= sur.t - 1e-3);
    return { d: carry, sur, re, sum: feed.all.find((x) => x.m.type === "episode_summary")?.m };
  }, [feed]);
  const D = pick.d?.m, by = new Map<number, any>((D?.candidates ?? []).map((c: any) => [c.id, c])), a = by.get(D?.chosen), b = by.get(D?.runner_up), T = pick.d?.t ?? 0;
  const t5 = R?.v5?.summary?.modes, t4 = (R?.v4?.trials ?? []).filter((x: any) => x.suite === "gen"), s4 = (v: string) => { if (t5) { const a = (v === "scripted" ? t5.overhead_only?.suites.official.scripted : t5[v]?.suites.official.v5)?.all; return { n: a?.n ?? 0, k: a?.success ?? 0 }; } const r = t4.filter((x: any) => x.variant === v); return { n: r.length, k: r.filter((x: any) => x.success === "True").length }; };
  const res = ["v3", "v2"].find((v) => R?.[v]?.eval_trials?.length), rows = res ? R[res].eval_trials.filter((x: any) => x.tag === "gen") : [];
  const score = (v: string) => { const r = rows.filter((x: any) => x.variant === v); return { n: r.length, k: r.filter((x: any) => x.success === "True").length }; };
  const a5 = R?.v5?.summary?.modes?.overhead_wrist?.suites.official.v5?.protocol?.ablation, abl = res ? R[res].ablation ?? [] : [], cubes = (v: string) => a5 ? a5[v === "full" ? "full_cubes" : "off_cubes"] : abl.filter((x: any) => x.variant === v).reduce((s: number, x: any) => s + +x.cubes_correct, 0), na = a5 ? a5.pairs.length : abl.filter((x: any) => x.variant === "full").length;
  const o = pick.sur?.m, kinds = Object.entries((D?.candidates ?? []).reduce((m: any, c: any) => ({ ...m, [c.source ?? "generator"]: (m[c.source ?? "generator"] ?? 0) + 1 }), {})) as [string, number][];
  const beats: Beat[] = [
    { id: "start", view: "free", t: feed.t0, play: 6, body: <><h1>A robot arm that imagines before it moves</h1><p>VISOR sorts cubes with a learned world model. Before every action it predicts what about {D?.candidates.length ?? 80} different actions would do, and picks the best future.</p><p className="t2">You are looking at a recorded episode: {CONDITIONS.find(([k]) => k === feed.meta.condition)?.[1].toLowerCase()} scene {feed.meta.seed}, replayed from its log. Scroll to take it apart.</p><ArrowDown className="nudge" /></> },
    { id: "look", view: "overhead", t: T, body: <><h2>It looks</h2><p>{feed.meta.camera_mode === "overhead_wrist" ? "One webcam above the table, one on the wrist." : "One webcam above the table."} From the colour picture the robot estimates where the three cubes and bins are, without a depth sensor. It finds its own base position by moving its wrist and watching it.</p><div className="pcam"><CameraView feed={feed} camera="overhead" showPaths={false} /></div></> },
    { id: "propose", view: "free", t: T, cand: 1, body: <><h2>It proposes {D?.candidates.length} actions</h2><p>Each line is one possible 0.8 second motion of the gripper, coloured by how good its future turned out to be.</p><ul className="counts">{kinds.map(([k, n]) => <li key={k}><span className="num xl">{n}</span>{({ generator: "from the action generator", expert: "from the scripted rule", expert_var: "variations of the rule" } as any)[k]}</li>)}</ul></> },
    { id: "imagine", view: "side", t: T, ghosts: 1, paths: 1, body: <><h2>It imagines the outcomes</h2><p>The world model predicts where every cube and the gripper will be 0.4 and 0.8 seconds ahead. The translucent arms are its three best futures; the white ribbon is the cube path it chose.</p><p className="t2">Five models vote. Where they disagree, the action is penalised as uncertain.</p></> },
    { id: "score", view: "front", t: T, ghosts: 0.6, paths: 1, body: <><h2>It picks the best future</h2>{D && <><div className="top"><Action c={a} /><Badge>{SOURCE[a?.source ?? "generator"]}</Badge></div><p className="reason">{why(D)}</p><Chances c={a} /><Waterfall d={D} a={a} b={b} /></>}</> },
    { id: "act", view: "gripper", t: T, play: 4, paths: 1, body: <><h2>It acts, and is already planning</h2><p>Only the first 0.4 seconds are executed. While the arm moves, the next decision is planned from the predicted state, so the arm waits only briefly between moves.</p><p className="figure"><span className="num xxl">{fmt(pick.sum?.latency_mean_ms ?? D?.latency_ms, 0)}<em>ms</em></span><span className="t2">mean decision time in this episode</span></p></> },
    ...(o ? [{ id: "surprise", view: "free" as View, t: pick.sur!.t, body: <><h2>It notices when it was wrong</h2><p>After each action the prediction is compared with the camera. Here the cube ended up</p><p className="figure"><span className="num xxl danger">{fmt(o.prediction_error_m * 1000, 0)}<em>mm</em></span><span className="t2">from where it was predicted. The limit for this phase is {fmt(o.threshold_m * 1000, 0)} mm.</span></p><p>That is a surprise: the plan is thrown away and the robot looks again.</p></> },
      { id: "replan", view: "free" as View, t: pick.re?.t ?? pick.sur!.t, play: 5, ghosts: 1, paths: 1, body: <><h2>Then it replans from what it sees</h2><p>New look, new candidates, new futures. The first moves after a surprise run at half speed.</p>{pick.re && <div className="top"><Action c={pick.re.m.candidates.find((c: any) => c.id === pick.re!.m.chosen)} /></div>}<p className="t2">{feed.all.filter((x) => x.m.type === "outcome" && x.m.surprise).length} surprises in this episode; it ended with {pick.sum?.cubes_correct ?? "?"} of 3 cubes sorted in {fmt(pick.sum?.time_s, 0)} s.</p></> }] : []),
    ...(pair ? [{ id: "two-eyes", view: "free" as View, t: feed.t1, duo: true, body: <PairText pair={pair} /> }] : []),
    { id: "ask", view: "gripper", t: T, ghosts: 1, paths: 1, body: <><h2>Ask it: what if?</h2><p>Stop at any past decision, pick another action, and the simulator plays it out from exactly the same moment. Next to it stands what the model had imagined.</p><p className="t2">This is how you can check the imagination yourself, including the futures it rejected.</p><div className="chips"><button className="btn" onClick={() => go("whatif")}>Open What-If</button><button className="btn" onClick={() => go("theatre")}>Open the Imagination Theatre</button></div></> },
    { id: "trust", view: "side", t: feed.t1, body: <><h2>What if a hand reaches in?</h2><p>The camera above the table also watches for hands. The arm stops at once and moves on only when the table is clear and a person has confirmed it. This check does not use the world model.</p><p>A second twin follows the same commands as the arm. If the two drift apart, you see it before it matters.</p><div className="chips"><button className="btn" onClick={() => go("safety")}>Safety</button><button className="btn" onClick={() => go("twin")}>Twin</button><button className="btn" onClick={() => go("judge")}>Judge Mode</button></div></> },
    { id: "results", view: "top", t: feed.t1, body: <><h2>Does it work?</h2>{t5 || t4.length ? <><p>{s4("overhead_wrist").n} scenes the system had never seen, with new layouts, lights, tables and base positions. Scenes with all three cubes sorted:</p><div className="prates">{["overhead_wrist", "overhead_only", "scripted"].map((v) => { const s = s4(v); if (!s.n) return null; const [l, h] = wilson(s.k, s.n); return <div key={v}><span>{SYSTEM[v]}</span><span className="rate"><i style={{ left: `${l * 100}%`, width: `${(h - l) * 100}%` }} /><b className={v === "overhead_wrist" ? "hi" : ""} style={{ left: `${(100 * s.k) / s.n}%` }} /></span><span className="num">{s.k}/{s.n}</span></div>; })}</div><p className="t2">Bars are 95 % intervals. They overlap when the difference is not statistically clear.</p></> : rows.length ? <><p>{score("full").n} scenes the system had never seen, with new layouts, lights, tables and base positions. Scenes with all three cubes sorted{res === "v2" ? " (v2; the v3 test has not been run yet)" : ""}:</p><div className="prates">{["full", "scripted", "random"].map((v) => { const s = score(v); if (!s.n) return null; const [l, h] = wilson(s.k, s.n); return <div key={v}><span>{VARIANT[v]}</span><span className="rate"><i style={{ left: `${l * 100}%`, width: `${(h - l) * 100}%` }} /><b className={v === "full" ? "hi" : ""} style={{ left: `${(100 * s.k) / s.n}%` }} /></span><span className="num">{s.k}/{s.n}</span></div>; })}</div><p className="t2">Bars are 95 % intervals. They overlap when the difference is not statistically clear.</p></> : <p className="t2">No frozen test results yet.</p>}</> },
    { id: "why", view: "free", t: feed.t1, body: <><h2>What the imagination is worth</h2>{na ? <><p>Same scenes, same proposed actions, same time budget. One system chooses by prediction, the other at random.</p><div className="versus"><div><span className="num xxl">{cubes("full")}<em>/ {na * 3}</em></span>cubes with prediction</div><div><span className="num xxl t2">{cubes("random")}<em>/ {na * 3}</em></span>cubes without</div></div></> : <p className="t2">The paired comparison has not been run yet.</p>}<p className="t2">Everything here runs in simulation and on a mock of the SO-101. It has not yet moved a physical arm.</p><div className="chips"><button className="btn primary" onClick={() => go("operate")}>Run it live</button><button className="btn" onClick={() => go("results")}>All results</button></div></> },
  ];
  const B = useRef(beats);
  B.current = beats;
  useEffect(() => {
    const el = root.current!;
    const on = () => {
      const secs = [...el.querySelectorAll<HTMLElement>("section.beat")], mid = el.scrollTop + el.clientHeight * 0.55;
      let i = secs.findIndex((s) => s.offsetTop + s.offsetHeight > mid);
      if (i < 0) i = secs.length - 1;
      if (i !== cur.current) { cur.current = i; setAt(i); }
    };
    el.addEventListener("scroll", on, { passive: true });
    let raf = 0, hold = 0;
    const f = (n: number) => {
      raf = requestAnimationFrame(f);
      const b = B.current[cur.current], e = eng.current;
      if (b.play) { if (!feed.playing && n > hold) { if (feed.cursor >= b.t + b.play - 0.05 || feed.cursor < b.t - 0.05) feed.seek(b.t); feed.playing = true; } feed.speed = 1; feed.tick(n); if (feed.cursor > b.t + b.play) { feed.playing = false; hold = n + 900; } }
      else feed.tick(n);
      if (e) { const R = e.reveal; R.ghosts += ((b.ghosts ?? 0) - R.ghosts) * 0.1; R.paths += ((b.paths ?? 0) - R.paths) * 0.1; R.candidates += ((b.cand ?? 0) - R.candidates) * 0.1; }
    };
    raf = requestAnimationFrame(f);
    return () => { el.removeEventListener("scroll", on); cancelAnimationFrame(raf); };
  }, [feed]);
  useEffect(() => { const b = beats[at]; feed.playing = false; feed.seek(b.t); eng.current?.setView(b.view, 1100); }, [at]);
  return (
    <div className="present" ref={root} tabIndex={0} aria-label="VISOR story">
      <div className="pin"><TwinView feed={feed} ref={eng} interactive={false} flags={{ ghosts: true, paths: true, candidates: true, detail: false, badges: true, errors: true, contacts: false, forces: false, collision: false, frames: false, axes: false, wireframe: false, transparent: false, effort: false, geofence: false, reach: false, cameras: false, com: false, sites: false }} />
        {beats[at]?.duo && pair && <Duo pair={pair} />}
        <ol className="ticks" aria-hidden>{beats.map((b, i) => <li key={b.id} className={i === at ? "on" : ""} />)}</ol></div>
      <div className="beats">{beats.map((b, i) => <section key={b.id} className={`beat ${i === at ? "on" : ""}`} data-beat={b.id}><div>{b.body}</div></section>)}</div>
    </div>
  );
}

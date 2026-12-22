/** What-If Explorer: re-simulate a scene up to one decision, then run the action the planner chose AND its best
 *  rivals from the very same simulator snapshot. Each card shows what the world model imagined (ring) against what
 *  physics really did (dot), the score broken into its terms, and what actually happened (held, binned, contacts).
 *  Sim only: it never touches hardware. */
import { CircleCheck, Play, RotateCcw, Star } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useUi } from "../core/store";
import { Badge, Empty, Panel } from "../design/ui";
import { useApi } from "./api";

interface Row {
  id: number; chosen: boolean; kind: string; cube: number; bin: number; label: string; score: number;
  terms: Record<string, number>; p_events: Record<string, number>; uncertainty: number;
  err16_mm: number[]; moved_mm: number[]; true: { collision_steps: number; contact_steps: number; held: boolean[]; in_bin: number[] };
  picture: string;
}
interface Result { seed: number; condition: string; step: number; camera_mode: string; checkpoint?: string; n_candidates: number; rows: Row[]; note: string; seconds?: number; error?: string }
interface Item { name: string; seed: number; condition: string; step: number; camera_mode: string; n_candidates: number; chosen: string }

const CONDS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"];
const COLOR = ["red", "green", "blue"];
const TERM_ORDER = ["progress", "grasp", "place", "collision", "drop", "uncertainty"];
const nice = (l: string) => l.replace(/cube(\d)/g, (_, i) => `${COLOR[+i]} cube`).replace(/bin(\d)/g, (_, i) => `→ ${COLOR[+i]} bin`);
const fmt = (x: number) => (Math.abs(x) >= 10 ? x.toFixed(1) : Math.abs(x) >= 0.01 ? x.toFixed(2) : x === 0 ? "0" : x.toExponential(0));

function Outcome({ r }: { r: Row }) {
  const held = r.true.held.findIndex(Boolean), binned = r.true.in_bin.map((b, i) => (b >= 0 ? i : -1)).filter((i) => i >= 0);
  return <div className="wi-outcome">
    {held >= 0 ? <Badge tone="info">holding the {COLOR[held]} cube</Badge> : <Badge>gripper empty</Badge>}
    <Badge tone={binned.length ? "ok" : undefined}>{binned.length} in bins</Badge>
    <Badge tone={r.true.collision_steps ? "danger" : r.true.contact_steps ? "warn" : "ok"}>
      {r.true.collision_steps ? `${r.true.collision_steps} collision steps` : r.true.contact_steps ? `${r.true.contact_steps} light-contact steps` : "no contact"}
    </Badge>
  </div>;
}

function Card({ r, best, maxAbs }: { r: Row; best: boolean; maxAbs: number }) {
  const err = Math.max(...r.err16_mm), terms = TERM_ORDER.filter((t) => t in r.terms);
  return (
    <article className={`wi-card${r.chosen ? " chosen" : ""}`} data-testid="wi-card" data-chosen={r.chosen ? "1" : "0"}>
      <header>
        <b>{nice(r.label)}</b>
        {r.chosen && <Badge tone="ok"><Star /> chosen</Badge>}
        {best && !r.chosen && <Badge tone="info">best rival</Badge>}
        <span className="num wi-score">{r.score.toFixed(2)}</span>
      </header>
      <img src={r.picture} alt={`Overhead view after ${nice(r.label)}: rings are the predicted cube positions, dots the real ones`} />
      <div className="wi-terms" aria-label="Score terms">
        {terms.map((t) => {
          const v = r.terms[t], w = Math.min(100, (100 * Math.abs(v)) / (maxAbs || 1));
          return <div key={t} className="wi-term" title={`${t}: ${v}`}>
            <span>{t}</span>
            <div className="wi-bar"><i className={v >= 0 ? "pos" : "neg"} style={{ width: `${Math.max(w, v ? 1.5 : 0)}%` }} /></div>
            <span className="num">{fmt(v)}</span>
          </div>;
        })}
      </div>
      <dl className="wi-facts">
        <dt>Imagined P(collision)</dt><dd className="num">{(100 * r.p_events.collision).toFixed(1)} %</dd>
        <dt>Imagined P(drop)</dt><dd className="num">{(100 * r.p_events.drop).toFixed(1)} %</dd>
        <dt>Prediction error at +16 steps</dt><dd className={`num ${err > 25 ? "warn" : ""}`}>{err.toFixed(1)} mm</dd>
        <dt>Ensemble disagreement</dt><dd className="num">{r.uncertainty.toFixed(4)}</dd>
      </dl>
      <Outcome r={r} />
    </article>
  );
}

export default function WhatIf() {
  const mode = useUi((x) => x.status.camera_mode) || "overhead_wrist";
  const { data: list, reload } = useApi<{ items: Item[] }>("/api/whatif");
  const [res, setRes] = useState<Result | null>(null), [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const [seed, setSeed] = useState(1300000), [cond, setCond] = useState("standard"), [step, setStep] = useState(5), [m, setM] = useState<string>(mode);

  const open = async (name: string) => {
    setErr("");
    try { setRes(await fetch(`/api/whatif/${encodeURIComponent(name)}`).then((q) => q.json())); } catch (e) { setErr(String(e)); }
  };
  useEffect(() => { if (!res && list?.items?.length) open(list.items[0].name); }, [list]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async () => {
    setBusy(true); setErr("");
    try {
      const x: Result = await fetch("/api/whatif/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seed, condition: cond, step, mode: m }) }).then((q) => q.json());
      if (x.error) setErr(x.error); else { setRes(x); reload(); }
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  const view = useMemo(() => {
    if (!res?.rows?.length) return null;
    const maxAbs = Math.max(...res.rows.flatMap((r) => Object.values(r.terms).map(Math.abs)));
    const rivals = res.rows.filter((r) => !r.chosen), best = rivals.length ? rivals.reduce((a, b) => (b.score > a.score ? b : a)) : null;
    const chosen = res.rows.find((r) => r.chosen)!;
    const errs = res.rows.map((r) => Math.max(...r.err16_mm));
    return { maxAbs, best, chosen, meanErr: errs.reduce((a, b) => a + b, 0) / errs.length, worstErr: Math.max(...errs) };
  }, [res]);

  return (
    <div className="whatif" data-testid="whatif">
      <aside className="wi-side">
        <Panel title="Explore a decision" sub="sim only" pad>
          <label className="wi-field">Scene seed<input className="field num" type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} data-testid="wi-seed" /></label>
          <label className="wi-field">Condition<select className="field" value={cond} onChange={(e) => setCond(e.target.value)}>{CONDS.map((c) => <option key={c} value={c}>{c.replace("_", " ")}</option>)}</select></label>
          <label className="wi-field">Decision number<input className="field num" type="number" min={1} max={60} value={step} onChange={(e) => setStep(Math.max(1, +e.target.value))} data-testid="wi-step" /></label>
          <label className="wi-field">Camera mode<select className="field" value={m} onChange={(e) => setM(e.target.value)}><option value="overhead_wrist">overhead + wrist</option><option value="overhead_only">overhead only</option></select></label>
          <button className="btn primary wide" onClick={run} disabled={busy} data-testid="wi-run">{busy ? <RotateCcw className="spin" /> : <Play />}{busy ? "Simulating every option…" : "Fork the future"}</button>
          {err && <p className="danger wi-err" role="alert">{err}</p>}
        </Panel>
        <Panel title="Saved explorations" sub={`${list?.items?.length ?? 0} saved`}>
          <ul className="wi-list">
            {(list?.items ?? []).map((it) => (
              <li key={it.name}><button className={`wi-item${res && `${res.seed}_${res.condition}_${res.step}_${res.camera_mode}` === it.name ? " on" : ""}`} onClick={() => open(it.name)}>
                <b className="num">{it.seed}</b> <span>{it.condition.replace("_", " ")} · decision {it.step}</span>
                <span className="t2">{it.camera_mode === "overhead_only" ? "overhead only" : "overhead + wrist"} · chose {nice(it.chosen)}</span>
              </button></li>
            ))}
          </ul>
        </Panel>
      </aside>
      <section className="wi-main">
        {!res || !view ? <Empty title="Pick a scene and a decision">The planner's choice and its best rivals are run from the same frozen moment, so you can see what would really have happened.</Empty> : <>
          <div className="wi-head">
            <div>
              <h2>Seed {res.seed} · {res.condition.replace("_", " ")} · decision {res.step}</h2>
              <p className="t2">{res.n_candidates} candidates scored; showing the chosen action and the best variant of each other action. {res.note}</p>
            </div>
            <div className="wi-kpis">
              <div><span>chosen</span><b>{nice(view.chosen.label)}</b></div>
              <div><span>score margin</span><b className="num">{view.best ? (view.chosen.score - view.best.score).toFixed(2) : "–"}</b></div>
              <div><span>mean error +16</span><b className="num">{view.meanErr.toFixed(1)} mm</b></div>
              <div><span>worst error</span><b className="num">{view.worstErr.toFixed(1)} mm</b></div>
            </div>
          </div>
          <p className="wi-legend"><CircleCheck /> ring = where the world model imagined each cube after 16 steps (0.8 s) · dot = where physics put it</p>
          <div className="wi-grid">{res.rows.map((r) => <Card key={r.id} r={r} best={r === view.best} maxAbs={view.maxAbs} />)}</div>
        </>}
      </section>
    </div>
  );
}

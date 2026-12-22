/** Judge Mode: the finale trial runner's live view. Scoreboard (PS score estimate so far), the current trial with its
 *  placement guide, the operator's pending question, every unit with its outcome, and one unit's record + video. */
import { CheckCircle2, Circle, CircleDot, FileDown, Lock, RotateCcw, ShieldCheck, TriangleAlert } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Badge, Empty, fmt, Panel } from "../design/ui";
import { Split } from "../shell/Split";
import { live, useFeed, useUi } from "../core/store";
import { CameraView, why } from "./shared";

type Unit = { uid: string; trial_id: string; arm: string; block: string; condition: string; seed: number; state: string; attempts: number;
  void: number; cubes?: number; success?: boolean; auto?: number; override?: boolean; time_s?: number; latency?: number; collision?: number; holds?: number };
type Agg = { n: number; success: number; cubes: number; cube_acc: number; time_s: number; collision: number; contact_light: number; safety_hold: number;
  operator_estop: number; latency: { mean: number | null; p95: number | null } };
type Session = { id: string; protocol: string; backend: string; camera_mode: string; created: string; finished: string | null; freeze: any;
  geometry: string; units: Unit[]; current: (Unit & { scene: any; guide: string | null }) | null; pending: any; journal: any[]; sheets: string | null;
  scoreboard: { score_estimate?: Record<string, number>; so_far?: Record<string, string>; blocks?: Record<string, Agg>; per_condition?: Record<string, Record<string, Agg>>;
    ablation?: { full: number; off: number; p_mcnemar: number; pairs: any[] }; progress?: { done: number; total: number }; overrides?: number; void_attempts?: number } };

const COND: Record<string, string> = { standard: "Standard", layout: "Layout", lighting: "Lighting", surface: "Surface", base_relocation: "Base moved", combined: "Combined" };
const PHASES = [["freeze", "Freeze verified"], ["placing", "Scene placed"], ["zone", "Zone clear"], ["running", "Autonomous run"], ["scoring", "Scored + confirmed"], ["done", "Recorded"]];

function usePoll<T>(url: string | null, ms = 1000): { data: T | null; error: string } {
  const [data, set] = useState<T | null>(null), [error, setErr] = useState("");
  useEffect(() => {
    if (!url) return;
    let dead = false, t = 0;
    const tick = () => fetch(url).then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d) => { if (!dead) { set(d); setErr(""); } }).catch((e) => { if (!dead) setErr(String(e.message)); })
      .finally(() => { if (!dead) t = window.setTimeout(tick, ms); });
    tick();
    return () => { dead = true; clearTimeout(t); };
  }, [url, ms]);
  return { data, error };
}

const ScoreTile = ({ label, value, of, note }: { label: string; value?: number; of: number; note?: string }) => (
  <div className="jscore">
    <span className="t3">{label}</span>
    <b className="num">{value === undefined ? "–" : fmt(value, 1)}<em>/ {of}</em></b>
    <span className="t3 small">{note ?? "no trials yet"}</span>
  </div>
);

function Scoreboard({ s }: { s: Session }) {
  const sb = s.scoreboard ?? {}, sc = sb.score_estimate ?? {}, so = sb.so_far ?? {};
  const pc = sb.per_condition ?? {}, rows = Object.entries(pc).flatMap(([b, cs]) => Object.entries(cs).map(([c, a]) => ({ b, c, a })));
  return (
    <Panel title="Scoreboard" sub={`so far · ${sb.progress?.done ?? 0} of ${sb.progress?.total ?? s.units.length} units`}>
      <div className="jscores">
        {s.protocol === "ps_mixed" ? <ScoreTile label="Mixed full success" value={sc.mixed_full_success} of={25} note={so.mixed_full_success} />
          : <><ScoreTile label="Autonomous sorting" value={sc.autonomous_sorting} of={25} note={so.autonomous_sorting} />
            <ScoreTile label="Generalization" value={sc.generalization} of={25} note={so.generalization} /></>}
      </div>
      <p className="t3 small pad-x">Estimates from completed trials only: full success rate × 25 (generalization: mean over the changed conditions). Final points are the judges'.</p>
      <table className="tbl jtbl">
        <thead><tr><th>Block</th><th>Condition</th><th className="r">Sorted</th><th className="r">Cubes</th><th className="r">Time</th><th className="r">Contacts</th><th className="r">Holds</th><th className="r">Plan ms</th></tr></thead>
        <tbody>{rows.length ? rows.map(({ b, c, a }) => (
          <tr key={b + c}><td className="t3">{b}</td><td>{COND[c] ?? c}</td><td className="r num">{a.success}/{a.n}</td><td className="r num">{fmt(a.cube_acc * 100, 0)}%</td>
            <td className="r num">{fmt(a.time_s, 1)}<em>s</em></td><td className="r num">{a.collision}{a.contact_light ? <span className="t3"> +{a.contact_light}</span> : null}</td>
            <td className="r num">{a.safety_hold}</td><td className="r num">{a.latency?.mean == null ? "–" : fmt(a.latency.mean, 0)}</td></tr>
        )) : <tr><td colSpan={8} className="t3">No completed trials yet.</td></tr>}</tbody>
      </table>
      {sb.ablation && (
        <div className="jablation">
          <h3 className="h">Ablation pairs <span className="t3">same scene, prediction off</span></h3>
          <div className="jpairs">{sb.ablation.pairs.map((p: any) => (
            <span key={p.trial_id} className="jpair" title={`${p.trial_id} ${COND[p.condition] ?? p.condition}: full ${p.full_cubes}/3, prediction off ${p.off_cubes}/3`}>
              <i className={p.full_success ? "ok" : "bad"} /><i className={p.off_success ? "ok" : "bad"} /></span>))}</div>
          <p className="num">full {sb.ablation.full} · off {sb.ablation.off} of {sb.ablation.pairs.length} · McNemar p = {fmt(sb.ablation.p_mcnemar, 3)}</p>
        </div>
      )}
      <p className="t3 small pad-x">{sb.overrides ?? 0} operator overrides · {sb.void_attempts ?? 0} void attempts (interrupted, re-run, never counted)</p>
    </Panel>
  );
}

function Question({ s }: { s: Session }) {
  const q = s.pending, [reason, setReason] = useState(""), [busy, setBusy] = useState(false), [msg, setMsg] = useState("");
  const send = async (body: any) => {
    setBusy(true); setMsg("");
    const r = await fetch(`/api/judge/session/${s.id}/answer`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ id: q.id, ...body }) });
    setBusy(false); setMsg(r.ok ? "Sent" : "That question is no longer open"); setReason("");
  };
  if (!q || s.current?.state === "done") return null;
  if (q.kind === "placement") {
    const st = q.payload?.status, ready = !!st?.placed;
    return (<div className="jq" role="group" aria-label="Placement">
      <b>{ready ? "Every object is in tolerance" : `${st?.n_ok ?? 0} of ${st?.n ?? 6} in tolerance`}</b>
      <ul className="jobjs">{(st?.objects ?? []).map((o: any) => <li key={o.name} className={o.ok ? "ok" : "warn"}>{o.ok ? <CheckCircle2 /> : <CircleDot />}<span>{o.name}</span><span className="t2">{o.hint}</span></li>)}</ul>
      <div className="row">
        <button className="btn" disabled={busy} onClick={() => send({ text: "" })}><RotateCcw size={14} />Measure again</button>
        <button className="btn primary" disabled={busy || !ready} onClick={() => send({ text: "go" })} data-testid="judge-go">Start the trial</button>
        <input className="field" placeholder="reason to start anyway" value={reason} onChange={(e) => setReason(e.target.value)} aria-label="Override reason" />
        <button className="btn ghost" disabled={busy || !reason.trim()} onClick={() => send({ text: `override ${reason}` })}>Override</button>
      </div>{msg && <span className="t3">{msg}</span>}</div>);
  }
  if (q.kind === "zone") return (<div className="jq"><b>Is the workspace clear of hands and objects?</b>
    <div className="row"><button className="btn primary" disabled={busy} onClick={() => send({ text: "clear", answer: "clear" })}><ShieldCheck size={14} />Workspace clear</button></div></div>);
  if (q.kind === "score") {
    const a = q.payload?.auto;
    return (<div className="jq"><b>Automatic score: {a?.n_sorted}/3 sorted</b><span className="t2">{a?.detail} · from {a?.source}</span>
      <div className="row"><button className="btn primary" disabled={busy} onClick={() => send({ n_sorted: a?.n_sorted, reason: "" })} data-testid="judge-confirm">Confirm {a?.n_sorted}/3</button>
        {[0, 1, 2, 3].filter((n) => n !== a?.n_sorted).map((n) => <button key={n} className="btn ghost" disabled={busy || !reason.trim()} onClick={() => send({ n_sorted: n, reason })}>Set {n}/3</button>)}
        <input className="field" placeholder="reason for a correction (required)" value={reason} onChange={(e) => setReason(e.target.value)} aria-label="Correction reason" /></div>{msg && <span className="t3">{msg}</span>}</div>);
  }
  return null;
}

function Finished({ s }: { s: Session }) {
  const full = s.units.filter((u) => u.arm === "full" && u.block !== "ablation" && u.state === "done"), ab = s.scoreboard?.ablation;
  const cubes = full.reduce((n, u) => n + (u.cubes ?? 0), 0), times = full.map((u) => u.time_s ?? 0).filter(Boolean);
  const cells: [string, string, string][] = [["All three cubes sorted", `${full.filter((u) => u.success).length}/${full.length}`, "scored trials"], ["Cubes sorted", `${cubes}/${3 * full.length}`, "scored trials"]];
  if (times.length) cells.push(["Mean time", `${fmt(times.reduce((a, b) => a + b, 0) / times.length, 1)} s`, "per trial"]);
  if (ab?.pairs?.length) cells.push(["Prediction on / off", `${ab.full} / ${ab.off}`, `of ${ab.pairs.length} pairs, same scenes`]);
  return (
    <Panel title="Session complete" sub={`finished ${s.finished}`}>
      <div className="jdone" data-testid="judge-finished">{cells.map(([k, v, n]) => <div key={k} className="jscore"><span className="t3">{k}</span><b className="num">{v}</b><span className="t3 small">{n}</span></div>)}</div>
      <p className="t3 small pad-x">Select a trial below for its record and video. The report and the scorecards come from scripts/make_report_v5.py.</p>
    </Panel>
  );
}

function Current({ s }: { s: Session }) {
  const u = s.current, st = useUi((x) => x.status);
  useFeed(live);
  if (!u && s.finished) return <Finished s={s} />;
  if (!u) return <Panel title="Current trial"><Empty title="No trial pending">Start or resume a session with scripts/judge_mode.py.</Empty></Panel>;
  const at = { pending: 0, placing: 1, running: 3, scoring: 4, done: 6 }[u.state] ?? 0;
  const onair = u.state === "running" && st.state === "running" && !!st.external, d = live.decision;
  return (
    <Panel title={<>Trial <span className="num">{u.trial_id}</span> <Badge tone="info">{COND[u.condition] ?? u.condition}</Badge>{u.arm !== "full" && <Badge tone="warn">prediction off</Badge>}</>}
      sub={`${u.block} · seed ${u.seed} · attempt ${u.attempts + (u.state === "pending" ? 1 : 0)}`}>
      <ol className="jphases">{PHASES.map(([k, label], i) => <li key={k} className={i < at ? "done" : i === at ? "now" : ""}>{i < at ? <CheckCircle2 /> : i === at ? <CircleDot /> : <Circle />}<span>{label}</span></li>)}</ol>
      <div className="jcur">
        {onair ? <div className="jguide live" data-testid="judge-live"><CameraView feed={live} camera="overhead" /></div> : u.guide ? <img className="jguide" src={u.guide} alt="Placement guide: target outlines over the live overhead picture, green when an object is in tolerance" />
          : <div className="jguide empty"><span className="t3">The placement guide appears here when the operator places the scene.</span></div>}
        <div className="stack">
          <p className="jins">{u.scene?.instruction}</p>
          <p className="t3 small">{phaseNote(s, u)}</p>
          {onair && d && <p className="jwhy">{why(d)}</p>}
          <Question s={s} />
        </div>
      </div>
    </Panel>
  );
}

const phaseNote = (s: Session, u: Unit) => {
  const j = [...s.journal].reverse().find((e) => e.uid === u.uid && e.event === "state");
  return j ? `${j.state} since ${j.t.slice(11)}` : "waiting for the runner";
};

function UnitDetail({ sid, uid, close }: { sid: string; uid: string; close: () => void }) {
  const { data: r } = usePoll<any>(`/api/judge/session/${sid}/unit/${uid}`, 60000);
  if (!r) return <Empty title="Loading the record" />;
  return (
    <div className="jdetail">
      <div className="row"><b className="num">{uid}</b><Badge tone={r.success ? "ok" : "danger"}>{r.cubes_correct}/3 sorted</Badge>{r.operator?.override && <Badge tone="warn">operator override</Badge>}<span className="grow" /><button className="btn ghost" onClick={close}>Close</button></div>
      {r.media?.video ? <video src={r.media.video} controls muted className="jvideo" /> : r.media?.final ? <img src={r.media.final} className="jvideo" alt="Final overhead picture" /> : null}
      <dl className="kv">
        <div><dt>Automatic score</dt><dd>{r.auto?.n_sorted}/3 · {r.auto?.detail}</dd></div>
        <div><dt>Operator</dt><dd>{r.operator?.override ? `set ${r.operator.n_sorted}/3: ${r.operator.reason}` : "confirmed"} ({r.operator?.by})</dd></div>
        <div><dt>Robot time</dt><dd className="num">{fmt(r.sim_time_s, 1)} s · wall {fmt(r.wall_s, 1)} s</dd></div>
        <div><dt>Retries · surprises</dt><dd className="num">{r.retries} · {r.surprises}</dd></div>
        <div><dt>Safety</dt><dd>{r.operator_estop} operator stops · {r.auto_hard_stop} automatic stops · {r.safety_hold} holds · {r.collision} collisions · {r.contact_light} light contacts</dd></div>
        <div><dt>Planning latency</dt><dd className="num">mean {fmt(r.latency?.mean, 0)} ms · p95 {fmt(r.latency?.p95, 0)} ms · {r.latency?.n} decisions</dd></div>
        <div><dt>Placement</dt><dd>{r.placement?.exact ? "exact (simulation)" : `${r.placement?.rounds?.length ?? 0} guide rounds${r.placement?.override ? `, override: ${r.placement.override.reason}` : ""}`}</dd></div>
        <div><dt>Freeze</dt><dd className="num">{r.freeze?.name} · code {r.freeze?.code_hash}</dd></div>
      </dl>
    </div>
  );
}

export default function Judge() {
  const { data: list } = usePoll<{ sessions: any[]; current: string | null }>("/api/judge/sessions", 4000);
  const [pick, setPick] = useState<string | null>(null), [open, setOpen] = useState<string | null>(null);
  const sid = pick ?? list?.current ?? list?.sessions?.[0]?.id ?? null;
  const { data: s, error } = usePoll<Session>(sid ? `/api/judge/session/${sid}` : null, 1000);
  const units = useMemo(() => s?.units ?? [], [s]);
  if (!list) return <Empty title="Loading Judge Mode" />;
  if (!list.sessions.length) return <Empty title="No trial sessions yet">Run <code>python scripts/judge_mode.py --backend sim</code> (rehearsal) or <code>--backend real --real</code> (finale) to start one.</Empty>;
  return (
    <div className="judge">
      <header className="jhead">
        <select className="field" value={sid ?? ""} onChange={(e) => setPick(e.target.value)} aria-label="Session">
          {list.sessions.map((x) => <option key={x.id} value={x.id}>{x.id} · {x.done}/{x.total}{x.finished ? " · complete" : ""}</option>)}</select>
        {s && <>
          <Badge tone={s.backend === "real" ? "danger" : s.backend === "mock" ? "warn" : "info"}>{s.backend.toUpperCase()}</Badge>
          <Badge>{s.camera_mode === "overhead_wrist" ? "Overhead + wrist" : "Overhead only"}</Badge>
          <span className="jlock" title={`Models, config and code verified against freeze ${s.freeze?.name} before every trial`}><Lock size={14} /><span>{s.freeze?.name}</span><code>{s.freeze?.code_hash}</code></span>
          <span className="grow" />
          {s.sheets && <a className="btn ghost" href={s.sheets} target="_blank" rel="noreferrer"><FileDown size={14} />Placement sheets</a>}
        </>}
        {error && <span className="danger"><TriangleAlert size={14} /> {error}</span>}
      </header>
      {s && <Split id="judge" sizes={[44, 56]}>
        <Scoreboard s={s} />
        <Split id="judge-r" dir="col" sizes={[56, 44]}>
          <Current s={s} />
          <Panel title="Trials" sub={`${units.filter((u) => u.state === "done").length} done`}>
            {open ? <UnitDetail sid={s.id} uid={open} close={() => setOpen(null)} /> :
              <div className="junits">{units.map((u) => (
                <button key={u.uid} className={`junit ${u.state} ${u.state === "done" ? (u.success ? "win" : "loss") : ""}`} disabled={u.state !== "done"} onClick={() => setOpen(u.uid)}
                  title={`${u.uid} · ${COND[u.condition] ?? u.condition} · ${u.state}${u.void ? ` · ${u.void} void attempt(s)` : ""}`}>
                  <span className="num">{u.trial_id}{u.arm !== "full" ? "·off" : ""}</span>
                  <span className="jc">{u.state === "done" ? `${u.cubes}/3` : u.state === "pending" ? "" : "…"}{u.override ? "*" : ""}</span>
                  {u.void ? <i className="jvoid" aria-label="void attempt" /> : null}
                </button>))}</div>}
          </Panel>
        </Split>
      </Split>}
    </div>
  );
}

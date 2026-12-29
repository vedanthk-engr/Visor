/** Judge Mode: the finale trial runner's live view. Scoreboard (PS score estimate so far), the current trial with its
 *  placement guide, the operator's pending question, every unit with its outcome, and one unit's record + video. */
import { BookOpen, CheckCircle2, Circle, CircleDot, FileDown, FileText, LogOut, Play, Lock, RotateCcw, ShieldCheck, TriangleAlert } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Badge, Empty, fmt, Panel } from "../design/ui";
import { Split } from "../shell/Split";
import { command, engineTo, live, start, toastError, useFeed, useUi } from "../core/store";
import { PlacingButtons } from "../shell/Arm";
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

/** Start, continue or leave a session: the arm (or the rehearsal rig) of this window does the trials. */
function Sessions({ list, sid, close, pick }: { list: any[]; sid: string | null; close: () => void; pick: (id: string | null) => void }) {
  const s = useUi((x) => x.status), t = s.station, [f, set] = useState({ protocol: "ps_official", n_standard: 25, n_changed: 25, n_ablation: 10, n_mixed: 25, speed: "slow", refreeze: false, sheets: false });
  const [left, setLeft] = useState<any[]>([]);
  useEffect(() => setLeft(list.filter((x) => x.backend === s.source && x.camera_mode === s.camera_mode && !x.finished && x.done < x.total)), [list, s.source, s.camera_mode]);
  if (!t) return <Panel title="Trials" pad><Empty title="Connect a rig first">Trials run on the real arm or on the rehearsal rig.{s.engine ? <span className="row gap center"><button className="btn primary" onClick={() => engineTo("real")}>Connect the real arm</button><button className="btn" onClick={() => engineTo("mock")}>Rehearsal</button></span> : " Start VISOR with Start_VISOR.bat."}</Empty></Panel>;
  const go = (body: any) => command("trials", { speed: f.speed, refreeze: f.refreeze, ...body }).then((r) => { if (r.ok) { pick(null); close(); } });
  const num = (k: "n_standard" | "n_changed" | "n_ablation" | "n_mixed", label: string, max: number) => <label className="jnum"><span>{label}</span><input className="field num" type="number" min={0} max={max} value={f[k]} onChange={(e) => set({ ...f, [k]: Math.max(0, Math.min(max, +e.target.value || 0)) })} /></label>;
  const ready = t.phase === "placing" && !t.trial;
  return (
    <Panel title="New trial session" sub={s.source === "real" ? "on the real arm" : "rehearsal, nothing physical moves"} pad actions={list.length ? <button className="btn ghost sm" onClick={close}>Close</button> : undefined}>
      <div className="stack jnew" data-testid="judge-new">
        <div className="speedrow"><b>Protocol</b><div className="seg" role="radiogroup" aria-label="Protocol">{[["ps_official", "Official"], ["ps_mixed", "Mixed"]].map(([k, l]) => <button key={k} role="radio" aria-checked={f.protocol === k} onClick={() => set({ ...f, protocol: k })}>{l}</button>)}</div></div>
        <div className="row gap">{f.protocol === "ps_official" ? <>{num("n_standard", "Standard scenes", 25)}{num("n_changed", "Changed conditions", 25)}</> : num("n_mixed", "Mixed scenes", 25)}{num("n_ablation", "Pairs with prediction off", 10)}</div>
        <div className="speedrow"><b>Speed</b><div className="seg" role="radiogroup" aria-label="Speed">{t.speeds.map((x) => <button key={x.id} role="radio" aria-checked={x.id === f.speed} disabled={!x.ok} onClick={() => set({ ...f, speed: x.id })}>{x.label}</button>)}</div>
          {t.speeds.some((x) => !x.ok) && <span className="t3">Faster speeds: after {t.need} clean slow runs in a row ({t.clean} done).</span>}</div>
        <p className="t2">Scenes that move the arm's base are left out, because the base is clamped and calibrated by touch. The session record says so.{s.source === "real" && " Models, code and calibration are frozen when the first session starts and checked before every trial."}</p>
        <div className="row gap"><label className="chk"><input type="checkbox" checked={f.sheets} onChange={(e) => set({ ...f, sheets: e.target.checked })} /> Placement sheets (PDF)</label>
          {s.source === "real" && <label className="chk" title="Only when the start says that the freeze does not match any more"><input type="checkbox" checked={f.refreeze} onChange={(e) => set({ ...f, refreeze: e.target.checked })} /> Freeze again</label>}</div>
        <div className="row gap"><button className="btn primary big" disabled={!ready} onClick={() => go(f)} data-testid="judge-new-go"><Play />Begin the trials</button>{!ready && <span className="t3">{t.phase === "checking" ? "One moment" : "The arm is busy"}</span>}</div>
        {left.length > 0 && <><h3 className="h">Continue a session</h3>{left.slice(0, 5).map((x) => <div key={x.id} className="row gap"><button className="btn sm" disabled={!ready} onClick={() => go({ resume: x.id })} data-testid="judge-resume"><RotateCcw size={14} />Continue</button><span className="num t2">{x.id} · {x.done} of {x.total} done</span></div>)}</>}
      </div>
    </Panel>
  );
}

/** Placing and starting one trial from here. */
function PlaceTrial() {
  const t = useUi((x) => x.status.station)!, [why, setWhy] = useState(""), u = t.trial!;
  if (t.phase !== "placing") return <p><b className="jbig">{t.phase === "countdown" ? `Hands off! ${t.left ?? 0}` : t.phase === "running" ? "Sorting" : t.phase === "parking" ? "Folding down" : t.phase === "checking" ? t.hint : ""}</b></p>;
  return (
    <div className="jq" role="group" aria-label="Placement" data-testid="judge-place">
      <b className={t.ready ? "ok" : "warn"}>{t.ready ? "Every object is in its place" : t.hint || "measuring"}</b>
      {u.note && <span className="warn">{u.note}</span>}
      <div className="row"><button className="btn primary" disabled={!t.ready} onClick={() => start()} data-testid="judge-start"><Play size={14} />Start the trial</button><PlacingButtons /></div>
      {!t.ready && t.override && <div className="row"><input className="field" placeholder="reason to start anyway (is recorded)" value={why} onChange={(e) => setWhy(e.target.value)} aria-label="Override reason" />
        <button className="btn ghost" disabled={!why.trim()} onClick={() => confirm("The arm will move in 3 seconds. Are hands and people out of its reach?") && command("start", { confirm: "MOVE", override: why }).then(() => setWhy(""))}>Start anyway</button></div>}
    </div>
  );
}

/** Report and judge pack from every result on disk. */
function Report() {
  const { data: r } = usePoll<{ busy: boolean; code: number | null; made: number | null }>("/api/report", 3000), [asked, ask] = useState(false);
  const post = (u: string) => fetch(u, { method: "POST" }).then(async (x) => { if (!x.ok) toastError((await x.json()).error); });
  const busy = asked || !!r?.busy;
  useEffect(() => { if (asked && r?.busy) ask(false); }, [r]);
  return <><button className="btn ghost" disabled={busy} onClick={() => { ask(true); post("/api/report").finally(() => setTimeout(() => ask(false), 4000)); }} title="Report and judge pack from all results on disk"><FileText size={14} />{busy ? "Making the report" : "Make the report"}</button>
    {r?.made && !busy && <button className="btn ghost" title={`Made ${new Date(r.made * 1000).toLocaleString()}`} onClick={() => post("/api/open/pack")}><BookOpen size={14} />Open the judge pack</button>}</>;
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
      <p className="t3 small pad-x">Select a trial below for its record and video. Make the report with the button at the top.</p>
    </Panel>
  );
}

function Current({ s }: { s: Session }) {
  const u = s.current, st = useUi((x) => x.status), mine = st.station?.trial?.session === s.id;
  useFeed(live);
  if (!u && s.finished) return <Finished s={s} />;
  if (!u) return <Panel title="Current trial"><Empty title="No trial pending">Begin a session with the button at the top.</Empty></Panel>;
  const at = { pending: 0, placing: 1, running: 3, scoring: 4, done: 6 }[u.state] ?? 0;
  const onair = mine || (u.state === "running" && st.state === "running" && !!st.external), d = live.decision;
  return (
    <Panel title={<>Trial <span className="num">{u.trial_id}</span> <Badge tone="info">{COND[u.condition] ?? u.condition}</Badge>{u.arm !== "full" && <Badge tone="warn">prediction off</Badge>}</>}
      sub={`${u.block} · seed ${u.seed} · attempt ${u.attempts + (u.state === "pending" ? 1 : 0)}`}>
      <ol className="jphases">{PHASES.map(([k, label], i) => <li key={k} className={i < at ? "done" : i === at ? "now" : ""}>{i < at ? <CheckCircle2 /> : i === at ? <CircleDot /> : <Circle />}<span>{label}</span></li>)}</ol>
      <div className="jcur">
        {onair ? <div className="jguide live" data-testid="judge-live"><CameraView feed={live} camera="overhead" overlay={u.state === "running"} /></div> : u.guide ? <img className="jguide" src={u.guide} alt="Placement guide: target outlines over the live overhead picture, green when an object is in tolerance" />
          : <div className="jguide empty"><span className="t3">The placement guide appears here when the operator places the scene.</span></div>}
        <div className="stack">
          <p className="jins">{u.scene?.instruction}</p>
          <p className="t3 small">{phaseNote(s, u)}</p>
          {mine && <PlaceTrial />}
          {onair && u.state === "running" && d && <p className="jwhy">{why(d)}</p>}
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
  const [pick, setPick] = useState<string | null>(null), [open, setOpen] = useState<string | null>(null), [fresh, setFresh] = useState(false), st = useUi((x) => x.status), trial = st.station?.trial;
  const sid = pick ?? list?.current ?? list?.sessions?.[0]?.id ?? null;
  const { data: s, error } = usePoll<Session>(sid ? `/api/judge/session/${sid}` : null, 1000);
  const units = useMemo(() => s?.units ?? [], [s]);
  if (!list) return <Empty title="Loading Judge Mode" />;
  const form = (fresh || !list.sessions.length) && !trial;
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
        {!s && <span className="grow" />}
        <Report />
        {trial ? <button className="btn" disabled={st.station!.phase !== "placing"} onClick={() => command("leave_trials")} title="The session can be continued later" data-testid="judge-leave"><LogOut size={14} />Pause the session</button>
          : <button className="btn primary" onClick={() => setFresh(!fresh)} data-testid="judge-open-new"><Play size={14} />New or continue</button>}
        {error && <span className="danger"><TriangleAlert size={14} /> {error}</span>}
      </header>
      {form ? <Sessions list={list.sessions} sid={sid} close={() => setFresh(false)} pick={setPick} /> : s && <Split id="judge" sizes={[44, 56]}>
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

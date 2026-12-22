/** Deep-scroll inspector: every live value of the system in one column. Clicking a body highlights it in the twin. */
import { ChevronRight, Crosshair } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import type { Feed } from "../core/feed";
import { ang, frameTimes, live, loadManifest, useFeed, useUi } from "../core/store";
import { CUBES, JOINTS, type Manifest } from "../core/types";
import { CONDITIONS, MODES } from "./labels";
import { Badge, Cube, fmt, Live, LiveBar, loadTone, Spark } from "../design/ui";

const deg = (r: number) => r * ang().k;

function Section({ name, children, note }: { name: string; children: ReactNode; note?: ReactNode }) {
  const open = useUi((s) => !!s.sections[name]), set = useUi((s) => s.set);
  return (
    <section className="isec">
      <button aria-expanded={open} onClick={() => set({ sections: { ...useUi.getState().sections, [name]: !open } })}><ChevronRight size={14} />{name}{note && <span className="t3">{note}</span>}</button>
      {open && <div className="ibody">{children}</div>}
    </section>
  );
}
const Row = ({ k, children }: { k: ReactNode; children: ReactNode }) => <div><dt>{k}</dt><dd>{children}</dd></div>;
const Text = ({ children }: { children: ReactNode }) => <span className="num">{children}</span>;

const BODY = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"];

export function Inspector({ feed = live }: { feed?: Feed }) {
  useFeed(feed);
  const { status: s, perf, selected, set } = useUi();
  const [m, setM] = useState<Manifest | null>(null);
  useEffect(() => { loadManifest().then(setM); }, []);
  const v = (k: string, d = 1, f = (x: number) => x) => () => fmt(f(feed.value(k)), d);
  const d = feed.decision, o = feed.outcome, ch = d?.candidates.find((c) => c.id === d.chosen), L = m?.safe_limits;
  const sel = (b: string) => set({ selected: selected === b ? null : b });
  const spark = (k: string) => () => feed.hist.window([k], 12, 90)[1];
  const calib = (feed.summary?.extra as any)?.calib;
  return (
    <aside className="inspector" aria-label="Inspector">
      <Section name="Overview">
        <dl className="kv">
          <Row k="State"><Text>{s.state}</Text></Row>
          <Row k="Sorted"><Live get={() => (feed.latest && feed.layout ? `${[...feed.field(feed.latest.b, "sorted")].reduce((a, b) => a + b, 0)} / 3` : "–")} /></Row>
          <Row k="Decisions"><Text>{Math.max(feed.decisions.length, (feed.decision?.step ?? -1) + 1)}</Text></Row>
          <Row k="Surprises"><Text>{Math.max(feed.outcomes.filter((x) => x.surprise).length, Number(feed.summary?.surprises ?? 0))}</Text></Row>
          <Row k="Real-time factor"><Live get={v("rtf", 3)} /></Row>
        </dl>
      </Section>
      <Section name="Episode">
        <dl className="kv">
          <Row k="Scenario"><Text>{CONDITIONS.find(([k]) => k === s.condition)?.[1] ?? s.condition}</Text></Row><Row k="Seed"><Text>{s.seed ?? "–"}</Text></Row><Row k="Controller"><Text>{MODES.find(([k]) => k === s.mode)?.[1] ?? s.mode}</Text></Row>
          <Row k="Run"><span className="num clip" title={s.run_id}>{s.run_id || "–"}</span></Row>
          <Row k="Table"><Text>{feed.scene?.scene.table_material.replace("table_", "") ?? "–"}</Text></Row>
          <Row k="Light level"><Text>{feed.scene ? `${Math.round(feed.scene.scene.light_scale * 100)} %` : "–"}</Text></Row>
        </dl>
      </Section>
      <Section name="Scene objects" note="position in mm">
        {CUBES.map((n, i) => (
          <button key={n} className={`obj ${selected === `cube_${n.toLowerCase()}` ? "sel" : ""}`} onClick={() => sel(`cube_${n.toLowerCase()}`)}>
            <Cube i={i} /><span>{n}</span>
            <Live get={() => ["x", "y", "z"].map((a) => fmt(feed.value(`cube${i}.${a}`) * 1000, 0).padStart(4)).join(" ")} />
          </button>
        ))}
        <button className="obj" onClick={() => sel("gripper")}><Crosshair size={11} /><span>Grasp point</span><Live get={() => [0, 1, 2].map((a) => fmt(feed.value(`grasp.${a}`) * 1000, 0).padStart(4)).join(" ")} /></button>
        <dl className="kv"><Row k="Jaw gap"><Live get={v("jaw_mm")} unit="mm" /></Row></dl>
      </Section>
      <Section name="Joints" note={`position and command, ${ang().u === "°" ? "degrees" : "radians"}`}>
        {JOINTS.map((n, i) => (
          <button key={n} className={`joint ${selected === BODY[i] ? "sel" : ""}`} onClick={() => sel(BODY[i])}>
            <span>{n}</span><Live get={v(`q.${i}`, 1 + ang().d, deg)} /><Live className="t3" get={v(`ctrl.${i}`, 1 + ang().d, deg)} />
            <LiveBar get={() => feed.value(`q.${i}`)} mark={() => feed.value(`ctrl.${i}`)} lo={L?.[i][0] ?? -2} hi={L?.[i][1] ?? 2} center />
          </button>
        ))}
      </Section>
      <Section name="Servos" note="load, current, temperature">
        {JOINTS.map((n, i) => (
          <div key={n} className="joint">
            <span>{n}</span><Live get={v(`load.${i}`, 0, (x) => x * 100)} unit="%" /><Live get={v(`current.${i}`, 2)} unit="A" /><Live get={v(`temperature.${i}`, 0)} unit="°C" />
            <LiveBar get={() => feed.value(`load.${i}`)} lo={-1} hi={1} center tone={loadTone} />
          </div>
        ))}
      </Section>
      <Section name="Contacts">
        <dl className="kv">
          <Row k="Contact points"><Live get={v("ncon", 0)} /></Row>
          <Row k="Touching the gripper"><Live get={() => { const b = feed.latest?.b; if (!b || !feed.layout) return "–"; const c = feed.layout.fields.con[0]; let n = 0; for (let i = 0; i < feed.misc(b, "ncon"); i++) n += b[c + 7 * i + 6]; return `${n}`; }} /></Row>
          <Row k="Strongest"><Live unit="N" get={() => { const b = feed.latest?.b; if (!b || !feed.layout) return "–"; const c = feed.layout.fields.con[0]; let x = 0; for (let i = 0; i < feed.misc(b, "ncon"); i++) x = Math.max(x, Math.hypot(b[c + 7 * i + 3], b[c + 7 * i + 4], b[c + 7 * i + 5])); return fmt(x, 2); }} /></Row>
          <Row k="Felt by the touch model"><Text>{feed.perception?.contact ?? "–"}</Text></Row>
          <Row k="Collision periods"><Live get={v("collisions", 0)} /></Row>
        </dl>
      </Section>
      <Section name="Perception" note="error against the true scene">
        <dl className="kv">{CUBES.map((n, i) => {
          const c = feed.perception?.cubes[i];
          return <Row key={n} k={<><Cube i={i} />{n}</>}><span className="t3">{!c ? "" : c.held ? "held" : c.visible ? "seen" : `unseen ×${c.age ?? 0}`}</span><Text>&nbsp;{c ? errorOf(feed, i) : "–"}</Text></Row>;
        })}</dl>
      </Section>
      <Section name="World model">
        <dl className="kv">
          {(["grasp", "place", "collision", "drop"] as const).map((k) => <Row key={k} k={`P(${k})`}><Text>{d?.events?.[k] != null ? fmt(d.events[k] * 100, 0) + " %" : "–"}</Text></Row>)}
          <Row k="Ensemble disagreement"><Text>{d?.uncertainty != null ? fmt(d.uncertainty * 1000, 2) + " mm" : "–"}</Text></Row>
          <Row k="Error of the last prediction"><Text>{o ? fmt((o.prediction_error_m ?? 0) * 1000, 1) + " mm" : "–"}</Text></Row>
        </dl>
      </Section>
      <Section name="Planner">
        <dl className="kv">
          <Row k="Action"><Text>{d?.phase || "–"}</Text></Row><Row k="Candidates"><Text>{d?.candidates.length ?? "–"}</Text></Row><Row k="Score"><Text>{ch?.score != null ? fmt(ch.score, 3) : "–"}</Text></Row>
          <Row k="Proposed by"><Text>{ch ? { expert: "scripted rule", expert_var: "rule variant" }[ch.source ?? ""] ?? "generator" : "–"}</Text></Row>
          <Row k="Planned ahead"><Text>{d ? (d.pipelined ? "yes" : "no") : "–"}</Text></Row><Row k="Decision time"><Text>{d?.latency_ms != null ? fmt(d.latency_ms, 1) + " ms" : "–"}</Text></Row>
        </dl>
      </Section>
      <Section name="Surprise">
        <dl className="kv"><Row k="Threshold"><Text>{o?.threshold_m ? fmt(o.threshold_m * 1000, 1) + " mm" : "–"}</Text></Row><Row k="Last"><Text>{o ? (o.surprise ? <span className="danger">surprised</span> : "as predicted") : "–"}</Text></Row></dl>
      </Section>
      <Section name="Safety">
        <dl className="kv"><Row k="E-stops"><Live get={v("estops", 0)} /></Row><Row k="Events"><Text>{feed.events.filter((e) => e.type === "safety").length}</Text></Row></dl>
      </Section>
      <Section name="Calibration">
        {calib ? <dl className="kv"><Row k="Base position error"><Text>{fmt(calib.trans_err_mm, 1)} mm</Text></Row><Row k="Base rotation error"><Text>{fmt(calib.yaw_err_deg, 2)}°</Text></Row></dl>
          : <p className="t3">The base pose is measured at the start of every episode by moving the marked wrist. Its error is shown when the episode ends.</p>}
      </Section>
      <Section name="Performance">
        <dl className="kv">
          <Row k="Frame time p95"><Live unit="ms" get={() => { const a = frameTimes.slice(-300).sort((x, y) => x - y); return fmt(a[Math.floor(a.length * 0.95)] ?? NaN, 1); }} /></Row>
          <Row k="State interval p95"><Live unit="ms" get={() => { const a = live.gaps.slice(-300).sort((x, y) => x - y); return fmt(a[Math.floor(a.length * 0.95)] ?? NaN, 1); }} /></Row>
          <Row k="Control jitter"><Live get={v("late_ms", 2)} unit="ms" /></Row><Row k="Pause between actions"><Live get={v("pause_ms", 0)} unit="ms" /></Row>
          <Row k="Skipped for slow clients"><Text>{perf.skipped ?? 0}</Text></Row>
        </dl>
        <Spark get={spark("pause_ms")} w={264} h={28} />
      </Section>
      <Section name="Log">
        <ol className="log">{feed.events.slice(-40).reverse().map((e, i) => (
          <li key={feed.events.length - i}><span className="num t3">{fmt(e.t ?? 0, 1)}</span><Badge tone={e.type === "safety" ? "warn" : e.kind === "surprise" || e.kind === "estop" ? "danger" : undefined}>{String(e.kind ?? e.type).replaceAll("_", " ")}</Badge><span className="t2">{String(e.label ?? e.detail ?? "")}</span></li>))}
        </ol>
        {!feed.events.length && <p className="t3">Grasps, places, surprises and safety events appear here.</p>}
      </Section>
    </aside>
  );
}

/** Distance between the perceived cube (base frame, estimated base pose) and the true cube, in mm. */
export function errorOf(feed: Feed, i: number): string {
  const p = feed.perception, b = p?.base_pose, b0 = feed.latest?.b;
  if (!p?.cubes[i] || b?.length !== 3 || !b0) return "–";
  const q = p.cubes[i].pos, c = Math.cos(b[2]), s = Math.sin(b[2]);
  const x = b[0] + c * q[0] - s * q[1], y = b[1] + s * q[0] + c * q[1];
  return fmt(1000 * Math.hypot(x - feed.value(`cube${i}.x`), y - feed.value(`cube${i}.y`), q[2] - feed.value(`cube${i}.z`)), 1) + " mm";
}

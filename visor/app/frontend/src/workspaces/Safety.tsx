import { useGuard } from "../core/guard";
import { live, useFeed, useUi } from "../core/store";
import { JOINTS } from "../core/types";
import { Badge, Empty, fmt, Live, LiveBar, Panel } from "../design/ui";
import { Split } from "../shell/Split";
import { useApi } from "./api";

const STOPS: [string, string][] = [["keyboard", "Keyboard (Shift + Space)"], ["app", "Red button in this window"], ["hid", "Foot pedal or USB button"], ["serial", "Emergency-stop box"]];
const GUARD_TEXT: Record<string, [string, "ok" | "warn" | "danger", string]> = {
  intrusion: ["zone hold", "danger", "Something entered the workspace; the arm held."],
  zone_clear_confirmed: ["zone cleared", "ok", "An operator confirmed the workspace is clear."],
  force_hold: ["force hold", "warn", "Contact force above the learnt limit; the arm held."],
  auto_hard_stop: ["hard stop", "danger", ""], operator_estop: ["operator stop", "danger", ""],
};
/** Guard of a Mock or real run: zone, stop devices, speed profile, and the three stop/hold counters kept apart. */
function Devices() {
  const g = useGuard((s) => s.g), z = g.zone, held = g.holding ?? [];
  if (!g.active) return <Empty title="No hardware run connected">Zone, stop devices and speed profile appear here during a Mock or real run started with <code>--app</code>.</Empty>;
  const stop = (v: unknown) => { const t = String(v ?? "off"), bad = /lost|error|fail/.test(t), off = /not configured|off/.test(t); return <Badge tone={bad ? "danger" : off ? undefined : "ok"}>{off ? "not used" : bad ? t : t.startsWith("listening") ? "listening" : t}</Badge>; };
  return (
    <div className="stack" data-testid="devices">
      <dl className="kv">
        <div><dt>Exclusion zone</dt><dd>{!z ? <Badge>off</Badge> : z.state === "clear" ? <Badge tone="ok">watching, clear</Badge> : z.state === "intrusion" ? <Badge tone="danger">something inside</Badge> : <Badge tone="warn">waiting for confirmation</Badge>}</dd></div>
        {STOPS.map(([k, l]) => <div key={k}><dt>{l}</dt><dd>{stop(g.stop?.[k])}</dd></div>)}
        <div><dt>Force supervisor</dt><dd>{g.force ? <Badge tone={held.includes("force") ? "danger" : "ok"}>{g.force.state}</Badge> : <Badge>not used</Badge>}</dd></div>
        <div><dt>Speed profile</dt><dd className="num">{g.profile?.name}{g.profile?.max_speed ? <>, {fmt(g.profile.max_speed * 57.2958, 0)}<em>°/s</em></> : null}</dd></div>
      </dl>
      <div className="taxo"><div><b className="num">{g.counts?.operator_estop ?? 0}</b><span>operator stops</span></div><div><b className="num">{g.counts?.auto_hard_stop ?? 0}</b><span>automatic hard stops</span></div><div><b className="num">{g.counts?.safety_hold ?? 0}</b><span>safety holds</span></div></div>
    </div>);
}

export default function Safety() {
  useFeed(live);
  const { data: h } = useApi<any>("/api/hardware"), s = useUi((x) => x.status), ev = live.events.filter((e) => e.type === "safety"), gev = useGuard((x) => x.g.events) ?? [], mock = s.source === "mock";
  const c = h?.safety, n = (k: string) => ev.filter((e) => e.kind === k).length;
  const worst = (k: string) => Math.max(...[0, 1, 2, 3, 4, 5].map((i) => Math.abs(live.value(`${k}.${i}`))));
  const rules: { kind: string; name: string; what: string; limit: string; now?: () => string; unit?: string; bar?: [() => number, number] }[] = c ? [
    { kind: "clamp_speed", name: "Joint speed", what: "Commands faster than this are slowed down", limit: `${fmt(c.max_speed * 57.2958, 0)} °/s`, now: () => fmt(Math.max(...[0, 1, 2, 3, 4].map((i) => Math.abs(live.value(`qd.${i}`)))) * 57.2958, 0), unit: "°/s", bar: [() => Math.max(...[0, 1, 2, 3, 4].map((i) => Math.abs(live.value(`qd.${i}`)))), c.max_speed] },
    { kind: "clamp_limit", name: "Joint range", what: "Targets stay inside the calibrated range minus a margin", limit: `${c.margin_deg}° margin` },
    { kind: "load_hold", name: "Servo load", what: `Arm holds if a servo is above this for ${c.load_time_s * 1000} ms`, limit: `${c.load_limit * 100} %`, now: () => fmt(worst("load") * 100, 0), unit: "%", bar: [() => worst("load"), c.load_limit] },
    { kind: "temperature_stop", name: "Servo temperature", what: "Torque off", limit: `${c.temp_limit_c} °C`, now: () => fmt(worst("temperature"), 0), unit: "°C", bar: [() => worst("temperature"), c.temp_limit_c] },
    { kind: "geofence", name: "Workspace and table", what: "Targets outside the workspace, under the table or near the mast are refused", limit: `${c.min_tip_z * 1000} mm above table`, now: () => fmt(live.value("grasp.2") * 1000, 0), unit: "mm" },
    { kind: "collision_veto", name: "Predicted collision", what: "On the real arm, actions the world model expects to collide are refused", limit: `P > ${c.collision_veto_p}`, now: () => fmt((live.decision?.events?.collision ?? 0) * 100, 0), unit: "%" },
    { kind: "watchdog_hold", name: "Watchdog", what: "Arm holds if commands stop arriving", limit: `${c.watchdog_s * 1000} ms` },
    { kind: "planner_fault", name: "Planner fault", what: "Invalid targets put the arm in hold", limit: "any" },
  ] : [];
  return (
    <Split id="safety" sizes={[64, 36]}>
      <Panel title="Rules" sub={mock ? "active: every command passes the hardware safety layer" : "shown with twin values; the hardware layer is active on the Mock rig and the real arm"}>
        {!rules.length ? <Empty title="Loading the limits" /> : <table className="tbl rules"><thead><tr><th>Rule</th><th>What happens</th><th className="r">Limit</th><th className="r">Now</th><th>Triggered</th></tr></thead>
          <tbody>{rules.map((r) => { const k = n(r.kind); return <tr key={r.kind}><td><b>{r.name}</b></td><td className="t2 wrap">{r.what}</td><td className="r">{r.limit}</td>
            <td className="r now">{r.now ? <><Live get={r.now} unit={r.unit} />{r.bar && <LiveBar get={r.bar[0]} hi={r.bar[1]} />}</> : "–"}</td><td><Badge tone={k ? "warn" : "ok"}>{k ? `${k} this run` : "quiet"}</Badge></td></tr>; })}</tbody></table>}
      </Panel>
      <Split id="safety-r3" dir="col" sizes={[36, 36, 28]}>
        <Panel title="Zone and stop devices" pad><Devices /></Panel>
        <Panel title="Emergency stop" pad><div className="stack">
          <p className="t2">Shift + Space or the red button. The arm holds its measured pose at once; on the Mock rig and the real arm torque is then cut. A new episode has to be started by hand.</p>
          <dl className="kv"><div><dt>State</dt><dd>{s.state === "estop" ? <Badge tone="danger">E-stopped</Badge> : <Badge tone="ok">Armed</Badge>}</dd></div><div><dt>Stops since the runtime started</dt><dd><Live get={() => fmt(live.value("estops"), 0)} /></dd></div></dl>
          <h3 className="h">Load headroom by joint</h3>{JOINTS.map((j, i) => <div key={j} className="joint"><span>{j}</span><Live get={() => fmt(Math.abs(live.value(`load.${i}`)) * 100, 0)} unit="%" /><LiveBar get={() => Math.abs(live.value(`load.${i}`))} hi={c?.load_limit ?? 0.85} /></div>)}
        </div></Panel>
        <Panel title="Recent safety events">{ev.length || gev.length ? <ol className="log pad">
          {[...gev].reverse().map((e, i) => { const [label, tone, text] = GUARD_TEXT[e.kind] ?? [e.kind.replaceAll("_", " "), "warn", ""]; return <li key={`g${gev.length - i}`}><span className="num t3">{e.t > 1e6 ? new Date(e.t * 1000).toLocaleTimeString() : <>{fmt(e.t, 1)}<em>s</em></>}</span><Badge tone={tone}>{label}</Badge><span className="t2">{text || e.detail || e.source}</span></li>; })}
          {ev.slice(-100).reverse().map((e, i) => <li key={ev.length - i}><span className="num t3">{fmt(e.t ?? 0, 1)}<em>s</em></span><Badge tone={e.severity === "stop" ? "danger" : e.severity === "warn" ? "warn" : undefined}>{e.kind?.replaceAll("_", " ")}</Badge>
          <span className="t2">{(e.joint ?? -1) >= 0 ? `${JOINTS[e.joint!]} ` : ""}{e.value ? `${fmt(e.value, 2)} (limit ${fmt(e.limit ?? 0, 2)}) ` : ""}{e.detail}</span></li>)}</ol>
          : <Empty title="No safety events">{mock ? "Nothing was refused or slowed in this run." : "Choose the Mock rig as source to exercise the hardware safety layer."}</Empty>}</Panel>
      </Split>
    </Split>
  );
}

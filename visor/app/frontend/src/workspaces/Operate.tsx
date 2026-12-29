import { Zap } from "lucide-react";
import { useRef } from "react";
import { ang, command, live, useFeed, useUi } from "../core/store";
import { JOINTS } from "../core/types";
import { Badge, Empty, fmt, Live, LiveBar, Panel, Switch, Tip } from "../design/ui";
import { PlacingButtons, StationToday } from "../shell/Arm";
import { LIVE_DISTURB } from "../shell/Shell";
import { Split } from "../shell/Split";
import type { TwinEngine } from "../twin/engine";
import { TwinView } from "../twin/TwinView";
import { ViewButtons } from "./Twin";
import { camTitle, CameraView, DecisionSummary, EventList, SurpriseMeter, TwinDivergence, WristPanel } from "./shared";

/** Real arm, moved by hand: how far each joint is from the pose the model wants at the end of its chosen action. */
function FollowModel() {
  useFeed(live);
  const goal = live.decision?.futures?.[0]?.joint_traj?.at(-1), a = ang();
  if (!goal) return <Empty title="No decision yet">The model's next pose appears with its first decision.</Empty>;
  const off = (i: number) => goal[i] - live.value(`q.${i}`);
  return <table className="tbl" data-testid="follow"><tbody>{JOINTS.map((j, i) => <tr key={j}><td>{j}</td><td style={{ width: "40%" }}><LiveBar get={() => off(i)} lo={-1} hi={1} center /></td><td className="r"><Live get={() => fmt(off(i) * a.k, a.d)} unit={a.u} /></td></tr>)}</tbody></table>;
}

function ArmLinkPanel() {
  const a = useUi((x) => x.status.arm), six = [0, 1, 2, 3, 4, 5], top = (k: string) => Math.max(...six.map((i) => live.value(`${k}.${i}`)));
  return <dl className="kv">
    <div><dt>Signal</dt><dd>{a?.ok ? <Badge tone="ok">live</Badge> : <Badge tone="danger">lost</Badge>}</dd></div>
    <div><dt>Torque</dt><dd>{a?.torque ? <Badge tone="warn">on, joints are stiff</Badge> : <Badge>off, move it by hand</Badge>}</dd></div>
    <div><dt>Hottest servo</dt><dd><Live get={() => fmt(top("temperature"), 0)} unit="°C" /></dd></div>
    <div><dt>Lowest voltage</dt><dd><Live get={() => fmt(Math.min(...six.map((i) => live.value(`voltage.${i}`))), 1)} unit="V" /></dd></div>
  </dl>;
}

export default function Operate() {
  const eng = useRef<TwinEngine | null>(null), s = useUi((x) => x.status), placing = !!s.station && ["checking", "placing", "countdown", "scoring"].includes(s.station.phase);
  const twin = <Panel title="Twin" sub="double-click a part to focus, scroll to reveal detail" fit actions={<ViewButtons eng={eng} />}><TwinView feed={live} ref={eng} /></Panel>;
  return (
    <Split id="operate" sizes={[66, 34]}>
      <Split id="operate-l" dir="col" sizes={[68, 32]}>
        {placing ? <Panel title="Place the cubes and bins" sub={s.station?.trial ? s.station.trial.instruction : s.source === "real" ? "live: follow the arrows until it says Ready" : "live picture"} fit actions={<PlacingButtons />}><CameraView feed={live} camera="overhead" overlay={false} /></Panel> : twin}
        <Split id="operate-b4" sizes={[27, 27, 24, 22]}>
          {s.source === "arm" ? <Panel title="Follow the model" sub="from the arm to its next pose"><FollowModel /></Panel> : <Panel title="Surprise" sub="predicted and real" pad><SurpriseMeter feed={live} /></Panel>}
          {s.source === "arm" ? <Panel title="Arm link" sub="read-only" pad><ArmLinkPanel /></Panel> : <Panel title="Twin divergence" sub="twin and arm" pad><TwinDivergence feed={live} /></Panel>}
          <Panel title={s.station ? "This session" : "Disturb the scene"} pad>
            {s.station ? <StationToday /> : s.external ? <p className="t2">Disturb the real scene by hand: push a cube, move a bin, pass your hand over the table. Keep clear of the arm.</p> : <div className="stack">
              <div className="chips">{LIVE_DISTURB.map(([k, l]) => <button key={k} className="btn sm" disabled={s.state !== "running"} onClick={() => command("disturb", { kind: k })}><Zap />{l}</button>)}</div>
              <Tip text="After each episode a new random scene starts"><span><Switch on={s.autoplay} label="Keep running new scenes" onChange={(v) => command("autoplay", { value: v })} /></span></Tip>
            </div>}
          </Panel>
          <Panel title="Events"><EventList feed={live} /></Panel>
        </Split>
      </Split>
      <Split id="operate-r4" dir="col" sizes={[28, 31, 41]}>
        {placing ? twin : <Panel title={camTitle(s, "overhead")} sub={s.live_cameras?.overhead?.real ? "live picture" : s.live_cameras?.overhead?.error || "with what the robot believes"} fit><CameraView feed={live} camera="overhead" /></Panel>}
        <Panel title={camTitle(s, "wrist")} sub={s.camera_mode === "overhead_only" ? undefined : s.live_cameras?.wrist?.real ? "live picture" : s.live_cameras?.wrist?.error || "offset to the jaw, grip and release check"} fit><WristPanel feed={live} /></Panel>
        <Panel title="Decision" sub="why this action" pad><DecisionSummary feed={live} /></Panel>
      </Split>
    </Split>
  );
}

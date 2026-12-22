import { Zap } from "lucide-react";
import { useRef } from "react";
import { command, live, useUi } from "../core/store";
import { Panel, Switch, Tip } from "../design/ui";
import { LIVE_DISTURB } from "../shell/Shell";
import { Split } from "../shell/Split";
import type { TwinEngine } from "../twin/engine";
import { TwinView } from "../twin/TwinView";
import { ViewButtons } from "./Twin";
import { CameraView, DecisionSummary, EventList, SurpriseMeter, TwinDivergence, WristPanel } from "./shared";

export default function Operate() {
  const eng = useRef<TwinEngine | null>(null), s = useUi((x) => x.status);
  return (
    <Split id="operate" sizes={[66, 34]}>
      <Split id="operate-l" dir="col" sizes={[68, 32]}>
        <Panel title="Twin" sub="double-click a part to focus, scroll to reveal detail" fit actions={<ViewButtons eng={eng} />}><TwinView feed={live} ref={eng} /></Panel>
        <Split id="operate-b4" sizes={[27, 27, 24, 22]}>
          <Panel title="Surprise" sub="prediction against reality" pad><SurpriseMeter feed={live} /></Panel>
          <Panel title="Twin divergence" sub="twin against arm and table" pad><TwinDivergence feed={live} /></Panel>
          <Panel title="Disturb the scene" pad>
            {s.external ? <p className="t2">Disturb the real scene by hand: push a cube, move a bin, pass your hand over the table. Keep clear of the arm.</p> : <div className="stack">
              <div className="chips">{LIVE_DISTURB.map(([k, l]) => <button key={k} className="btn sm" disabled={s.state !== "running"} onClick={() => command("disturb", { kind: k })}><Zap />{l}</button>)}</div>
              <Tip text="After each episode a new random scene starts"><span><Switch on={s.autoplay} label="Keep running new scenes" onChange={(v) => command("autoplay", { value: v })} /></span></Tip>
            </div>}
          </Panel>
          <Panel title="Events"><EventList feed={live} /></Panel>
        </Split>
      </Split>
      <Split id="operate-r4" dir="col" sizes={[28, 31, 41]}>
        <Panel title="Overhead camera" sub="with what the robot believes" fit><CameraView feed={live} camera="overhead" /></Panel>
        <Panel title="Wrist camera" sub={s.camera_mode === "overhead_only" ? undefined : "offset to the jaw, grip and release check"} fit><WristPanel feed={live} /></Panel>
        <Panel title="Decision" sub="why this action" pad><DecisionSummary feed={live} /></Panel>
      </Split>
    </Split>
  );
}

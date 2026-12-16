import { CircleStop, Play } from "lucide-react";
import { useState } from "react";
import { Badge, Bars, Bin, Chart, Cube, Empty, INK, Panel, Seg, Switch, Tip } from "../design/ui";

const T: [string, string, string][] = [["--bg", "#0A0C10", "Background"], ["--panel", "#11151B", "Panels"], ["--raised", "#171C24", "Controls"], ["--line", "#232A35", "Hairlines"], ["--text", "#E6EAF0", "Text"], ["--text-2", "#9AA4B2", "Secondary text"], ["--text-3", "#7A8595", "Labels"], ["--accent", "#3BC8FF", "Interaction, focus, predictions"], ["--ok", "#3DDC97", "Good"], ["--warn", "#F5B942", "Needs attention"], ["--danger", "#FF4D5E", "Danger, surprise"]];
export default function Styleguide() {
  const [s, setS] = useState("a"), [on, setOn] = useState(true), x = Array.from({ length: 80 }, (_, i) => i / 10);
  return (
    <div className="results">
      <div className="rhead"><div><h1>Style guide</h1><p className="t2">The parts every workspace is built from. Rules and reasons are in docs/DESIGN_SYSTEM.md.</p></div></div>
      <section className="rblock"><h2>Colour</h2><div className="swatches">{T.map(([v, h, n]) => <div key={v}><i style={{ background: `var(${v})` }} /><b>{n}</b><span className="num t2">{h}</span></div>)}</div>
        <p className="t2">Red, green and blue only ever mean a cube or its bin: <Cube i={0} /> <Cube i={1} /> <Cube i={2} /> <Bin i={0} /> <Bin i={1} /> <Bin i={2} /></p></section>
      <section className="rblock"><h2>Type</h2><h1>Inter 24, page titles</h1><h2>Inter 15 semibold, section titles</h2><p>Inter 13, everything people read</p><p className="num">JetBrains Mono 12, every number that changes 0123456789</p><p><span className="num xl">47.3<em>mm</em></span></p></section>
      <section className="rblock"><h2>Controls</h2><div className="chips"><button className="btn primary"><Play />Start</button><button className="btn">Secondary</button><button className="btn ghost">Quiet</button><button className="btn" disabled>Disabled</button><Tip text="Tooltips open on hover and on focus"><button className="btn">Hover me</button></Tip><button className="estop"><CircleStop />E-STOP</button>
        <Seg label="Example" value={s} onChange={setS} options={[{ value: "a", label: "One" }, { value: "b", label: "Two" }, { value: "c", label: "Three" }]} /><select className="field"><option>Select</option></select><input className="field" placeholder="Text field" /></div><div style={{ width: 260 }}><Switch on={on} onChange={setOn} label="Switch with shortcut" hot="K" /></div></section>
      <section className="rblock"><h2>Status</h2><div className="chips"><Badge>neutral</Badge><Badge tone="info">active</Badge><Badge tone="ok">good</Badge><Badge tone="warn">attention</Badge><Badge tone="danger">danger</Badge></div></section>
      <section className="rblock"><h2>Data</h2><div className="two"><div style={{ height: 180 }}><Chart version={0} unit="°" series={[{ label: "Position", color: INK[0] }, { label: "Command", color: INK[1] }]} data={() => [x, x.map((v) => 20 * Math.sin(v)), x.map((v) => 20 * Math.sin(v + 0.2))]} xlabel={(v) => `${v} s`} /></div><Bars unit="ms" rows={[{ label: "Look", value: 14 }, { label: "Plan", value: 34 }, { label: "Send", value: 3 }]} /></div></section>
      <section className="rblock"><h2>Panels and empty states</h2><div className="two" style={{ height: 160 }}><Panel title="Panel title" sub="what it shows" actions={<button className="btn sm">Action</button>} pad>Content</Panel><Panel title="Empty"><Empty title="Nothing here yet">Say what will appear and what to do to get it.</Empty></Panel></div></section>
    </div>
  );
}

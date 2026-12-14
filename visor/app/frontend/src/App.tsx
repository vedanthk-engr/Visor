import { useState, type ReactNode } from "react";
import GridLayout, { useContainerWidth } from "react-grid-layout";
import "react-grid-layout/css/styles.css";
import ControlBar from "./panels/ControlBar";
import Twin3D from "./panels/Twin3D";
import Cameras from "./panels/Cameras";
import DecisionPanel from "./panels/Decision";
import Prediction from "./panels/Prediction";
import Joints from "./panels/Joints";
import Timeline from "./panels/Timeline";
import Performance from "./panels/Performance";
import Calibration from "./panels/Calibration";
import Labelling from "./panels/Labelling";
import Results from "./panels/Results";

type Item = { i: string; x: number; y: number; w: number; h: number; minW?: number; minH?: number };

const PANELS: Record<string, { title: string; el: () => ReactNode }> = {
  twin: { title: "3-D digital twin", el: () => <Twin3D /> },
  cams: { title: "Camera views", el: () => <Cameras /> },
  decision: { title: "Decision inspector", el: () => <DecisionPanel /> },
  pred: { title: "Prediction vs reality", el: () => <Prediction /> },
  joints: { title: "Joint telemetry", el: () => <Joints /> },
  timeline: { title: "Episode timeline", el: () => <Timeline /> },
  perf: { title: "Performance", el: () => <Performance /> },
  calib: { title: "Calibration", el: () => <Calibration /> },
  label: { title: "Labelling", el: () => <Labelling /> },
  results: { title: "Results browser", el: () => <Results /> },
};

const DEFAULT_LAYOUT: Item[] = [
  { i: "twin", x: 0, y: 0, w: 5, h: 11 },
  { i: "cams", x: 5, y: 0, w: 4, h: 7 },
  { i: "decision", x: 9, y: 0, w: 3, h: 11 },
  { i: "pred", x: 5, y: 7, w: 4, h: 6 },
  { i: "timeline", x: 0, y: 11, w: 5, h: 3 },
  { i: "joints", x: 0, y: 14, w: 7, h: 8 },
  { i: "perf", x: 9, y: 11, w: 3, h: 5 },
  { i: "calib", x: 7, y: 14, w: 5, h: 5 },
  { i: "results", x: 0, y: 22, w: 7, h: 8 },
  { i: "label", x: 7, y: 19, w: 5, h: 7 },
];
const KEY = "visor.layout.v1";

function loadLayout(): Item[] {
  try {
    const l = JSON.parse(localStorage.getItem(KEY) || "null");
    if (Array.isArray(l) && l.length === DEFAULT_LAYOUT.length && l.every((x) => PANELS[x.i])) return l;
  } catch { /* fall through */ }
  return DEFAULT_LAYOUT;
}

export default function App() {
  const [layout, setLayout] = useState<Item[]>(loadLayout);
  const { width, containerRef, mounted } = useContainerWidth();
  const [max, setMax] = useState<string | null>(null);
  return (
    <div className="app">
      <ControlBar />
      <div className="toolbar">
        <button onClick={() => { localStorage.removeItem(KEY); setLayout(DEFAULT_LAYOUT); }}>reset layout</button>
        <span>drag panel titles to move · drag corners to resize · double-click a title to maximise · space = E-STOP</span>
      </div>
      {max ? (
        <div className="panel maximised">
          <div className="panel-head" onDoubleClick={() => setMax(null)}>{PANELS[max].title}<button onClick={() => setMax(null)}>✕</button></div>
          <div className="panel-body" id={`panel-${max}`}>{PANELS[max].el()}</div>
        </div>
      ) : (
        <div ref={containerRef as any} className="grid">
          {mounted && (
            <GridLayout width={width} layout={layout as any}
              gridConfig={{ cols: 12, rowHeight: 38, margin: [8, 8], containerPadding: [8, 8] }}
              dragConfig={{ handle: ".panel-head", cancel: "button" }}
              onLayoutChange={(l: any) => { setLayout(l as Item[]); localStorage.setItem(KEY, JSON.stringify(l)); }}>
              {layout.map((it) => (
                <div key={it.i} className="panel" id={`panel-${it.i}`}>
                  <div className="panel-head" onDoubleClick={() => setMax(it.i)}>{PANELS[it.i].title}</div>
                  <div className="panel-body">{PANELS[it.i].el()}</div>
                </div>
              ))}
            </GridLayout>
          )}
        </div>
      )}
    </div>
  );
}

import { useMemo, useState } from "react";
import type { Feed } from "../core/feed";
import { live, useFeed, useUi } from "../core/store";
import { CUBES } from "../core/types";
import { Chart, Cube, Empty, fmt, INK, Panel, Seg } from "../design/ui";
import { Split } from "../shell/Split";
import { useApi } from "./api";

export function ModelView({ feed }: { feed: Feed }) {
  useFeed(feed);
  const { data: m } = useApi<any>("/api/model"), [axis, setAxis] = useState<"x" | "y" | "z">("x"), [cube, setCube] = useState(0);
  const O = feed.outcomes, D = feed.decisions, thr = O.at(-1)?.threshold_m;
  const unc = useMemo(() => new Map(D.map((d) => [(d.step ?? 0) + 1, (d.uncertainty ?? 0) * 1000])), [feed.version]);
  const sc = useMemo(() => O.filter((o) => unc.has(o.step ?? 0)).map((o) => [unc.get(o.step ?? 0)!, (o.prediction_error_m ?? 0) * 1000]).sort((a, b) => a[0] - b[0]), [feed.version]);
  const ai = "xyz".indexOf(axis);
  const ev = m?.eval, H = ev?.H16 ? [["H8", "0.4 s"], ["H16", "0.8 s"], ["H32", "1.6 s"]].filter(([k]) => ev[k]) : [];
  if (!O.length) return <Split id="model-e" sizes={[68, 32]}><Panel title="Prediction against reality"><Empty title="Nothing predicted yet">Start an episode. The world model predicts where every cube will be 0.4 s after each action; the camera then checks it.</Empty></Panel><Split id="model-e-r" dir="col" sizes={[42, 58]}><UncertaintyMap /><ModelCard m={m} H={H} /></Split></Split>;
  return (
    <Split id="model" sizes={[68, 32]}>
      <Split id="model-l" dir="col" sizes={[38, 31, 31]}>
        <Panel title="Predicted and observed cube position" fit actions={<><Seg label="Cube" value={cube} onChange={setCube} options={CUBES.map((n, i) => ({ value: i, label: <Cube i={i} /> }))} /><Seg label="Axis" value={axis} onChange={setAxis} options={(["x", "y", "z"] as const).map((a) => ({ value: a, label: a.toUpperCase() }))} /></>}>
          <Chart version={`${feed.version}${cube}${axis}`} sync="wm" unit="mm" series={[{ label: "Predicted 0.4 s earlier", color: INK[1], points: true }, { label: "Observed", color: INK[0] }]}
            data={() => [O.map((o) => o.step ?? 0), O.map((o) => o.predicted_cubes[cube][ai] * 1000), O.map((o) => o.actual_cubes[cube][ai] * 1000)]} xlabel={(v) => `#${v}`} />
        </Panel>
        <Panel title="Prediction error" sub="largest cube error per decision; dashed line is the surprise threshold" fit>
          <Chart version={feed.version} sync="wm" unit="mm" min={0} series={[{ label: "Error", color: INK[0] }, { label: "Surprise", color: "#ff4d5e", points: true, width: 0 }]} hLine={() => (thr ? thr * 1000 : null)}
            data={() => [O.map((o) => o.step ?? 0), O.map((o) => (o.prediction_error_m ?? 0) * 1000), O.map((o) => (o.surprise ? (o.prediction_error_m ?? 0) * 1000 : null))]} xlabel={(v) => `#${v}`} />
        </Panel>
        <Panel title="Event chances of the chosen actions" fit>
          <Chart version={feed.version} sync="wm" unit="%" min={0} max={100} digits={0} series={[{ label: "Grasp", color: INK[1] }, { label: "Place", color: INK[4] }, { label: "Collision", color: INK[5] }, { label: "Drop", color: INK[3] }]} xlabel={(v) => `#${v}`}
            data={() => [D.map((d) => d.step ?? 0), ...(["grasp", "place", "collision", "drop"] as const).map((k) => D.map((d) => (d.events?.[k] ?? 0) * 100))]} />
        </Panel>
      </Split>
      <Split id="model-r3" dir="col" sizes={[30, 34, 36]}>
        <Panel title="Doubt against real error" sub="one dot per decision" fit>
          <Chart scatter version={feed.version} unit="mm" min={0} series={[{ label: "Error", color: INK[1] }]} data={() => [sc.map((p) => p[0]), sc.map((p) => p[1])]} xlabel={(v) => `${+v.toFixed(2)} mm`} />
        </Panel>
        <UncertaintyMap />
        <ModelCard m={m} H={H} />
      </Split>
    </Split>
  );
}

function ModelCard({ m, H }: { m: any; H: string[][] }) {
  const ev = m?.eval;
  return (
    <Panel title="The model" pad>{!m ? <Empty title="Loading" /> : <div className="stack">
      <dl className="kv">
        <div><dt>Type</dt><dd>{m.kind === "object_centric" ? "Object-centric transformer" : "Flat network"}</dd></div>
        <div><dt>Ensemble</dt><dd className="num">{m.members} × {fmt(m.params / 1000, 0)} k parameters</dd></div>
        <div><dt>Training decisions</dt><dd className="num">{m.n_train?.toLocaleString("en") ?? "–"}</dd></div>
        <div><dt>Checkpoint</dt><dd className="num">{m.checkpoint_id}</dd></div>
      </dl>
      {H.length > 0 && <><h3 className="h">Held-out error on cubes that move</h3><table className="tbl"><thead><tr><th>Horizon</th><th className="r">World model</th><th className="r">Nothing moves</th></tr></thead><tbody>{H.map(([k, l]) => <tr key={k}><td>{l}</td><td className="r">{fmt(ev[k].moving_mm, 1)} mm</td><td className="r t2">{fmt(ev[k].nothing_moves_mm, 1)} mm</td></tr>)}</tbody></table>
        <h3 className="h">Event prediction (AUROC, 1.0 is perfect)</h3><dl className="kv">{Object.entries(ev.auroc ?? {}).map(([k, v]) => <div key={k}><dt>{k}</dt><dd className="num">{fmt(v as number, 3)}</dd></div>)}</dl></>}
      {m.calibration?.calibrated && <><h3 className="h">Collision warnings on new episodes</h3><table className="tbl"><thead><tr><th>The model says</th><th className="r">It happened</th><th className="r">Actions</th></tr></thead><tbody>{(m.calibration.calibrated.bins as { p: number; freq: number; n: number }[]).map((b) => <tr key={b.p}><td className="num">{fmt(b.p * 100, 0)} %</td><td className="r">{fmt(b.freq * 100, 0)} %</td><td className="r">{b.n.toLocaleString("en")}</td></tr>)}</tbody></table>
        <p className="t2">Actions above {fmt(m.calibration.veto * 100, 0)} % are avoided. That catches {fmt(m.calibration.recall * 100, 0)} % of the real collisions and wrongly stops {fmt(m.calibration.false_veto * 100, 1)} % of the harmless actions.</p></>}
      {m.conformal?.calibration?.thresholds && <><h3 className="h">Surprise threshold by phase</h3><dl className="kv">{Object.entries(m.conformal.calibration.thresholds).map(([k, v]) => <div key={k}><dt>{k.replaceAll("_", " ")}</dt><dd className="num">{fmt((v as number) * 1000, 1)} mm</dd></div>)}</dl></>}
    </div>}</Panel>
  );
}
export default function Model() { return <ModelView feed={live} />; }

/** Where the world model is unsure (scripts/uncertainty_map.py): the ensemble's disagreement if a cube lay at each spot. */
function UncertaintyMap() {
  const mode = useUi((x) => x.status.camera_mode);
  const { data } = useApi<{ items: { name: string; seed: number; camera_mode: string; cube: number }[] }>("/api/uncertainty");
  const it = data?.items.find((x) => x.camera_mode === mode) ?? data?.items[0];
  return (
    <Panel title="Uncertainty map" sub="where the model is unsure: bright = the ensemble disagrees" fit>
      {!it ? <Empty title="No map yet">python scripts/uncertainty_map.py --seed 1300000</Empty> :
        <figure className="unc-map" data-testid="unc-map"><img src={`/api/uncertainty/${it.name}.png`} alt={`Uncertainty map, seed ${it.seed}, ${it.camera_mode}`} />
          <figcaption className="t3">seed {it.seed} · {it.camera_mode === "overhead_only" ? "overhead only" : "overhead + wrist"} · bright near the reach limit and inside the bins, where the arm is careful and looks again</figcaption></figure>}
    </Panel>
  );
}

/** Results of v5: the one-time test after the freeze, against v4 and the scripted controller on the same scenes. Read from results/v5. */
import { useState } from "react";
import { MODE_NAME } from "../core/store";
import type { CameraMode } from "../core/types";
import { Badge, Empty, fmt, Seg } from "../design/ui";
import { CONDITIONS } from "../shell/labels";
import { Block, Rate, type Row } from "./resultsShared";

const SYS: Record<string, string> = { v5: "v5", v4: "v4", scripted: "Scripted rules" };
const MODES = Object.keys(MODE_NAME) as CameraMode[];
const say = (k: string) => { const t = k.replaceAll("_", " "); return t[0].toUpperCase() + t.slice(1); };
const SUITES: [string, string, string][] = [
  ["official", "The finale protocol in simulation", "25 standard scenes, 25 with something changed and the 10 ablation scenes with prediction on."],
  ["disturbance", "Disturbed on purpose", "Something changes during the episode, or the scene starts difficult."],
  ["hard", "Harder close-look scenes", "Cubes against walls, in rim corners, wedged between bins, hidden while being grasped, a moved arm, a dark wrist picture."],
  ["norecal", "Base moved, no recalibration step", "Only the short automatic wiggle at the start."],
  ["mock", "Mock rig", "The hardware code path against a hidden second robot with wrong calibration, backlash, delays and dropped pictures."],
  ["fallback", "Wrist camera unplugged after 8 s", "The run goes on with the overhead camera and its own models."]];

export function FinaleResults({ R }: { R: any }) {
  const r = R.v5 ?? {}, M = r.summary?.modes ?? {}, [mode, setMode] = useState<CameraMode>("overhead_wrist"), m = M[mode], ft = ((r.finetune ?? []) as Row[]).filter((x) => x.mode === mode);
  const prot = (k: string) => M[k]?.suites?.official?.v5?.protocol, P = prot(mode), sw = <Seg label="Camera mode" value={mode} onChange={setMode} options={MODES.map((k) => ({ value: k, label: MODE_NAME[k] }))} />;
  return <>
    <Block title="The finale protocol, rehearsed once in simulation" note="Both modes were frozen first. Then every scene was used once. This is not a result of the physical arm.">
      {P ? <div className="tiles four">{MODES.map((k) => { const p = prot(k); return p && [["standard", "Standard scenes"], ["changed", "Changed scenes"]].map(([b, l]) => { const x = p.blocks[b]; return <div key={k + b} className="tile"><span className="t2">{MODE_NAME[k]}</span><span className="num xl">{x.success}<em>/ {x.n}</em></span><Rate k={x.success} n={x.n} hi={k === "overhead_wrist"} /><span className="t2">{l}, {x.cubes} of {x.n * 3} cubes</span></div>; }); })}</div>
        : <Empty title="The frozen v5 test has not been run">Fine-tuning results below are from development scenes.</Empty>}</Block>
    <div>{sw}</div>
    {m && <Block title="Against v4 and the scripted rules" note="All systems got the same scenes. A collision is a contact above 10 N or with a part other than the fingers.">
      <table className="tbl"><thead><tr><th>Test</th><th>System</th><th className="r">All 3 sorted</th><th style={{ width: 190 }}>0 % to 100 %, 95 % interval</th><th className="r">Cubes</th><th className="r">Mean time</th><th className="r">Collisions</th></tr></thead>
        <tbody>{SUITES.flatMap(([s, t, note]) => Object.keys(SYS).filter((v) => m.suites[s]?.[v]).map((v, i) => { const a = m.suites[s][v].all; return <tr key={s + v}><td className="wrap">{i === 0 && <><b>{t}</b><br /><span className="t3">{note}</span></>}</td><td>{SYS[v]}</td><td className="r">{a.success}/{a.n}</td><td><Rate k={a.success} n={a.n} hi={v === "v5"} /></td><td className="r">{a.cubes}/{a.n * 3}</td><td className="r">{fmt(a.time_s, 1)} s</td><td className="r">{a.collision}</td></tr>; }))}</tbody></table></Block>}
    {m?.paired && <Block title="Is the difference real?" note="Exact test on the scenes where the two systems differ. A p above 0.05 means the test cannot tell them apart."><table className="tbl"><thead><tr><th>Comparison</th><th>Scenes</th><th className="r">Only v5 sorted</th><th className="r">Only the other sorted</th><th className="r">p</th></tr></thead><tbody>{(m.paired as any[]).map((x, i) => <tr key={i}><td>v5 against {SYS[x.b]}</td><td>{say(x.suite)} ({x.n})</td><td className="r">{x.only_a}</td><td className="r">{x.only_b}</td><td className="r">{fmt(x.p_mcnemar, 3)}</td></tr>)}</tbody></table></Block>}
    {P?.per_condition && <Block title="By condition"><table className="tbl"><thead><tr><th>Condition</th><th className="r">All 3 sorted</th><th style={{ width: 190 }}>0 % to 100 %, 95 % interval</th><th className="r">Mean time</th></tr></thead><tbody>{Object.entries({ ...P.per_condition.standard, ...P.per_condition.changed } as Record<string, any>).map(([c, a]) => <tr key={c}><td>{CONDITIONS.find(([k]) => k === c)?.[1] ?? say(c)}</td><td className="r">{a.success}/{a.n}</td><td><Rate k={a.success} n={a.n} hi /></td><td className="r">{fmt(a.time_s, 1)} s</td></tr>)}</tbody></table></Block>}
    {P?.ablation?.pairs?.length > 0 && <Block title="Does prediction matter?" note="Same scenes, same proposed actions, same number of steps. One arm chooses by prediction, the other at random."><div className="tiles two">{[["full", "With prediction"], ["off", "Without"]].map(([k, l]) => <div key={k} className="tile"><span className="t2">{l}</span><span className="num xl">{P.ablation[k]}<em>/ {P.ablation.pairs.length}</em></span><Rate k={P.ablation[k]} n={P.ablation.pairs.length} hi={k === "full"} /><span className="t2">{P.ablation[`${k}_cubes`]} of {P.ablation.pairs.length * 3} cubes</span></div>)}</div></Block>}
    <Block title="Fine-tuning" note="Each candidate had to sort more development scenes than the model in use, then win again on fresh scenes. Better predictions alone are not enough.">
      {ft.length ? <table className="tbl"><thead><tr><th>Candidate</th><th className="r">All 3 sorted</th><th className="r">Cubes</th><th className="r">Mean time</th><th className="r">Prediction error, 0.8 s</th><th>Taken over</th><th>Reason</th></tr></thead><tbody>{ft.map((x, i) => <tr key={i}><td>{say(x.name)}</td><td className="r">{x.success}/{x.n}</td><td className="r">{x.cubes}/{+x.n * 3}</td><td className="r">{fmt(+x.time_s, 1)} s</td><td className="r">{x.test_H16_mm ? `${fmt(+x.test_H16_mm, 1)} mm` : "–"}</td><td><Badge tone={x.accepted === "yes" ? "ok" : undefined}>{x.name === "deployed" ? "in use" : x.accepted || "no"}</Badge></td><td className="wrap t2">{x.reason}</td></tr>)}</tbody></table> : <Empty title="No fine-tuning runs recorded for this mode" />}</Block>
    {r.plots?.length > 0 && <Block title="Plots"><div className="plots">{r.plots.map((p: string) => <a key={p} href={p} target="_blank" rel="noreferrer"><img src={p} loading="lazy" alt={p.split("/").pop()!.replace(".png", "").replaceAll("_", " ")} /></a>)}</div></Block>}
  </>;
}

import { type RefObject, useState } from "react";
import { useRef } from "react";
import { FLAG_INFO, live, useUi } from "../core/store";
import { Seg, Switch } from "../design/ui";
import type { TwinEngine, View } from "../twin/engine";
import { TwinView } from "../twin/TwinView";
import { CameraView, WristPanel } from "./shared";

const VIEWS: { value: View; label: string }[] = [
  { value: "free", label: "Free" }, { value: "front", label: "Front" }, { value: "side", label: "Side" }, { value: "top", label: "Top" },
  { value: "gripper", label: "Gripper" }, { value: "overhead", label: "Overhead cam" }, { value: "wrist", label: "Wrist cam" },
];
export function ViewButtons({ eng }: { eng: RefObject<TwinEngine | null> }) {
  const [v, setV] = useState<View>("free");
  return <Seg label="Camera view" value={v} options={VIEWS} onChange={(x) => { setV(x); eng.current?.setView(x); }} />;
}

export default function Twin() {
  const eng = useRef<TwinEngine | null>(null), { flags, flag, status } = useUi(), both = status.camera_mode !== "overhead_only";
  const groups = ["World model", "Physics", "Robot", "Scene"] as const;
  return (
    <div className="twinws">
      <TwinView feed={live} ref={eng} />
      <div className="float tl0"><ViewButtons eng={eng} /></div>
      <div className="float flags" aria-label="Overlays">
        {groups.map((g) => <section key={g}><h3>{g}</h3>{FLAG_INFO.filter((f) => f.group === g).map((f) => <Switch key={f.key} on={flags[f.key]} label={f.label} hot={f.hot} onChange={(v) => flag(f.key, v)} />)}</section>)}
      </div>
      <div className="float pip"><CameraView feed={live} camera="overhead" label="Overhead" />{both ? <CameraView feed={live} camera="wrist" label="Wrist" /> : <div className="camera"><WristPanel feed={live} /></div>}</div>
      {(flags.estimates || flags.coverage) && <div className="float legend2" aria-label="Legend">
        {flags.estimates && <><span><i className="sq" />Overhead estimate</span>{both && <span><i className="di" />Wrist estimate</span>}<span><i className="dot2" />Fused, disc is twice its uncertainty</span></>}
        {flags.coverage && <><span><i className="ar" />Overhead picture on the table</span>{both && <span><i className="ar w" />Wrist picture on the table</span>}</>}</div>}
    </div>
  );
}

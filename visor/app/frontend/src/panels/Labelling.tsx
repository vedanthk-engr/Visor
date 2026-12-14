// Panel 9 — labelling: click cube (red, green, blue) and bin (red, green, blue) centres on real frames → data/real_labels.
import { useEffect, useState } from "react";
import { CUBE_COLORS } from "../store";

const TARGETS = ["cube0", "cube1", "cube2", "bin0", "bin1", "bin2"];

export default function Labelling() {
  const [frames, setFrames] = useState<string[]>([]);
  const [k, setK] = useState(0);
  const [pts, setPts] = useState<Record<string, [number, number] | null>>({});
  const [target, setTarget] = useState(0);
  const [saved, setSaved] = useState<string>("");
  useEffect(() => { fetch("/api/label/frames").then((r) => r.json()).then(setFrames); }, []);
  const frame = frames[k];
  const click = (e: React.MouseEvent<HTMLImageElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const u = ((e.clientX - r.left) / r.width) * e.currentTarget.naturalWidth;
    const v = ((e.clientY - r.top) / r.height) * e.currentTarget.naturalHeight;
    setPts((p) => ({ ...p, [TARGETS[target]]: [Math.round(u), Math.round(v)] }));
    setTarget((t) => Math.min(TARGETS.length - 1, t + 1));
  };
  const save = async () => {
    const r = await fetch("/api/label", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ frame, points: pts }) });
    const j = await r.json();
    setSaved(`saved · ${j.n} labelled frames`);
    setPts({}); setTarget(0); setK((x) => Math.min(frames.length - 1, x + 1));
  };
  if (!frames.length) return <div className="empty">No real frames yet. <code>scripts/collect_real.py --frames</code> saves camera frames to <code>data/real_frames/</code>; label them here (Stage 6 fine-tuning set).</div>;
  return (
    <div className="label">
      <div className="label-bar">
        <button onClick={() => setK((x) => Math.max(0, x - 1))}>◀</button><span>{k + 1}/{frames.length} {frame}</span>
        <button onClick={() => setK((x) => Math.min(frames.length - 1, x + 1))}>▶</button>
        {TARGETS.map((t, i) => <button key={t} className={i === target ? "on" : ""} style={{ borderColor: CUBE_COLORS[i % 3] }} onClick={() => setTarget(i)}>{t}{pts[t] ? " ✓" : ""}</button>)}
        <button onClick={save}>save</button><span>{saved}</span>
      </div>
      <div className="label-img">
        <img src={`/api/label/frame/${frame}`} onClick={click} alt={frame} />
      </div>
    </div>
  );
}

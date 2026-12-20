import { useEffect, useRef, useState } from "react";
import type { Feed } from "../core/feed";
import { live, useFeed } from "../core/store";
import { CUBES } from "../core/types";
import { Badge, Bin, Cube, Empty, fmt, Live, Panel, Seg } from "../design/ui";
import { errorOf } from "../shell/Inspector";
import { Split } from "../shell/Split";
import { CameraView, WristPanel } from "./shared";

/** HSV colour rules of the detector (visor/perception), evaluated on the displayed frame: what counts as which cube. */
function Masks({ feed }: { feed: Feed }) {
  const img = useRef<HTMLCanvasElement>(null), hist = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const small = document.createElement("canvas"); small.width = 320; small.height = 240;
    const g = small.getContext("2d", { willReadFrequently: true })!;
    let seen: unknown = null;
    const id = setInterval(() => {
      const f = feed.frames.overhead;
      if (!f || f.bmp === seen || !img.current || !hist.current || document.hidden) return;
      seen = f.bmp;
      try { g.drawImage(f.bmp, 0, 0, 320, 240); } catch { return; }
      const d = g.getImageData(0, 0, 320, 240), p = d.data, H = new Float32Array(90);
      for (let i = 0; i < p.length; i += 4) {
        const r = p[i], gr = p[i + 1], b = p[i + 2], mx = Math.max(r, gr, b), mn = Math.min(r, gr, b), c = mx - mn, s = mx ? c / mx : 0;
        let h = 0;
        if (c) h = mx === r ? ((gr - b) / c + 6) % 6 : mx === gr ? (b - r) / c + 2 : (r - gr) / c + 4;
        h *= 60;
        if (s > 0.45 && mx > 40) H[Math.min(89, Math.floor(h / 4))]++;
        const k = s > 0.55 && mx > 45 ? (h < 18 || h > 342 ? 0 : h > 90 && h < 160 ? 1 : h > 205 && h < 262 ? 2 : -1) : -1;
        const C = [[230, 20, 20], [20, 204, 31], [20, 46, 235]][k], l = 0.12 * (r + gr + b);
        p[i] = C ? C[0] : l; p[i + 1] = C ? C[1] : l; p[i + 2] = C ? C[2] : l;
      }
      img.current.getContext("2d")!.putImageData(d, 0, 0);
      const c = hist.current, q = c.getContext("2d")!, W = (c.width = c.clientWidth), K = (c.height = c.clientHeight), m = Math.sqrt(Math.max(1, ...H));
      H.forEach((v, i) => { q.fillStyle = `hsl(${i * 4 + 2} 75% 55%)`; const h = (Math.sqrt(v) / m) * (K - 4); q.fillRect((i * W) / 90, K - h, W / 90 - 1, h); });
    }, 200);
    return () => clearInterval(id);
  }, [feed]);
  return <div className="masks"><canvas ref={img} width={320} height={240} role="img" aria-label="Colour masks" /><canvas ref={hist} className="hist" role="img" aria-label="Hue histogram of saturated pixels" /><div className="axis t3"><span>0°</span><span>hue of saturated pixels (square-root scale)</span><span>360°</span></div></div>;
}

export function PerceptionView({ feed }: { feed: Feed }) {
  useFeed(feed);
  const [cam, setCam] = useState<"overhead" | "wrist">("overhead"), p = feed.perception, looks = feed.events.filter((e) => e.kind === "look");
  return (
    <Split id="perception" sizes={[56, 44]}>
      <Panel title="Camera" sub="solid outline: seen now; dashed: remembered" fit actions={<Seg label="Camera" value={cam} onChange={setCam} options={[{ value: "overhead", label: "Overhead" }, { value: "wrist", label: "Wrist" }]} />}>{cam === "wrist" ? <WristPanel feed={feed} mode={feed.live ? undefined : (feed as any).meta?.camera_mode ?? "overhead_wrist"} /> : <CameraView feed={feed} camera={cam} showPaths={false} />}</Panel>
      <Split id="perception-r" dir="col" sizes={[48, 52]}>
        <Panel title="What the robot believes" pad>{p ? <div className="stack">
          <table className="tbl"><thead><tr><th>Cube</th><th>State</th><th className="r">x, y, z mm</th><th className="r" title="Looks since the camera last saw it">Unseen</th>{feed.wrist && <th className="r" title="How far the wrist camera moved the estimate">Wrist shift</th>}<th className="r">±</th><th className="r" title="Distance to the true position (simulation only)">Error</th></tr></thead>
            <tbody>{p.cubes.map((c, i) => <tr key={i}><td><span className="action"><Cube i={i} />{CUBES[i]}</span></td><td>{c.held ? <Badge tone="info">held</Badge> : c.sorted ? <Badge tone="ok">sorted</Badge> : c.visible ? <Badge>seen</Badge> : <Badge tone="warn">remembered</Badge>}</td>
              <td className="r">{c.pos.map((x) => fmt(x * 1000, 0)).join("  ")}</td><td className="r">{c.age ?? 0}</td>{feed.wrist && <td className="r">{feed.wrist.used[i] ? `${fmt(feed.wrist.shift_mm[i], 1)} mm` : "–"}</td>}<td className="r">{fmt(feed.wrist?.sigma_mm[i] ?? c.sigma_mm ?? NaN, 1)} mm</td><td className="r">{errorOf(feed, i)}</td></tr>)}</tbody></table>
          <table className="tbl"><thead><tr><th>Bin</th><th className="r">x, y mm (base)</th></tr></thead><tbody>{p.bins.map((b, i) => <tr key={i}><td><span className="action"><Bin i={i} />{CUBES[i]}</span></td><td className="r">{b.map((x) => fmt(x * 1000, 0)).join("  ")}</td></tr>)}</tbody></table>
          <dl className="kv"><div><dt>Base pose measured by the wiggle (x, y, yaw)</dt><dd className="num">{p.base_pose?.length === 3 ? `${fmt(p.base_pose[0] * 1000, 1)}  ${fmt(p.base_pose[1] * 1000, 1)} mm  ${fmt((p.base_pose[2] * 180) / Math.PI, 2)}°` : "–"}</dd></div>
            <div><dt>Finger touch (from servo load)</dt><dd><Badge>{p.contact?.replace("_", " ") ?? "none"}</Badge></dd></div><div><dt>Jaw gap</dt><dd><Live get={() => fmt(feed.value("jaw_mm"), 1)} unit="mm" /></dd></div><div><dt>Extra looks taken</dt><dd className="num">{looks.length}</dd></div></dl>
        </div> : <Empty title="Nothing perceived yet">The robot looks at the table before every decision.</Empty>}</Panel>
        <Panel title="Colour segmentation" sub="which pixels count as which cube (display copy of the rule)" fit><Masks feed={feed} /></Panel>
      </Split>
    </Split>
  );
}
export default function Perception() { return <PerceptionView feed={live} />; }

import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { Feed } from "../core/feed";
import { type Flags, loadManifest, useUi } from "../core/store";
import { TwinEngine, type View } from "./engine";

interface Props { feed: Feed; flags?: Partial<Flags>; interactive?: boolean; view?: View; className?: string; onEngine?: (e: TwinEngine) => void }

/** Mounts a TwinEngine. All per-frame work happens inside the engine. */
export const TwinView = forwardRef<TwinEngine | null, Props>(function TwinView({ feed, flags, interactive = true, view, className, onEngine }, ref) {
  const host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null), eng = useRef<TwinEngine | null>(null);
  const [err, setErr] = useState("");
  const ui = useUi((s) => s.flags), selected = useUi((s) => s.selected), set = useUi((s) => s.set);
  useImperativeHandle(ref, () => eng.current as TwinEngine);
  const merged = { ...ui, ...flags }, latest = useRef({ feed, flags: merged, wristOn: true });
  latest.current = { feed, flags: merged, wristOn: feed.live ? useUi.getState().status.camera_mode !== "overhead_only" : (feed as any).meta?.camera_mode !== "overhead_only" };          // the engine starts late (manifest): it must not keep the first render's feed
  useEffect(() => {
    let dead = false;
    loadManifest().then((m) => {
      if (dead || !host.current) return;
      try {
        const e = new TwinEngine(host.current, m, latest.current.feed, { labels: labels.current, interactive });
        e.flags = latest.current.flags;
        e.wristOn = latest.current.wristOn;
        e.quality = useUi.getState().prefs.quality;
        if (interactive) e.onSelect = (b) => set({ selected: b });
        if (view) e.setView(view, 0);
        eng.current = e;
        (window as any).__twin = e;
        onEngine?.(e);
      } catch {
        setErr("WebGL is not available in this browser, so the 3-D twin cannot be drawn. The camera views still work.");
      }
    });
    return () => { dead = true; eng.current?.dispose(); eng.current = null; };
  }, []);
  const quality = useUi((s) => s.prefs.quality), live = useUi((s) => s.status.camera_mode) !== "overhead_only", meta = (feed as any).meta, wristOn = feed.live ? live : meta?.camera_mode !== "overhead_only";
  const armFlip = useUi((s) => !!s.status.camera_opposite || (s.status.source === "arm" && !!s.status.arm?.camera_opposite)), flip = feed.live ? armFlip : !!meta?.camera_opposite;
  useEffect(() => { const t = setInterval(() => eng.current?.cameraSide(flip), 200); return () => clearInterval(t); }, [flip]);          // the model loads late
  useEffect(() => { if (eng.current) { eng.current.flags = merged; eng.current.wristOn = wristOn; eng.current.quality = quality; } });
  useEffect(() => { if (eng.current) eng.current.selected = selected; }, [selected]);
  useEffect(() => { if (eng.current && eng.current.feed !== feed) eng.current.setFeed(feed); }, [feed]);
  return (
    <div className={`twin ${className ?? ""}`}>
      <div ref={host} className="twin-canvas" role="img" aria-label="3-D view of the robot, cubes and bins" />
      <div ref={labels} className="twin-labels" aria-hidden />
      {err && <div className="empty">{err}</div>}
    </div>
  );
});

// Panel 11 — control bar: source, condition, seed, mode, speed, start/pause/step/stop, approve, always-visible E-STOP.
import { useEffect, useState } from "react";
import { goLive, loadReplay, send, store, useStore } from "../store";

const CONDITIONS = ["standard", "layout", "lighting", "surface", "base_relocation", "combined"];

export default function ControlBar() {
  useStore(200);
  const [source, setSource] = useState("sim");
  const [condition, setCondition] = useState("combined");
  const [seed, setSeed] = useState("random");
  const [mode, setMode] = useState("full");
  const [speed, setSpeed] = useState(1.0);
  const [runs, setRuns] = useState<any[]>([]);
  const [run, setRun] = useState("");
  const st = store.status || {};
  const running = st.running;
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.code === "Space" && !(e.target instanceof HTMLInputElement) && !(e.target instanceof HTMLSelectElement)) { e.preventDefault(); estop(); }
    };
    addEventListener("keydown", k);
    return () => removeEventListener("keydown", k);
  }, []);
  useEffect(() => { if (source === "replay") fetch("/api/runs").then((r) => r.json()).then((x) => { setRuns(x); if (x[0]) setRun(x[0].run); }); }, [source]);
  const estop = () => send({ cmd: "estop", source: "app" });
  const start = () => {
    if (source === "replay") { loadReplay(run); return; }
    if (store.mode === "replay") goLive();
    send({ cmd: "start", source, condition, seed: seed === "random" ? null : Number(seed), mode, speed });
  };
  return (
    <div className="controlbar">
      <div className="brand"><b>V.I.S.O.R.</b> <span>Mission Control</span></div>
      <label>source<select value={source} onChange={(e) => setSource(e.target.value)}>
        <option value="sim">sim</option><option value="mock">mock (hardware path)</option>
        <option value="shadow" disabled>shadow (run_real.py)</option><option value="real" disabled>real (run_real.py)</option>
        <option value="replay">replay</option>
      </select></label>
      {source === "replay" ? (
        <label>run<select value={run} onChange={(e) => setRun(e.target.value)}>{runs.map((r) => <option key={r.run} value={r.run}>{r.run}</option>)}</select></label>
      ) : (<>
        <label>condition<select value={condition} onChange={(e) => setCondition(e.target.value)}>{CONDITIONS.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label>seed<input value={seed} onChange={(e) => setSeed(e.target.value)} size={7} /></label>
        <label>mode<select value={mode} onChange={(e) => setMode(e.target.value)}>
          <option value="full">full (world model)</option><option value="random">prediction-disabled</option><option value="scripted">scripted</option>
        </select></label>
        <label>speed<select value={speed} onChange={(e) => { setSpeed(Number(e.target.value)); send({ cmd: "speed", value: Number(e.target.value) }); }}>
          <option value={0.3}>30 %</option><option value={1}>100 %</option><option value={3}>300 %</option><option value={20}>max</option>
        </select></label>
      </>)}
      <button className="go" disabled={running} onClick={start}>{source === "replay" ? "load" : "start"}</button>
      <button disabled={!running} onClick={() => send({ cmd: st.state === "paused" ? "resume" : "pause" })}>{st.state === "paused" ? "resume" : "pause"}</button>
      <button disabled={!running} onClick={() => send({ cmd: "step" })}>single-step</button>
      <button disabled={!running} onClick={() => send({ cmd: "stop" })}>stop</button>
      <button disabled title="approve (shadow → real) is only available in scripts/run_real.py, which owns the arm">approve</button>
      <div className={`status ${st.state}`}>
        <span className={`dot ${store.connected ? "on" : ""}`} />
        {st.state}{st.source ? ` · ${st.source}` : ""}{st.episode ? ` · ${st.episode.condition} #${st.episode.seed} · ${st.episode.mode}` : ""}
        {st.checkpoint ? ` · ckpt ${st.checkpoint}` : ""}
        {st.message ? <em> — {st.message}</em> : null}
      </div>
      <button className="estop" onClick={estop} title="E-STOP (space)">E-STOP</button>
    </div>
  );
}

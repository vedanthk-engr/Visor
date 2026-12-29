/** Welcome sheet and notification centre. */
import { Bell, BookOpen, Box, Camera, Play, Presentation, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { type Topic, TOPICS, useNotes } from "../core/notify";
import { command, go, start, useUi } from "../core/store";
import { Badge, Empty, Seg } from "../design/ui";

/** Keeps the keyboard inside a dialog and gives the focus back afterwards. */
export function useTrap(open: boolean) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!open || !el) return;
    const back = document.activeElement as HTMLElement | null, all = () => [...el.querySelectorAll<HTMLElement>("button:not(:disabled),a[href],input,select")];
    (el.querySelector<HTMLElement>("[data-first]") ?? all()[0])?.focus();
    const on = (e: KeyboardEvent) => {
      if (e.key !== "Tab") return;
      const a = all(), i = a.indexOf(document.activeElement as HTMLElement);
      if (e.shiftKey && i <= 0) { e.preventDefault(); a.at(-1)?.focus(); } else if (!e.shiftKey && i === a.length - 1) { e.preventDefault(); a[0]?.focus(); }
    };
    el.addEventListener("keydown", on);
    return () => { el.removeEventListener("keydown", on); back?.focus?.(); };
  }, [open]);
  return ref;
}

const K = ({ k, t }: { k: string; t: string }) => <span>{k.split(" ").map((x) => <kbd key={x}>{x}</kbd>)}{t}</span>;

export function Welcome() {
  const { welcome, set } = useUi(), ref = useTrap(welcome);
  if (!welcome) return null;
  const close = () => set({ welcome: false });
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}>
      <div className="dialog welcome" role="dialog" aria-modal aria-labelledby="wt" ref={ref} data-testid="welcome">
        <button className="btn ghost icon sm close" aria-label="Close" onClick={close}><X /></button>
        <h1 id="wt">A robot arm that imagines before it moves</h1>
        <p>VISOR sorts coloured cubes into bins. Before every move it predicts what about 80 different actions would do, picks the best one, and compares the result with its prediction.</p>
        <div className="cards">
          <section><h2><Camera size={16} />Overhead + Wrist</h2><p>Two webcams. The one on the wrist corrects the last centimetres of a grasp and checks where a cube will land before the gripper opens.</p></section>
          <section><h2><Box size={16} />Overhead only</h2><p>One webcam above the table and its own set of models. VISOR switches to it by itself if the wrist camera fails.</p></section>
        </div>
        <div className="keys3"><K k="Ctrl Enter" t="Start an episode" /><K k="M" t="Change the camera mode" /><K k="Ctrl K" t="Search everything" /><K k="?" t="All shortcuts" /><K k="Space" t="Pause" /><K k="Shift Space" t="Emergency stop" /></div>
        <p className="t3">Simulation, rehearsal and the real arm are chosen at the top. The real arm moves only after you press Start and confirm.</p>
        <footer>
          <button className="btn primary" data-first onClick={() => { close(); go("operate"); start(); }}><Play />Run an episode</button>
          <button className="btn" onClick={() => { close(); go("present"); }}><Presentation />See the story</button>
          <button className="btn" onClick={() => { close(); go("results"); }}><BookOpen />Read the results</button>
        </footer>
      </div>
    </div>
  );
}

/** The step between "Start" and a moving arm: what will happen, how fast, and one deliberate click. */
export function ArmDialog() {
  const { armDialog, set, status: s } = useUi(), t = s.station, trial = t?.trial, open = armDialog && t?.phase === "placing", ref = useTrap(open), [speed, setSpeed] = useState("slow");
  useEffect(() => { if (armDialog && t?.phase !== "placing") set({ armDialog: false }); }, [armDialog, t?.phase]);
  if (!open || !t) return null;
  const close = () => set({ armDialog: false }), pick = trial ? trial.speed : t.speeds.find((x) => x.id === speed)?.ok ? speed : "slow", locked = t.speeds.some((x) => !x.ok);
  return (
    <div className="scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}>
      <div className="dialog armdlg" role="dialog" aria-modal aria-labelledby="armt" ref={ref} data-testid="arm-dialog">
        <h1 id="armt">{s.source === "real" ? "The real arm will move" : "Start the rehearsal rig"}{trial ? `: trial ${trial.trial_id}` : ""}</h1>
        <ul><li>Hands and people out of the arm's reach.</li><li>The 12 V switch is within reach.</li><li>You have 3 seconds after the click to take your hands away.</li></ul>
        <div className="speedrow"><b>Speed</b><div className="seg" role="radiogroup" aria-label="Speed">{t.speeds.map((x) => <button key={x.id} role="radio" aria-checked={x.id === pick} disabled={!x.ok || (!!trial && x.id !== pick)} onClick={() => setSpeed(x.id)}>{x.label}</button>)}</div>
          {locked && <span className="t3">Faster speeds unlock after {t.need} clean slow runs in a row: {t.clean} of {t.need} done.</span>}</div>
        {!t.ready && <p className="notready">Not ready: {t.hint || "measuring"}</p>}
        <footer>
          <button className="btn" data-first onClick={close}>Cancel</button>
          <button className="btn primary" disabled={!t.ready} data-testid="arm-go" onClick={() => { command("start", { confirm: "MOVE", speed: pick }).then((r) => { if (r.ok && !trial) go("operate"); }); close(); }}><Play />Move the arm</button>
        </footer>
      </div>
    </div>
  );
}

const TONE = { success: "ok", info: "info", warning: "warn", error: "danger" } as const;

export function Notifications() {
  const { inbox, set } = useUi(), { notes, clear, read } = useNotes(), [f, setF] = useState<"all" | Topic>("all"), ref = useTrap(inbox);
  useEffect(() => { if (inbox) read(); }, [inbox, notes.length]);
  if (!inbox) return null;
  const list = notes.filter((n) => f === "all" || n.topic === f);
  return (
    <div className="scrim clear" onMouseDown={(e) => { if (e.target === e.currentTarget) set({ inbox: false }); }}>
      <div className="inbox" role="dialog" aria-label="Notifications" ref={ref} data-testid="inbox">
        <header><h2>Notifications</h2><span className="grow" /><button className="btn sm" disabled={!notes.length} onClick={clear}>Clear</button><button className="btn ghost icon sm" aria-label="Close" onClick={() => set({ inbox: false })}><X /></button></header>
        <div className="filter"><Seg<"all" | Topic> label="Topic" value={f} onChange={setF} options={[{ value: "all", label: "All" }, ...TOPICS.map(([v, l]) => ({ value: v, label: l }))]} /></div>
        {list.length ? <ol>{list.map((n) => <li key={n.id}><span className="num t3">{new Date(n.at).toLocaleTimeString([], { hour12: false })}</span><Badge tone={TONE[n.level]}>{TOPICS.find(([k]) => k === n.topic)![1]}</Badge><p>{n.text}</p></li>)}</ol>
          : <Empty title="Nothing here yet">Finished runs, surprises, safety events and camera failures are listed here.</Empty>}
      </div>
    </div>
  );
}

export function Inbell() {
  const unread = useNotes((s) => s.unread), set = useUi((s) => s.set);
  return <button className="nav" onClick={() => set({ inbox: true })} title="Notifications" aria-label={`Notifications, ${unread} new`} data-testid="bell"><span className="bell"><Bell />{unread > 0 && <b>{unread > 99 ? "99+" : unread}</b>}</span><span>Alerts</span></button>;
}

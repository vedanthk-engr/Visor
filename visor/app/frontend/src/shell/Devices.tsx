/** Which USB port is the arm and which camera is which. Recognised automatically; the operator can overrule it here. */
import { Camera, Plug, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { toast } from "../core/notify";
import { engineTo, useUi } from "../core/store";
import { Badge } from "../design/ui";

interface Cam { index: number; name: string; nth: number }
interface Role { index: number | null; error: string; chosen: { name: string; nth: number } | null; calibrated: string | null }
interface Found { ports: { device: string; name: string; board: boolean }[]; cameras: Cam[]; port: { device: string | null; error: string; chosen: string | null };
  overhead: Role; wrist: Role; same: boolean; connected: boolean; can_connect: boolean }
type Key = "port" | "overhead" | "wrist";
const NAME: Record<Key, string> = { port: "Arm (COM port)", overhead: "Overhead camera", wrist: "Wrist camera" };

export function Devices() {
  const phase = useUi((x) => x.status.station?.phase), [d, set] = useState<Found | null>(null), [err, setErr] = useState(""), [draft, setDraft] = useState<Partial<Record<Key, string>>>({}), [busy, setBusy] = useState(false);
  const [shots, setShots] = useState<Record<number, string>>({}), [looking, setLooking] = useState(-1);
  const locked = !!phase && phase !== "placing" && phase !== "checking";
  const load = useCallback(() => fetch("/api/devices").then((r) => r.ok ? r.json() : Promise.reject(new Error(String(r.status)))).then((x) => { set(x); setErr(""); }).catch((e) => setErr(String(e.message))), []);
  useEffect(() => { if (locked) return; load(); const t = setInterval(load, 4000); return () => clearInterval(t); }, [load, locked]);      // a cable plugged in shows up by itself
  if (!d) return <p className="t2">{err ? `The list of devices is not available (${err}).` : "Looking for ports and cameras."}</p>;

  const current = (k: Key) => {
    if (k === "port") return d.port.chosen ?? "auto";
    const c = d[k].chosen;
    return !c ? "auto" : String(d.cameras.find((x) => x.name === c.name && x.nth === c.nth)?.index ?? "keep");
  };
  const value = (k: Key) => draft[k] ?? current(k), changed = (["port", "overhead", "wrist"] as Key[]).filter((k) => value(k) !== current(k));
  const label = (c: Cam) => c.name + (d.cameras.filter((x) => x.name === c.name).length > 1 ? ` (${c.nth + 1})` : "");
  const pick = (k: Key, v: string) => setDraft((p) => ({ ...p, [k]: v }));
  const save = async (connect: boolean) => {
    setBusy(true);
    try {
      if (changed.length) {
        const r = await fetch("/api/devices", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(changed.map((k) => [k, value(k)]))) }).then((x) => x.json());
        if (!r.ok) { toast.error(r.error ?? "The choice could not be saved"); return; }
        set((p) => ({ ...p!, ...r })); setDraft({});
      }
      if (connect) await engineTo("real");
      else toast.success("Saved. It is used at the next connection.");
    } catch (e) { toast.error(`The choice could not be saved (${e}).`); } finally { setBusy(false); }
  };
  const look = async (i: number) => {
    setLooking(i);
    try {
      const r = await fetch(`/api/devices/picture/${i}`, { method: "POST" });
      if (!r.ok) { toast.error((await r.json()).error ?? "No picture"); return; }
      const u = URL.createObjectURL(await r.blob());
      setShots((p) => { if (p[i]) URL.revokeObjectURL(p[i]); return { ...p, [i]: u }; });
    } catch (e) { toast.error(`No picture (${e}).`); } finally { setLooking(-1); }
  };
  const now = (k: Key) => {
    const e = d[k].error, found = k === "port" ? d.port.device : d[k].index == null ? null : label(d.cameras.find((c) => c.index === d[k].index) ?? { index: 0, name: "?", nth: 0 });
    return e || !found ? <span className="devnow"><Badge tone="warn">not found</Badge><span className="t2">{e}</span></span>
      : <span className="devnow"><Badge tone="ok">{current(k) === "auto" ? "recognised" : "chosen"}</Badge><span className="t2 clip" title={found}>{found}</span></span>;
  };
  const other = (k: "overhead" | "wrist") => { const c = d[k].chosen; return c && d[k].calibrated && c.name.toLowerCase() !== d[k].calibrated!.toLowerCase(); };
  const select = (k: Key) => (
    <div className="devrow" key={k}>
      <label htmlFor={`dev-${k}`}>{NAME[k]}</label>
      <select id={`dev-${k}`} className="field" value={value(k)} disabled={busy || locked} onChange={(e) => pick(k, e.target.value)} data-testid={`dev-${k}`}>
        <option value="auto">Automatic</option>
        {k === "port" ? <>
          {d.ports.map((p) => <option key={p.device} value={p.device}>{p.device}: {p.name}{p.board ? " (servo board)" : ""}</option>)}
          {d.port.chosen && !d.ports.some((p) => p.device === d.port.chosen) && <option value={d.port.chosen}>{d.port.chosen} (not plugged in)</option>}
        </> : <>
          {d.cameras.map((c) => <option key={c.index} value={String(c.index)}>{label(c)}</option>)}
          {current(k) === "keep" && <option value="keep">{d[k].chosen!.name} (not plugged in)</option>}
        </>}
      </select>
      {now(k)}
      {k !== "port" && other(k) && <p className="t2 devnote">The calibration was made with {d[k].calibrated}. Check the outline of the arm in the live picture before you start.</p>}
    </div>
  );
  return (
    <div className="stack" data-testid="devices">
      {select("port")}{select("overhead")}{select("wrist")}
      {d.same && <div className="warnbox" role="alert"><p>Overhead and wrist point to the same camera. Choose another one for one of them.</p></div>}
      <div className="row gap wraprow">
        <button className="btn primary sm" disabled={busy || locked || !d.can_connect} title={d.can_connect ? "" : "Start VISOR with Start_VISOR.bat to connect from here"} onClick={() => save(true)} data-testid="dev-connect"><Plug />{changed.length ? "Save and connect" : d.connected ? "Connect again" : "Connect the real arm"}</button>
        {changed.length > 0 && <button className="btn sm" disabled={busy || locked} onClick={() => save(false)} data-testid="dev-save">Save only</button>}
        <button className="btn ghost sm" onClick={load}><RefreshCw />Look again</button>
      </div>
      {locked && <p className="t2">Ports and cameras can be changed when the arm is folded down.</p>}
      {d.cameras.length > 0 && <><h3 className="h">Which camera is which</h3>
        <div className="shots">{d.cameras.map((c) => <figure key={c.index}>
          {shots[c.index] ? <img src={shots[c.index]} alt={`Test picture of ${label(c)}`} /> : <div className="noshot"><Camera size={18} /></div>}
          <figcaption><span className="clip" title={label(c)}>{label(c)}</span><button className="btn sm" disabled={locked || looking >= 0} onClick={() => look(c.index)} data-testid={`dev-look-${c.index}`}>{looking === c.index ? "Looking" : "Show picture"}</button></figcaption>
        </figure>)}</div></>}
    </div>
  );
}

import { useCallback, useEffect, useState } from "react";

const cache = new Map<string, unknown>();
/** GET a JSON endpoint; shows the cached answer at once and refreshes it. */
export function useApi<T>(url: string): { data: T | null; error: string; reload: () => void } {
  const [data, set] = useState<T | null>((cache.get(url) as T) ?? null), [error, setErr] = useState(""), [k, setK] = useState(0);
  useEffect(() => {
    let dead = false;
    fetch(url).then(async (r) => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); })
      .then((d) => { cache.set(url, d); if (!dead) { set(d); setErr(""); } }).catch((e) => { if (!dead) setErr(String(e.message)); });
    return () => { dead = true; };
  }, [url, k]);
  return { data, error, reload: useCallback(() => setK((x) => x + 1), []) };
}

/** Decodes the binary WebSockets off the main thread. Reconnects by itself, at least twice a second: an engine change takes a moment only. */
import { decode } from "@msgpack/msgpack";

const post = (m: unknown, t: Transferable[] = []) => (self as unknown as Worker).postMessage(m, t);
let base = "", sockets: Record<string, WebSocket | null> = { main: null, frames: null };
let want = { frames: true };
const retry: Record<string, number> = { main: 0, frames: 0 };

/** Newest picture wins: while one is decoded only the latest arrival waits, so a busy laptop never shows old pictures late. */
const busy: Record<string, boolean> = {}, next: Record<string, any> = {};
async function show(m: any) {
  if (busy[m.camera]) { next[m.camera] = m; return; }
  busy[m.camera] = true;
  for (let f = m; f; f = next[m.camera], next[m.camera] = undefined) {
    try {
      const bmp = await createImageBitmap(new Blob([f.jpeg], { type: "image/jpeg" }));
      post({ type: "frame", camera: f.camera, t: f.t, wall: f.wall, w: f.w, h: f.h, real: !!f.real, bmp, bytes: f.jpeg.length }, [bmp]);
    } catch { /* a damaged picture: the next one comes in a moment */ }
  }
  busy[m.camera] = false;
}

function open(name: "main" | "frames") {
  const ws = new WebSocket(base + (name === "main" ? "/ws" : "/ws/frames"));
  ws.binaryType = "arraybuffer";
  sockets[name] = ws;
  ws.onopen = () => { retry[name] = 0; post({ type: "link", name, up: true }); };
  ws.onclose = () => {
    post({ type: "link", name, up: false });
    retry[name] = Math.min(retry[name] + 1, 6);
    setTimeout(() => open(name), 150 * 1.3 ** retry[name]);
  };
  ws.onmessage = (e) => {
    const m = decode(new Uint8Array(e.data as ArrayBuffer)) as any;
    if (m.type === "state") {
      const b = new Float32Array(m.b.slice().buffer);
      post({ type: "state", n: m.n, t: m.t, wall: m.wall, epoch: m.epoch, b }, [b.buffer]);
    } else if (m.type === "frame") {
      if (!want.frames) return;
      show(m);
    } else post(m);
  };
}

self.onmessage = (e: MessageEvent) => {
  const m = e.data;
  if (m.op === "open") { base = m.base; open("main"); open("frames"); }
  else if (m.op === "send" && sockets.main?.readyState === 1) sockets.main.send(JSON.stringify(m.body));
  else if (m.op === "frames") want.frames = m.on;
};

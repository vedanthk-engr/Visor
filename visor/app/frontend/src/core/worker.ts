/** Decodes the binary WebSockets off the main thread. Reconnects by itself, at least twice a second: an engine change takes a moment only. */
import { decode } from "@msgpack/msgpack";

const post = (m: unknown, t: Transferable[] = []) => (self as unknown as Worker).postMessage(m, t);
let base = "", sockets: Record<string, WebSocket | null> = { main: null, frames: null };
let want = { frames: true };
const retry: Record<string, number> = { main: 0, frames: 0 };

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
  ws.onmessage = async (e) => {
    const m = decode(new Uint8Array(e.data as ArrayBuffer)) as any;
    if (m.type === "state") {
      const b = new Float32Array(m.b.slice().buffer);
      post({ type: "state", n: m.n, t: m.t, wall: m.wall, epoch: m.epoch, b }, [b.buffer]);
    } else if (m.type === "frame") {
      if (!want.frames) return;
      const bmp = await createImageBitmap(new Blob([m.jpeg], { type: "image/jpeg" }));
      post({ type: "frame", camera: m.camera, t: m.t, wall: m.wall, w: m.w, h: m.h, real: !!m.real, bmp, bytes: m.jpeg.length }, [bmp]);
    } else post(m);
  };
}

self.onmessage = (e: MessageEvent) => {
  const m = e.data;
  if (m.op === "open") { base = m.base; open("main"); open("frames"); }
  else if (m.op === "send" && sockets.main?.readyState === 1) sockets.main.send(JSON.stringify(m.body));
  else if (m.op === "frames") want.frames = m.on;
};

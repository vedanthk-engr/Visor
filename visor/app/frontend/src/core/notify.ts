/** Toasts with a memory: everything shown for a moment can be read again in the notification centre. */
import { toast as sonner } from "sonner";
import { create } from "zustand";

export type Level = "success" | "info" | "warning" | "error";
export type Topic = "run" | "camera" | "surprise" | "safety" | "system";
export interface Note { id: number; at: number; level: Level; topic: Topic; text: string }
export const TOPICS: [Topic, string][] = [["run", "Runs"], ["camera", "Cameras"], ["surprise", "Surprises"], ["safety", "Safety"], ["system", "System"]];

let n = 0;
export const useNotes = create<{ notes: Note[]; unread: number; add: (x: Omit<Note, "id" | "at">) => void; read: () => void; clear: () => void }>((set) => ({
  notes: [], unread: 0,
  add: (x) => set((s) => ({ notes: [{ ...x, id: ++n, at: Date.now() }, ...s.notes].slice(0, 300), unread: s.unread + 1 })),
  read: () => set({ unread: 0 }), clear: () => set({ notes: [], unread: 0 }),
}));
/** Keep in the history only (nothing pops up). */
export const note = (level: Level, text: string, topic: Topic) => useNotes.getState().add({ level, text, topic });
const show = (level: Level) => (text: string, topic: Topic = "system") => { note(level, text, topic); sonner[level](text); };
export const toast = { success: show("success"), info: show("info"), warning: show("warning"), error: show("error") };

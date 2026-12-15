import { createRoot } from "react-dom/client";
import "./design/tokens.css";
import "./app.css";
import { App } from "./shell/Shell";

createRoot(document.getElementById("root")!).render(<App />);

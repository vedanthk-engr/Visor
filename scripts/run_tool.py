"""One calibration tool in a console window of its own, opened from Mission Control > Hardware (visor/app/engines.py)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from visor.app.engines import TOOLS, port_of  # noqa: E402
from visor.paths import load_config  # noqa: E402


def main() -> None:
    t = next(x for x in TOOLS if x["id"] == sys.argv[1])
    hw = load_config(ROOT / "config.yaml").get("hw", {})
    print(f"\n  {t['name']}\n  {t['what']}\n")
    try:
        for cmd in filter(None, (t["cmd"], t.get("then"))):
            code = subprocess.call([x.format(port=port_of(hw)[0] or hw.get("port"), robot_id=hw.get("robot_id")) for x in cmd], cwd=ROOT)
            if code:
                print(f"\n  This step did not finish (code {code}). The old calibration is still in use unless it says otherwise above.")
                break
    except KeyboardInterrupt:
        print("\n  Stopped.")
    input("\n  Press Enter to go back to Mission Control.")


if __name__ == "__main__":
    main()

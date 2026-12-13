"""Stage 1 check: render 20 random scenes per condition to outputs/scenes/."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imageio, numpy as np
from visor.sim.scene import Scene, make_reach_check
from visor.sim.randomize import CONDITIONS, sample_scene

def main(n=20):
    out = Path("outputs/scenes"); out.mkdir(parents=True, exist_ok=True)
    sc = Scene(); check = make_reach_check(sc)
    t0 = time.time()
    for cond in CONDITIONS:
        tiles = []
        for k in range(n):
            cfg = sample_scene(500000 + k, cond, check)
            sc.reset(cfg)
            img = sc.render("overhead", 320, 240)
            imageio.imwrite(out / f"{cond}_{k:02d}.png", img)
            tiles.append(img)
        rows = [np.concatenate(tiles[r*5:(r+1)*5], 1) for r in range(n // 5)]
        imageio.imwrite(out / f"_grid_{cond}.png", np.concatenate(rows, 0))
        print(cond, "ok", f"{time.time()-t0:.1f}s")
    sc.reset(sample_scene(0, "standard", check)); imageio.imwrite("outputs/smoke_test.png", sc.render())

if __name__ == "__main__":
    main()

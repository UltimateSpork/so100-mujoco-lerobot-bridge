"""How much of the scripted grasp survives the bridge's open-loop replay?

Runs the grab skill through main.py's real pipeline (planner -> keyframes -> physics) in two ways:
    bridge    rl_grasp_bridge.plan_rl_grab with NO policy file: the pure scripted grasp, rolled out on a
              scratch copy and replayed as keyframes (this is what USE_RL_GRAB=1 does)
    keyframe  the original planner_actuators.plan_grab_for_arm   (only with --with-keyframe)

Same seeds for both. Success = held AND lifted > 4 cm after the whole skill (grasp + carry to the bin),
the same rule as the keyframe column in baseline_table.py. Needs the plan_rl_grab edit that allows
model_path=None.

    python bench_bridge.py                                  # all objects, 30 episodes
    python bench_bridge.py --objects red_block yellow_tee --episodes 20 --with-keyframe
"""
import argparse
import io
import os
from contextlib import redirect_stdout

os.environ["VISION_BACKEND"] = "off"

import numpy as np

import grasp_env as ge
import planner_actuators as pa
from baseline_table import fmt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=list(pa.OBJECT_SPECS))
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--with-keyframe", action="store_true")
    args = ap.parse_args()

    import main as m
    import check_scripted_grab as csg

    with redirect_stdout(io.StringIO()):
        _, _, sim = m.make_simulation()

    modes = ["bridge"] + (["keyframe"] if args.with_keyframe else [])
    table = {}
    for name in args.objects:
        print(f"\n=== {name} ===", flush=True)
        table[name] = {}
        for mode in modes:
            m.USE_RL_GRAB = (mode == "bridge")
            m.RL_GRAB_MODEL = None
            m.RL_GRAB_ACTION_MODE = "cartesian"
            m.RL_GRAB_RESIDUAL = True
            results = []
            for i in range(args.episodes):
                sim["rng"] = np.random.default_rng(args.seed + i)
                out = csg.run_trial(sim, name)
                if out is None:
                    continue
                held, lift = out
                results.append({"success": bool(held and lift > ge.LIFT_NEEDED), "lift": lift})
            table[name][mode] = results
            print(f"  {mode:9s}: {fmt(results)}", flush=True)

    width = 24
    print("\n" + "=" * (18 + width * len(modes)))
    print(f"{'object':18s}" + "".join(f"{c:<{width}s}" for c in modes))
    print("-" * (18 + width * len(modes)))
    totals = {c: [] for c in modes}
    for name, res in table.items():
        print(f"{name:18s}" + "".join(f"{fmt(res[c]):<{width}s}" for c in modes))
        for c in modes:
            totals[c] += res[c]
    print("-" * (18 + width * len(modes)))
    print(f"{'ALL':18s}" + "".join(f"{fmt(totals[c]):<{width}s}" for c in modes))


if __name__ == "__main__":
    main()

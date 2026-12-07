"""Where in the spawn region can the arm actually reach the hover and grasp points?

Purely kinematic (no physics steps), using pa.solve_ik with the pitch constraint the env uses.

    python ik_reach_map.py
    python ik_reach_map.py --pitches -55 -65 -75 -85 --hover 0.06 --step 0.02

Map legend (one character per grid point):
    .  hover and grasp both reachable (position error < 1 cm)
    H  hover point NOT reachable, grasp point reachable   <- the failure we saw in the traces
    G  grasp point NOT reachable, hover reachable
    X  neither reachable
    (blank) not a valid spawn spot (outside the reach ring or inside the bin)
Columns are world x (cm), rows are world y (cm). The arm base is printed so you can orient the map.
"""
import argparse
import os

os.environ["VISION_BACKEND"] = "off"

import numpy as np

import grasp_env as ge
import planner_actuators as pa

TOL = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="red_block")
    ap.add_argument("--pitches", type=float, nargs="+", default=[-55.0, -65.0, -75.0, -85.0])
    ap.add_argument("--hover", type=float, default=0.06, help="hover height above the object's rest z (m)")
    ap.add_argument("--depth", type=float, default=ge.SCRIPT_DEPTH, help="grasp height above rest z (m)")
    ap.add_argument("--step", type=float, default=0.02)
    args = ap.parse_args()

    env = ge.GraspEnv(task="grasp", objects=[args.object], randomize=False)
    model, scratch, arm = env.model, env.sim["scratch"], env.arm
    base = arm["base_xy"]
    rest = pa.object_rest_z(args.object)
    radius = pa.OBJECT_SPECS[args.object]["radius"]
    print(f"arm base at x={base[0] * 100:.1f} cm, y={base[1] * 100:.1f} cm   "
          f"wrist-pitch limits [{arm['q_lo'][3]:.2f}, {arm['q_hi'][3]:.2f}] rad   "
          f"hover +{args.hover * 100:.1f} cm, grasp +{args.depth * 100:.1f} cm")

    xs = np.arange(pa.SPAWN_X[0], pa.SPAWN_X[1] + 1e-9, args.step)
    ys = pa.TABLE_CENTER_XY[1] + np.arange(pa.SPAWN_DY[0], pa.SPAWN_DY[1] + 1e-9, args.step)

    def valid(xy):
        r = np.linalg.norm(xy - base)
        if not (ge.REACH_MIN <= r <= ge.REACH_MAX):
            return False
        return pa.dist_to_bin(xy) >= pa.BIN_RADIUS + radius + pa.MIN_BIN_GAP

    original_pitch = pa.GRIPPER_PITCH_DEG
    try:
        for pitch in args.pitches:
            pa.GRIPPER_PITCH_DEG = pitch
            grid, counts = [], {".": 0, "H": 0, "G": 0, "X": 0}
            for y in ys[::-1]:
                row = []
                for x in xs:
                    xy = np.array([x, y])
                    if not valid(xy):
                        row.append(" ")
                        continue
                    _, e_hover = pa.solve_ik(model, scratch, arm, np.array([x, y, rest + args.hover]), arm["seed_q"])
                    _, e_grasp = pa.solve_ik(model, scratch, arm, np.array([x, y, rest + args.depth]), arm["seed_q"])
                    ok_h, ok_g = e_hover < TOL, e_grasp < TOL
                    ch = "." if ok_h and ok_g else "H" if ok_g else "G" if ok_h else "X"
                    counts[ch] += 1
                    row.append(ch)
                grid.append((y, "".join(row)))
            total = sum(counts.values())
            print(f"\n--- gripper pitch {pitch:.0f} deg: {counts['.']}/{total} fully reachable "
                  f"(H={counts['H']}, G={counts['G']}, X={counts['X']}) ---")
            print("        x(cm): " + " ".join(f"{int(round(v * 100)):>3d}" for v in xs))
            for y, row in grid:
                print(f"  y={y * 100:6.1f}   " + "   ".join(row) if False else
                      f"  y={y * 100:6.1f}      " + "   ".join(row))
    finally:
        pa.GRIPPER_PITCH_DEG = original_pitch


if __name__ == "__main__":
    main()

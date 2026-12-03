"""Can your hand-written IK grab lift the block in the simulator? (Separates 'physics problem' from 'RL problem'.)

Self-contained: only needs main.py and planner_actuators.py.

    python check_scripted_grab.py [object_name] [trials]
"""
import io
import os
import sys
from contextlib import redirect_stdout

os.environ["VISION_BACKEND"] = "off"      # ground-truth positions, no camera

import mujoco
import numpy as np

import main as m
import planner_actuators as pa

LIFT_NEEDED = 0.04       # same success rule as grasp_env.py


def run_until_idle(sim, max_time=60.0):
    start = sim["data"].time
    while sim["mode"] != "idle" and sim["data"].time - start < max_time:
        m.update(sim)
        mujoco.mj_step(sim["model"], sim["data"])


def run_trial(sim, name):
    model, data = sim["model"], sim["data"]
    for other in pa.OBJECT_SPECS:
        m.park_object(sim, other)
    pa.ACTIVE_OBJECTS[:] = [name]
    m.reset_arms(model, data, sim["amap"])
    sim["grasped"].clear()
    sim["grip_latch"].clear()
    sim["skills"] = []
    sim["mode"] = "idle"

    xy = m.sample_xy(sim, name, {})
    if xy is None:
        return None
    m.place_object(sim, name, xy, m.random_yaw(sim))
    mujoco.mj_forward(model, data)
    for _ in range(250):                                  # let the block settle
        mujoco.mj_step(model, data)

    skill = {"skill": "grab", "object": name, "arm": None, "follow": 0.0, "attempt": 0}
    with redirect_stdout(io.StringIO()):                  # silence planner prints
        m.submit_skills(sim, [skill], check_targets=False)
        run_until_idle(sim)

    pos = pa.read_positions(data, [name])[name]
    held = bool(pa.held_objects(data, sim["amap"], sim["grasped"]))
    lift = float(pos[2] - pa.object_rest_z(name))
    return held, lift


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "red_block"
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    with redirect_stdout(io.StringIO()):
        _, _, sim = m.make_simulation()

    wins = 0
    for i in range(trials):
        result = run_trial(sim, name)
        if result is None:
            print(f"  trial {i + 1}: no free reachable spot for {name}")
            continue
        held, lift = result
        ok = held and lift > LIFT_NEEDED
        wins += int(ok)
        print(f"  trial {i + 1}: success={ok}  held={held}  lift={lift:.3f} m")
    print(f"Scripted grab of {name}: {wins}/{trials} lifted at least {LIFT_NEEDED * 100:.0f} cm while held")

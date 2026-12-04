"""Train, evaluate and watch an RL policy for the SO-100 in MuJoCo (SAC from Stable-Baselines3).

    pip install gymnasium stable-baselines3

    python train_rl.py train --task reach --steps 50000                       # saves sac_cart_reach.zip
    python train_rl.py train --task grasp --steps 200000 --load sac_cart_reach --out sac_cart_grasp
    python train_rl.py scripted --task grasp                                  # success rate of the hand-written controller
    python train_rl.py eval  --task grasp --load sac_cart_grasp
    python train_rl.py watch --task grasp --load sac_cart_grasp               # opens the MuJoCo viewer

Residual mode (recommended for grasping):
    python train_rl.py train --task grasp --residual --steps 150000           # saves sac_resid_grasp.zip
    python train_rl.py eval  --task grasp --residual --load sac_resid_grasp
The hand-written controller does the grasp and the policy learns small corrections on top of it (mostly the wrist
roll, chosen for the object's rotation). It starts out as good as the controller and can only improve from there.

Action modes: the default "cartesian" (move the fingertip + wrist roll + jaw) or the original "joint".
A model only works with the mode it was trained in: add --action-mode joint for sac_reach / sac_grasp / sac_grasp2.

Grasp training starts by recording --demos scripted attempts (default 60) into SAC's replay memory, so SAC sees
lifting rewards from the first update instead of having to discover lifting by chance. Use --demos 0 to turn it off.

Useful options: --objects red_block cyan_mug   --no-randomize   --seed 0   --demos 100
"""
import argparse
import time

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from grasp_env import GraspEnv, new_scripted_state, scripted_action


def make_env(args):
    return GraspEnv(task=args.task, objects=args.objects, randomize=not args.no_randomize,
                    action_mode=args.action_mode, residual=args.residual)


def tag(args):
    """File-name tag so cartesian models never overwrite the original joint-mode ones."""
    if args.residual:
        return "sac_resid_" + args.task
    return "sac_" + ("cart_" if args.action_mode == "cartesian" else "") + args.task


def load_model(args, env):
    try:
        return SAC.load(args.load, env=env, device="cpu")
    except ValueError as exc:
        raise SystemExit(f"Could not load {args.load}: {exc}\nThis usually means the model was trained with a different "
                         f"--action-mode or without/with --residual (this run uses action mode "
                         f"{args.action_mode!r}, residual={args.residual}).")


def seed_with_demos(model, env, episodes):
    """Run the hand-written controller and store every transition in SAC's replay memory (failures included)."""
    buffer = model.replay_buffer
    wins, steps = 0, 0
    for episode in range(episodes):
        obs, _ = env.reset()
        state, done = new_scripted_state(), False
        while not done:
            action = scripted_action(env.unwrapped, state, noise=0.15).astype(np.float32)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buffer.add(obs[None], next_obs[None], action[None], np.array([reward], dtype=np.float32),
                       np.array([done]), [{"TimeLimit.truncated": bool(truncated and not terminated)}])
            obs = next_obs
            steps += 1
        wins += int(info["is_success"])
    print(f"Seeded the replay memory with {steps} transitions from {episodes} scripted episodes "
          f"({wins} of them ended with the block lifted and held).")


def train(args):
    env = make_env(args)
    check_env(env)                                           # catches shape / dtype mistakes early
    env = Monitor(env, info_keywords=("is_success",))        # logs episode reward, length and success
    demos = args.demos
    if args.residual:                                        # the script already does the grasp: no demonstrations needed
        if demos:
            raise SystemExit("--demos is not used with --residual")
        demos = 0
    elif demos is None:                                      # default: demonstrations for cartesian grasp training
        demos = 60 if (args.task == "grasp" and args.action_mode == "cartesian") else 0
    if demos and (args.task != "grasp" or args.action_mode != "cartesian"):
        raise SystemExit("--demos only works with --task grasp and --action-mode cartesian")

    if args.load:
        model = load_model(args, env)
        print(f"Continuing from {args.load}")
    else:
        model = SAC("MlpPolicy", env, learning_starts=0 if demos else 5000, batch_size=256, device="cpu",
                    verbose=1, seed=args.seed)

    if demos:
        seed_with_demos(model, env, demos)
        model.learning_starts = 0                            # start learning from the demonstrations right away

    checkpoints = CheckpointCallback(save_freq=25_000, save_path="rl_checkpoints",
                                     name_prefix=tag(args))
    model.learn(total_timesteps=args.steps, callback=checkpoints, log_interval=10,
                reset_num_timesteps=not args.load)
    out = args.out or tag(args)
    model.save(out)
    print(f"Saved {out}.zip")


def evaluate(args):
    env = make_env(args)
    model = load_model(args, env)
    wins, total_dist = 0, 0.0
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        wins += int(info["is_success"])
        total_dist += info["distance"]
        print(f"  episode {episode + 1}: {info['object']:16s} success={info['is_success']}  "
              f"final distance={info['distance']:.3f} m  held={info.get('held')}  lift={info.get('lift', 0):.3f}")
    print(f"Success rate: {wins}/{args.episodes} = {wins / args.episodes:.0%}   "
          f"mean final distance {total_dist / args.episodes:.3f} m")


def scripted(args):
    """Success rate of the hand-written controller: the baseline a learned policy has to beat."""
    if args.task != "grasp" or args.action_mode != "cartesian":
        raise SystemExit("scripted mode needs --task grasp and --action-mode cartesian")
    args.residual = False                                    # run the plain script, not script + policy
    env = make_env(args)
    wins = 0
    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        state, done = new_scripted_state(), False
        while not done:
            _, _, terminated, truncated, info = env.step(scripted_action(env, state))
            done = terminated or truncated
        wins += int(info["is_success"])
        print(f"  episode {episode + 1}: success={info['is_success']}  held={info['held']}  lift={info['lift']:.3f}")
    print(f"Scripted controller: {wins}/{args.episodes} = {wins / args.episodes:.0%}")


def watch(args):
    import mujoco.viewer
    env = make_env(args)
    model = load_model(args, env)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.0, -0.02, 0.28]
        viewer.cam.distance = 1.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -30
        for _ in range(args.episodes):
            obs, _ = env.reset()
            done = False
            while not done and viewer.is_running():
                start = time.perf_counter()
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                viewer.sync()
                time.sleep(max(0.0, env.dt - (time.perf_counter() - start)))
            print(f"success={info['is_success']}  distance={info['distance']:.3f} m")
            if not viewer.is_running():
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval", "watch", "scripted"])
    parser.add_argument("--task", choices=["reach", "grasp"], default="reach")
    parser.add_argument("--objects", nargs="+", default=["red_block"])
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--load", default=None, help="model to continue from / evaluate (path without .zip)")
    parser.add_argument("--out", default=None, help="where to save the trained model")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-randomize", action="store_true")
    parser.add_argument("--demos", type=int, default=None, help="scripted episodes to seed the replay memory with (default 60 for cartesian grasp)")
    parser.add_argument("--action-mode", choices=["cartesian", "joint"], default="cartesian")
    parser.add_argument("--residual", action="store_true", help="policy learns corrections on top of the scripted grasp (cartesian grasp only)")
    args = parser.parse_args()
    if args.residual and (args.task != "grasp" or args.action_mode != "cartesian"):
        parser.error("--residual needs --task grasp and --action-mode cartesian")
    if args.mode in ("eval", "watch") and not args.load:
        parser.error(f"--load is required for {args.mode}")
    {"train": train, "eval": evaluate, "watch": watch, "scripted": scripted}[args.mode](args)

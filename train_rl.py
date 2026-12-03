"""Train, evaluate and watch an RL policy for the SO-100 in MuJoCo (SAC from Stable-Baselines3).

    pip install gymnasium stable-baselines3

    python train_rl.py train --task reach --steps 100000
    python train_rl.py train --task grasp --steps 300000 --load sac_reach     # continue from the reach policy
    python train_rl.py eval  --task grasp --load sac_grasp
    python train_rl.py watch --task grasp --load sac_grasp                    # opens the MuJoCo viewer

Useful options: --objects red_block cyan_mug   --no-randomize   --seed 0
"""
import argparse
import time

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from grasp_env import GraspEnv


def make_env(args):
    env = GraspEnv(task=args.task, objects=args.objects, randomize=not args.no_randomize)
    return env


def train(args):
    env = make_env(args)
    check_env(env)                                           # catches shape / dtype mistakes early
    env = Monitor(env, info_keywords=("is_success",))        # logs episode reward, length and success

    if args.load:
        model = SAC.load(args.load, env=env, device="cpu")
        print(f"Continuing from {args.load}")
    else:
        model = SAC("MlpPolicy", env, learning_starts=5000, batch_size=256, device="cpu",
                    verbose=1, seed=args.seed)

    checkpoints = CheckpointCallback(save_freq=25_000, save_path="rl_checkpoints",
                                     name_prefix=f"sac_{args.task}")
    model.learn(total_timesteps=args.steps, callback=checkpoints, log_interval=10,
                reset_num_timesteps=not args.load)
    out = args.out or f"sac_{args.task}"
    model.save(out)
    print(f"Saved {out}.zip")


def evaluate(args):
    env = make_env(args)
    model = SAC.load(args.load, env=env, device="cpu")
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


def watch(args):
    import mujoco.viewer
    env = make_env(args)
    model = SAC.load(args.load, env=env, device="cpu")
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
    parser.add_argument("mode", choices=["train", "eval", "watch"])
    parser.add_argument("--task", choices=["reach", "grasp"], default="reach")
    parser.add_argument("--objects", nargs="+", default=["red_block"])
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--load", default=None, help="model to continue from / evaluate (path without .zip)")
    parser.add_argument("--out", default=None, help="where to save the trained model")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-randomize", action="store_true")
    args = parser.parse_args()
    if args.mode != "train" and not args.load:
        parser.error(f"--load is required for {args.mode}")
    {"train": train, "eval": evaluate, "watch": watch}[args.mode](args)

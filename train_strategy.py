"""Train / evaluate the grasp-strategy policy (SAC, one decision per grasp attempt).

    python train_strategy.py train --steps 20000 --envs 6
    python train_strategy.py eval  --load sac_strategy --episodes 40
    python train_strategy.py eval  --baseline --episodes 40        # zero action = your current scripted grasp, retried

Start small to check the pipeline:  --objects red_block yellow_tee purple_dumbbell
"""
import argparse
from collections import defaultdict

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from strategy_env import StrategyEnv


def env_factory(objects, scale):
    def make():
        return Monitor(StrategyEnv(objects=objects, action_scale=scale), info_keywords=("is_success",))
    return make


def train(args):
    factories = [env_factory(args.objects, args.action_scale) for _ in range(args.envs)]
    venv = SubprocVecEnv(factories) if args.envs > 1 else DummyVecEnv(factories)
    venv.seed(args.seed)
    if args.load:
        model = SAC.load(args.load, env=venv, device="cpu")
    else:
        model = SAC("MlpPolicy", venv, gamma=0.9, learning_starts=500, ent_coef="auto_0.05", batch_size=256,
                    policy_kwargs=dict(net_arch=[256, 256]), device="cpu", verbose=1, seed=args.seed)
    ckpt = CheckpointCallback(save_freq=max(1, 2000 // args.envs), save_path="rl_checkpoints",
                              name_prefix="sac_strategy")
    model.learn(total_timesteps=args.steps, callback=ckpt, log_interval=10, reset_num_timesteps=not args.load)
    model.save(args.out)
    print(f"Saved {args.out}.zip")


def evaluate(args):
    model = None if args.baseline else SAC.load(args.load, device="cpu")
    rows = {}
    for name in args.objects:
        env = StrategyEnv(objects=[name], action_scale=args.action_scale)
        first, final, attempts, failed_first, recovered = 0, 0, 0, 0, 0
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            done, first_ok = False, None
            while not done:
                act = np.zeros(4, dtype=np.float32) if model is None else model.predict(obs, deterministic=True)[0]
                obs, _, term, trunc, info = env.step(act)
                if first_ok is None:
                    first_ok = info["is_success"]
                done = term or trunc
            first += int(first_ok)
            final += int(info["is_success"])
            attempts += info["attempt"]
            if not first_ok:
                failed_first += 1
                recovered += int(info["is_success"])
        n = args.episodes
        rows[name] = (first / n, final / n, attempts / n, recovered / max(1, failed_first))
    print(f"\n{'object':18s} {'1st try':>8s} {'<=3 tries':>10s} {'avg tries':>10s} {'recovery':>9s}")
    for name, (f, fin, avg, rec) in rows.items():
        print(f"{name:18s} {f:8.0%} {fin:10.0%} {avg:10.2f} {rec:9.0%}")
    print(f"{'MEAN':18s} {np.mean([r[0] for r in rows.values()]):8.0%} "
          f"{np.mean([r[1] for r in rows.values()]):10.0%}")


if __name__ == "__main__":
    from objects import OBJECT_SPECS
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--objects", nargs="+", default=list(OBJECT_SPECS))
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--load", default=None)
    ap.add_argument("--out", default="sac_strategy")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--action-scale", type=float, default=0.4,
                    help="multiplies the policy output; must match between train and eval")
    args = ap.parse_args()
    if args.mode == "eval" and not args.baseline and not args.load:
        ap.error("eval needs --load or --baseline")
    train(args) if args.mode == "train" else evaluate(args)

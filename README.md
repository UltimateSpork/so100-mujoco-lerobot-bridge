# SO-100 Tidy and Grasp Project

A SO-ARM100 robot arm that tidies objects on a table into a bin. It runs in MuJoCo and can drive a real SO-100.

## What has been built so far

- **Simulator** with one arm (two optional), a table, a bin and eight objects.
- **Typed commands** parsed by a local Ollama model, with a rule-based fallback.
- **Agent mode**, where the LLM picks an action, looks through the camera and decides the next step.
- **Vision** by colour segmentation or an Ollama vision model, using a simulated overhead camera.
- **Reinforcement learning** (SAC): a low-level reach/grasp policy and a grasp-strategy policy with up to 3 attempts.
- **Real hardware**: a servo bridge with movement limits, and red cube picking with a USB camera and YOLO.

### Files

| File | Purpose |
|---|---|
| `main.py` | Main simulator: viewer, typed commands, agent |
| `agent.py`, `llm.py` | Agent loop, command parser, episode memory |
| `planner_actuators.py`, `objects.py` | Settings, motion planning, IK, object catalogue |
| `vision.py` | Simulated camera perception |
| `grasp_env.py`, `train_rl.py` | Reach/grasp environment and training |
| `strategy_env.py`, `train_strategy.py` | Grasp-strategy environment and training |
| `strategy_grasp_bridge.py` | Runs the strategy policy inside `main.py` |
| `rl_grasp_bridge.py` | Runs the low-level policy (not called by `main.py` at present) |
| `hardware_bridge.py`, `rl_hardware_bridge.py` | Real SO-100 control |
| `pick_cube.py` | Camera + YOLO + RL cube picking |
| `yolo_detect.py` | Standalone YOLO detection viewer |

## Setup

Commands below are for **Windows PowerShell**. Run them from the project folder.

```powershell
pip install numpy scipy mujoco mujoco-menagerie gymnasium stable-baselines3 ollama ultralytics opencv-python

# Only needed to drive the real arm
pip install "lerobot[feetech]"

# Local LLM models (install Ollama first)
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:7b    # only for VISION_BACKEND=vlm
```

Files you supply or generate:

| File | Used by | How you get it |
|---|---|---|
| `best.pt` (YOLO weights) | `pick_cube.py`, `yolo_detect.py` | Train your own YOLO model |
| `sac_strategy_v3.zip` | `pick_cube.py`, `rl_hardware_bridge.py`, `main.py` (RL grab) | `train_strategy.py` |
| `camera_homography.json` | `pick_cube.py` | `pick_cube.py calibrate` |

## Safety for the real arm

- Start with the arm in its **stowed (home) pose**. All movement is measured from the starting pose.
- With `--live`, a self-test **moves several joints as soon as the arm connects**. Keep hands clear.
- When a script stops, including with Ctrl+C, the arm **moves back** to its starting pose.
- Run without `--live` first (dry run). `--no-selftest` skips the startup movement.
- Set your own port and calibration folder. The default folder is specific to the original PC.

```powershell
$env:SO100_PORT = "COM5"
$env:SO100_ID = "my_awesome_follower_arm"
$env:SO100_CALIB_DIR = "C:\path\to\calibration"
```

---

## 1. Main simulator: `main.py`

```powershell
python main.py                                          # open the viewer
python main.py --headless                               # no viewer, runs "push red block"
python main.py --headless "push red block" "reset"      # no viewer, several commands
```

`main.py` never moves the real arm: `BRIDGE_DRY_RUN = True` is set in the code.

The objects on the table are chosen at random (2 to 4). Use `spawn red block` if the one you want is missing.

### Commands typed at the `>` prompt

| Command | Action |
|---|---|
| `push red block` | Push an object into the bin |
| `push red block and blue ball` | Push several objects |
| `tidy everything` | Push all loose objects into the bin |
| `sweep left` / `sweep right` | Sweep one side of the table |
| `grab blue ball` | Pick up an object and hold it above the bin |
| `drop` | Open the gripper |
| `return` | Move the arm home |
| `reset` | Home the arm and lay out new random objects |
| `spawn` | Add one random object |
| `spawn mug` | Add a named object |
| `spawn 2` | Add 2 random objects |
| `despawn mug` / `despawn all` | Remove one object or all of them |
| `task put all the objects in the bin` | Agent mode (needs Ollama; viewer only) |
| `quit`, `exit` or `q` | Close the program |

After `grab`, type `drop` and then `return`.

Object names: `red_block`, `blue_ball`, `red_ball`, `yellow_tee`, `lime_bracket`, `cyan_mug`, `purple_dumbbell`, `magenta_cross`.

### Simulator options

Set these before running. They stay set until you close the PowerShell window.

```powershell
# Use the RL strategy policy for "grab"
$env:USE_RL_GRAB = "1"
$env:RL_GRAB_MODEL = "sac_strategy_v3"
$env:RL_STRATEGY_SCALE = "0.4"
python main.py

# Vision: color (default), vlm, or off (exact positions)
$env:VISION_BACKEND = "vlm"
python main.py

# Arms: one right arm (default), one left arm, or two
$env:SINGLE_ARM_SIDE = "left"
$env:NUM_ARMS = "2"
python main.py

# Remove a setting
Remove-Item Env:USE_RL_GRAB
```

---

## 2. Camera cube picking: `pick_cube.py`

`--weights` is required in every mode.

```powershell
# 1. Check detection (press q in the window to quit)
python pick_cube.py detect --weights best.pt

# 2. Calibrate camera to table. Moves the real arm.
python pick_cube.py calibrate --weights best.pt --live

# 3. Test in simulation only (needs calibration)
python pick_cube.py pick --weights best.pt --sim-only --viewer

# 4. Dry run (no servo commands)
python pick_cube.py pick --weights best.pt

# 5. Real arm
python pick_cube.py pick --weights best.pt --live
```

> **Always calibrate with `--live`.** Without it the arm does not move, but the result is still saved and overwrites your calibration.

Redo the calibration if the camera or the arm base moves.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--weights PATH` | required | YOLO model file |
| `--source N` | `1` | USB camera index |
| `--width N`, `--height N` | `1280`, `720` | Camera resolution |
| `--conf X` | `0.5` | Minimum detection confidence |
| `--class-name NAME` | any class | YOLO class to treat as the cube |
| `--calib PATH` | `camera_homography.json` | Calibration file |
| `--points N` | `6` | Number of calibration points (at least 4) |
| `--cam-side right\|left` | `right` | Camera side, seen from behind the arm |
| `--ws-fwd MIN MAX` | 8 cm span, computed at start | Workspace distance forward, in metres |
| `--ws-lat MIN MAX` | `0.09 0.17` | Workspace distance sideways, in metres |
| `--min-dz X` | `0.035` | Lowest jog height during calibration (m) |
| `--hover-dz X` | `0.06` | Alignment height during calibration (m) |
| `--object NAME` | `red_block` | Simulator object that stands for the real one |
| `--model PATH` | `sac_strategy_v3` | Strategy policy |
| `--action-scale X` | `0.4` | Must match the value used in training |
| `--port PORT` | `COM5` or `SO100_PORT` | Arm serial port |
| `--live` | off | Send real servo commands |
| `--no-selftest` | off | Skip the startup joint movement |
| `--viewer` | off | Show the MuJoCo viewer while picking |
| `--sim-only` | off | Pick in simulation only (not with `--live`) |
| `--no-view` | off | Hide the camera window |
| `--timeout S` | `15` | Seconds to search for the cube |
| `--hold-margin DEG` | `5` | Jaw gap that counts as holding something |

Example with options:

```powershell
python pick_cube.py pick --weights best.pt --live --source 0 --conf 0.6 --cam-side left --viewer
```

### Keys during calibration

First click the centre of the arm base in the camera window. For each point, place the cube, press Enter, then jog the fingertip over it. Type a key and press Enter.

| Key | Action |
|---|---|
| `a` / `d` | Turn base left / right |
| `w` / `s` | Fingertip up / down |
| `q` / `e` | Pull in / push out |
| `z` / `x` | Smaller / bigger step |
| `k` | Skip this point |
| `s` at the capture or base-marking prompt | Skip |
| Enter | Confirm |

Keys can be combined, for example `aad`.

---

## 3. Hardware test without a camera: `rl_hardware_bridge.py`

Runs the strategy policy at a position you type in.

```powershell
python rl_hardware_bridge.py --x 0.08 --y -0.12                     # dry run
python rl_hardware_bridge.py --x 0.08 --y -0.12 --live              # real arm
python rl_hardware_bridge.py --object red_block --x 0.08 --y -0.12 --yaw 0.5 --model sac_strategy_v3 --action-scale 0.4 --port COM5 --no-selftest
```

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | `sac_strategy_v3` | Strategy policy |
| `--action-scale X` | `0.4` | Must match training |
| `--object NAME` | `red_block` | Object type |
| `--x`, `--y` | `-0.02`, `-0.16` | Object position in metres (see Known issues) |
| `--yaw` | `0.0` | Object rotation in radians |
| `--port PORT` | `COM5` or `SO100_PORT` | Arm serial port |
| `--live` | off | Send real servo commands |
| `--no-selftest` | off | Skip the startup joint movement |

This test has no camera, so it cannot detect success from the object's position.

---

## 4. Strategy policy training: `train_strategy.py`

**This script currently crashes on startup. Apply fix 1 in Known issues first.**

```powershell
# Quick pipeline check
python train_strategy.py train --steps 2000 --envs 1 --objects red_block yellow_tee purple_dumbbell --out sac_test

# Train
python train_strategy.py train --steps 20000 --envs 6 --out sac_strategy_v3

# Continue training
python train_strategy.py train --load sac_strategy_v3 --steps 20000 --out sac_strategy_v4

# Evaluate
python train_strategy.py eval --load sac_strategy_v3 --episodes 40

# Baseline: the scripted grasp, retried
python train_strategy.py eval --baseline --episodes 40
```

Training with `--out sac_strategy_v3` overwrites an existing model of that name.

| Option | Default | Meaning |
|---|---|---|
| `--objects A B ...` | all eight | Objects to use |
| `--steps N` | `20000` | Training steps (one step is one grasp attempt) |
| `--envs N` | `4` | Parallel environments |
| `--load PATH` | none | Model to continue or evaluate |
| `--out NAME` | `sac_strategy` | Saved model name |
| `--episodes N` | `30` | Evaluation episodes per object |
| `--seed N` | `0` | Random seed |
| `--baseline` | off | Evaluate without a model |
| `--action-scale X` | `0.4` | Must match between training and use |

---

## 5. Reach and grasp training: `train_rl.py`

```powershell
# Reach
python train_rl.py train --task reach --steps 50000
python train_rl.py eval  --task reach --load sac_cart_reach

# Grasp, starting from the reach model
python train_rl.py train --task grasp --steps 200000 --load sac_cart_reach --out sac_cart_grasp
python train_rl.py eval  --task grasp --load sac_cart_grasp
python train_rl.py watch --task grasp --load sac_cart_grasp

# Success rate of the hand-written controller
python train_rl.py scripted --task grasp

# Residual mode (recommended for grasping)
python train_rl.py train --task grasp --residual --steps 150000
python train_rl.py eval  --task grasp --residual --load sac_resid_grasp
python train_rl.py watch --task grasp --residual --load sac_resid_grasp

# Older joint-mode models
python train_rl.py eval --task grasp --action-mode joint --load sac_grasp
```

| Option | Default | Meaning |
|---|---|---|
| `--task reach\|grasp` | `reach` | Task |
| `--objects A B ...` | `red_block` | Objects to use |
| `--steps N` | `100000` | Training steps |
| `--load PATH` | none | Model path without `.zip` (needed for eval and watch) |
| `--out NAME` | automatic | Saved model name |
| `--episodes N` | `20` | Episodes for eval, watch and scripted |
| `--seed N` | `0` | Random seed |
| `--no-randomize` | off | Fixed physics properties |
| `--demos N` | `60` for Cartesian grasp | Scripted episodes to seed training (`0` turns it off) |
| `--action-mode cartesian\|joint` | `cartesian` | Must match how the model was trained |
| `--residual` | off | Learn corrections on the scripted grasp (not with `--demos`) |

---

## 6. YOLO viewer: `yolo_detect.py`

```powershell
python yolo_detect.py --model best.pt --source usb0
python yolo_detect.py --model best.pt --source usb1 --thresh 0.6 --resolution 640x480
python yolo_detect.py --model best.pt --source usb0 --resolution 640x480 --record
python yolo_detect.py --model best.pt --source test.jpg
python yolo_detect.py --model best.pt --source test_dir
python yolo_detect.py --model best.pt --source testvid.mp4
python yolo_detect.py --model best.pt --source picamera0 --resolution 640x480   # Raspberry Pi
```

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | required | YOLO model file |
| `--source SRC` | required | Image, folder, video, `usbN` or `picameraN` |
| `--thresh X` | `0.5` | Minimum confidence (values under 0.25 have no extra effect) |
| `--resolution WxH` | source size | Display size |
| `--record` | off | Save `demo1.avi` (needs `--resolution`) |

Keys: `q` quit, `s` pause, `p` save `capture.png`.

---

## Help for any script

```powershell
python pick_cube.py --help
python rl_hardware_bridge.py --help
python train_rl.py --help
python train_strategy.py --help    # after fix 1
python yolo_detect.py --help
```

## Output files

| File or folder | Contents |
|---|---|
| `hardware_bridge.log` | Arm commands, limits and telemetry |
| `memory_log.jsonl` | Past agent tasks and their results |
| `camera_homography.json` | Camera calibration |
| `rl_checkpoints/` | Training checkpoints |
| `*.zip` | Saved models |

## Known issues

**1. `train_strategy.py` crashes with a circular import.** To fix it, edit `strategy_grasp_bridge.py`:

- In `build_strategy_obs`, change `max_attempts=se.MAX_ATTEMPTS` to `max_attempts=None`. Make this the first line of the function body: `max_attempts = max_attempts or se.MAX_ATTEMPTS`
- In `rollout_strategy_attempt`, change `max_steps=se.ATTEMPT_STEP_LIMIT` to `max_steps=None`. Make this the first line of the function body: `max_steps = max_steps or se.ATTEMPT_STEP_LIMIT`

**2. Default position in `rl_hardware_bridge.py` is out of range.** `(-0.02, -0.16)` is about 27 cm from the right arm's base, beyond the 25 cm training range. Pass `--x` and `--y`.

**3. RL grab in `main.py` has a mismatched default model.** It defaults to `best_grasp_policy`, so set `RL_GRAB_MODEL=sac_strategy_v3`.

**4. `RL_GRAB_ACTION_MODE` and `RL_GRAB_RESIDUAL` have no effect.** `main.py` reads them but does not use them.

**5. `red_block` and `red_ball` are the same colour.** Colour vision can confuse them.

**6. The camera code is written for Windows.** It uses DirectShow. Video files in `yolo_detect.py` may fail to open because of this.

## Suggested order for a new user

1. `python main.py`, then try `spawn red block` and `push red block`.
2. `python pick_cube.py detect --weights best.pt`
3. `python pick_cube.py calibrate --weights best.pt --live`
4. `python pick_cube.py pick --weights best.pt --sim-only --viewer`
5. `python pick_cube.py pick --weights best.pt --live`
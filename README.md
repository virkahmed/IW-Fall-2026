# RL motion tracking for UniMate/Mixamo clips

Trains one policy that makes a physically simulated humanoid track the 1,429 physically plausible
Mixamo clips (DeepMimic/PHC-style), then tests it on 171 held-out clips in a different simulator
(sim-to-sim: trained in GPU MuJoCo-MJX, tested in CPU MuJoCo) under perturbations.

## Files
| file | what it does |
|---|---|
| `build_model.py` | builds `data/humanoid.xml` (65 kg body, box feet, 63 PD-motorized hinges) and `data/refs.npz` (all clips in that model's coordinates, train/test split, plausibility score) |
| `tracking_env.py` | the RL environment: random clip + frame start, 30 Hz policy, reward for matching the reference, ends on fall (> 0.5 m off) or clip end, random pushes |
| `train.py` | PPO (Brax) on MJX; writes `runs/<name>/progress.csv` and `params_*.pkl` checkpoints |
| `eval.py` | test suite in CPU MuJoCo: held-out clips x {nominal, low/high friction, +15% mass, 80% motor strength, pushes}, plus videos (orange = sim, green = reference) |
| `setup_neuronic.sh`, `neuronic_train.sbatch` | one-time setup, overnight job |

## Running on Neuronic

**0. Be on campus wifi or the OIT VPN**, then from a WSL (Ubuntu) terminal on your laptop: `ssh <netid>@neuronic.cs.princeton.edu`

**1. Copy the folder to Neuronic** (from WSL on your laptop):
```bash
cd "/mnt/c/Users/avirk/Courses/Fall 2026/IW/code"
scp -r rl_tracking <netid>@neuronic.cs.princeton.edu:~/
```

**2. One-time setup, inside a GPU allocation** (never on the login node):
```bash
ssh <netid>@neuronic.cs.princeton.edu
df -h ~                          # need ~6 GB free; if not, see the note in setup_neuronic.sh
cd ~/rl_tracking
salloc --gres=gpu:1 -c 4 --mem=16G -t 1:00:00 srun --pty $SHELL -l
bash setup_neuronic.sh          # Python 3.12 env, JAX+CUDA, GPU check, builds data/refs.npz
export PATH=$(cat .env_path)/bin:$PATH
python train.py --smoke         # ~3-5 min, mostly compiling; should end with "done in ..."
exit                            # leave the allocation
```

**3. Launch the overnight run:**
```bash
sbatch neuronic_train.sbatch                 # default: 400M steps, 4096 parallel envs, 10 h limit
squeue -u $USER                              # is it running?
tail -f logs/train_<jobid>.out               # progress lines every ~2.5% of training
```
If `sbatch` complains about a partition/account, fill in the commented `#SBATCH` lines.
The first progress line takes several minutes (XLA compilation). After that, check `steps_per_s`:
the run takes `400e6 / steps_per_s` seconds. If that's over ~9 h, rerun with fewer steps:
`STEPS=2e8 sbatch neuronic_train.sbatch`.

**4. What to watch in `progress.csv`** (evaluated on held-out clips):
- `eval_fall_rate`: fraction of episodes ending in a fall. Starts ~0.6; good is < 0.1.
- `eval_body_err_m`: mean body-position error. Starts ~0.10 m; good is < 0.04 m.
- `eval_ep_len`: grows as the character survives longer.

**5. Results.** The job runs `eval.py` at the end. Results land in `runs/<RUN>/eval_step<N>/`:
`results.csv` (per clip, per condition) and 6 videos. Re-run any time on any checkpoint:
```bash
python eval.py runs/<RUN>/params_latest.pkl --videos 6
python eval.py runs/<RUN>/params_latest.pkl --clips Walk Jump Dance --videos 4
python eval.py --pd-only        # the no-learning baseline, for comparison
```
Bring results back to your laptop: `scp -r <netid>@neuronic.cs.princeton.edu:~/rl_tracking/runs ./`

## Baseline the policy has to beat (motors only, no learning, 40 held-out clips)
| condition | success | MPJPE | survival |
|---|---|---|---|
| nominal | 10% | 98 mm | 38% |
| low friction | 5% | 106 mm | 38% |
| pushes | 2.5% | 100 mm | 36% |

## Design choices worth knowing
- **Residual actions**: the policy outputs a correction (±0.5 rad scale) on top of the reference
  joint angles; much faster to learn. `--absolute-actions` turns it off.
- **Training clips**: inverse-dynamics residual < 0.1 x body weight (`--max-plaus` to change).
- **Observation**: own state + 4 future reference frames (t+1, 2, 4, 8), all in the heading frame.
- **Reward**: 0.5 body position + 0.2 joint angle + 0.1 joint velocity + 0.2 root velocity.

## One policy for many skeletons (added 2026-11-17)

| file | what it does |
|---|---|
| `build_skeleton.py` | any UniMate skeleton + clips -> simulated body (capsules, 3 hinges per joint, motor limits from its own mass) |
| `make_bodies.py` | the body set: 10 humanoid proportion variants (Mixamo clips), 10 quadruped variants of the Unitree Go2 (procedural gaits), 1 hexapod (procedural, test only). Last 2 of each family are held out. |
| `morph_env.py` | many bodies at once; each joint is a token (its state, its targets, what it is); same-structure bodies share one simulation batch |
| `morph_policy.py` | the policy: a transformer over joint tokens, with tree distance between joints as attention bias |
| `train_multi.py` | PPO over all bodies with one network |
| `eval_multi.py` | CPU MuJoCo test per body: held-out clips on trained bodies, unseen proportions, unseen skeleton type; motors-only baseline for each |

On Neuronic:
```bash
cd ~/rl_tracking
srun -c 4 --mem=24G -t 0:45:00 bash -c 'export PATH=$(cat .env_path)/bin:$PATH; python make_bodies.py'
sbatch neuronic_multi.sbatch          # the shared policy, ~3e8 steps
sbatch neuronic_specialists.sbatch    # baselines: one policy for human_00, one for quad_00
tail -f logs/multi_*.out
```
The quadruped and hexapod motion is procedural (walk / trot / pace / bound / turn / stand), a stand-in
until UniMate-generated Go2 motion replaces it (`generate_go2.sh`, then `build_skeleton.py`).

### More skeleton types, real Go2 motion, results (added 2026-11-18)
| file | what it does |
|---|---|
| `make_bodies.py --zoo` | 8 training skeleton types (humanoid: full / no arms / one arm / shorter spine; legged: Go2 / Go2 without head / Go2 with tail / 8 legs) + held-out types (6 legs, a 6-joint tail, no arms + shorter spine). Writes `data/bodies_zoo`. |
| `neuronic_zoo.sbatch` | builds the zoo if needed, trains one policy on all 8 types (2e8 steps), tests it |
| `setup_unimate_neuronic.sh`, `neuronic_go2.sbatch` | UniMate inference env on Neuronic; generates Go2 motion from 30 text prompts -> `~/UniMate/dataset/features/go2_gen` |
| `make_bodies.py --go2-clips <folder>` | use that generated motion for the Go2-type bodies (plus half as many procedural clips) |
| `neuronic_evallong.sbatch` | the short-clip policy tested on the long clips (CPU only) |
| `summarize_multi.py` | charts + tables for a shared-policy run, optionally vs the specialists |

```bash
# copy the UniMate code once (from WSL, in .../IW/code):
#   ssh <netid>@neuronic.cs.princeton.edu mkdir -p UniMate
#   scp -r unimate data_process configs scripts assets requirements.txt <netid>@neuronic.cs.princeton.edu:~/UniMate/
sbatch neuronic_go2.sbatch            # ~20 min env install the first time, then generation
sbatch neuronic_evallong.sbatch
sbatch neuronic_zoo.sbatch            # procedural quadruped motion; or after the Go2 job:
#   srun -c 4 --mem=32G -t 1:00:00 bash -c 'export PATH=$(cat .env_path)/bin:$PATH; python make_bodies.py --zoo --go2-clips ~/UniMate/dataset/features/go2_gen'
#   sbatch neuronic_zoo.sbatch
python summarize_multi.py runs/multi_<date> --spec runs/spec_human_00_* runs/spec_quad_00_*
```

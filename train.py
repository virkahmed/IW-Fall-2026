"""Train a motion-tracking policy with PPO (Brax) on MJX.

  python train.py --run-name first                     # full run (GPU), ~400M steps
  python train.py --smoke                              # tiny CPU run to check everything wires up

Writes runs/<name>/: config.json, progress.csv (reward, tracking error, fall rate, steps/s),
and params_<step>.pkl + params_latest.pkl (load these with eval.py).
"""
import argparse, csv, functools, json, os, pickle, time

ap = argparse.ArgumentParser()
ap.add_argument("--run-name", default=time.strftime("run_%m%d_%H%M"))
ap.add_argument("--steps", type=float, default=4e8, help="total environment steps (30 Hz control steps)")
ap.add_argument("--num-envs", type=int, default=4096)
ap.add_argument("--batch-size", type=int, default=512)
ap.add_argument("--minibatches", type=int, default=32)
ap.add_argument("--unroll", type=int, default=20)
ap.add_argument("--updates-per-batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--entropy", type=float, default=5e-3)
ap.add_argument("--gamma", type=float, default=0.97)
ap.add_argument("--num-evals", type=int, default=40, help="log/checkpoint this many times over the run")
ap.add_argument("--hidden", default="1024,512,256")
ap.add_argument("--absolute-actions", action="store_true",
                help="policy outputs absolute PD targets instead of a correction to the reference")
ap.add_argument("--max-plaus", type=float, default=0.1, help="train on clips with ID residual below this")
ap.add_argument("--no-push", action="store_true")
ap.add_argument("--impl", default="jax", choices=["jax", "warp"], help="MJX backend (warp = MuJoCo Warp, needs warp-lang)")
ap.add_argument("--resume", default=None, help="params .pkl to start from")
ap.add_argument("--body", default=None, help="a body folder from build_skeleton.py (e.g. data/go2); default: the Mixamo humanoid")
ap.add_argument("--refs", default=None, help="reference dataset (default: data/refs.npz, or the body's refs.npz; "
                "use .../refs_feasible.npz for the feasibility-filtered set)")
ap.add_argument("--fall-penalty", type=float, default=0.0, help="reward subtracted on the step the character falls")
ap.add_argument("--term-dist", type=float, default=0.5, help="a body part this far (m) off the reference = fall")
ap.add_argument("--adaptive-lr", action="store_true", help="adapt the learning rate to keep policy updates small (helps plateaus)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.steps, args.num_envs, args.batch_size, args.minibatches, args.unroll = 2 * 16 * 4 * 8, 16, 16, 4, 8
    args.num_evals, args.hidden, args.run_name = 2, "64,64", "smoke"

import jax
if args.resume:  # the network must match the checkpoint's size
    args.hidden = ",".join(str(h) for h in pickle.load(open(args.resume, "rb"))["hidden"])
from brax.training.agents.ppo import train as ppo
from brax.training.agents.ppo import networks as ppo_networks
from brax.envs.wrappers.training import VmapWrapper
from tracking_env import TrackingEnv

HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, "runs", args.run_name)
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
print("devices:", jax.devices(), flush=True)

env_kw = dict(residual=not args.absolute_actions, max_plaus=args.max_plaus, impl=args.impl,
              push_prob=0.0 if args.no_push else 1 / 90.0, fall_penalty=args.fall_penalty,
              term_dist=args.term_dist, refs_path=os.path.join(HERE, args.refs) if args.refs else None, body=args.body)
env = TrackingEnv(split="train", **env_kw)
eval_env = TrackingEnv(split="test", **env_kw)
print(f"train clips {len(env.ref.clip_ids)}, test clips {len(eval_env.ref.clip_ids)}, "
      f"obs {env.observation_size}, act {env.action_size}", flush=True)

hidden = tuple(int(h) for h in args.hidden.split(","))
make_networks = functools.partial(ppo_networks.make_ppo_networks,
                                  policy_hidden_layer_sizes=hidden, value_hidden_layer_sizes=hidden)


def wrap_env_fn(e, **_):        # the env resets itself to a new clip; brax only needs to vmap it
    return VmapWrapper(e)


log_path = os.path.join(out, "progress.csv")
t0 = time.time()
fields = ["step", "minutes", "steps_per_s", "eval_reward", "eval_ep_len", "eval_body_err_m",
          "eval_fall_rate", "eval_r_pos"]
with open(log_path, "w", newline="") as fh:
    csv.writer(fh).writerow(fields)


def progress(step, m):
    el = time.time() - t0
    n = max(m.get("eval/avg_episode_length", 1.0), 1.0)
    row = [int(step), round(el / 60, 1), round(step / max(el, 1e-6)),
           round(float(m.get("eval/episode_reward", 0)), 2), round(float(n), 1),
           round(float(m.get("eval/episode_body_err", 0)) / n, 4),
           round(float(m.get("eval/episode_fell", 0)), 3),
           round(float(m.get("eval/episode_r_pos", 0)) / n, 3)]
    with open(log_path, "a", newline="") as fh:
        csv.writer(fh).writerow(row)
    print(" | ".join(f"{k}={v}" for k, v in zip(fields, row)), flush=True)


def save_params(step, make_policy, params):
    blob = dict(params=jax.device_get(params), hidden=hidden, env_kw=env_kw, step=int(step),
                obs_size=env.observation_size, act_size=env.action_size)
    for name in (f"params_{int(step):012d}.pkl", "params_latest.pkl"):
        with open(os.path.join(out, name), "wb") as fh:
            pickle.dump(blob, fh)


restore = None
if args.resume:
    restore = pickle.load(open(args.resume, "rb"))["params"]

make_inference_fn, params, _ = ppo.train(
    environment=env, eval_env=eval_env, wrap_env_fn=wrap_env_fn,
    num_timesteps=int(args.steps), episode_length=eval_env.max_clip_len, num_envs=args.num_envs,
    batch_size=args.batch_size, num_minibatches=args.minibatches, unroll_length=args.unroll,
    num_updates_per_batch=args.updates_per_batch, learning_rate=args.lr, entropy_cost=args.entropy,
    discounting=args.gamma, gae_lambda=0.95, clipping_epsilon=0.2, max_grad_norm=1.0,
    normalize_observations=True, reward_scaling=1.0, bootstrap_on_timeout=False,
    num_evals=args.num_evals, num_eval_envs=min(256, args.num_envs), deterministic_eval=True,
    network_factory=make_networks, seed=args.seed, progress_fn=progress, policy_params_fn=save_params,
    restore_params=restore,
    learning_rate_schedule='ADAPTIVE_KL' if args.adaptive_lr else None)
save_params(int(args.steps), None, params)
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)

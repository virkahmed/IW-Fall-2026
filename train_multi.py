"""Train ONE tracking policy on many bodies at once (PPO, skeleton-conditioned transformer).

  python train_multi.py --bodies data/bodies --run-name multi       # all bodies listed for training
  python train_multi.py --smoke --bodies data/bodies_test           # tiny CPU check

Each iteration: every body's environments run `--unroll` steps with the same network, then the
network is updated on all of it together. Writes runs/<name>/progress.csv (fall rate and tracking
error per body), params_latest.pkl and periodic snapshots; test with eval_multi.py.
"""
import argparse, csv, json, os, pickle, time

ap = argparse.ArgumentParser()
ap.add_argument("--bodies", default="data/bodies", help="folder with bodies.json from make_bodies.py")
ap.add_argument("--only", nargs="*", help="train on these bodies instead of the manifest's training list")
ap.add_argument("--run-name", default=time.strftime("multi_%m%d_%H%M"))
ap.add_argument("--steps", type=float, default=3e8)
ap.add_argument("--num-envs", type=int, default=4096)
ap.add_argument("--unroll", type=int, default=32)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--minibatches", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--gamma", type=float, default=0.97)
ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--log-every", type=int, default=10, help="iterations")
ap.add_argument("--save-every", type=int, default=100, help="iterations")
ap.add_argument("--resume", default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
if args.smoke:
    args.num_envs, args.unroll, args.minibatches, args.epochs = 12, 8, 2, 1
    args.d, args.layers, args.heads, args.log_every, args.save_every = 32, 1, 2, 1, 1
    args.steps, args.run_name = 3 * 12 * 8, "smoke_multi"

import numpy as np
import jax
import jax.numpy as jnp
import optax
from morph_env import load_groups, TOKEN_DIM, NBUCKET
from morph_policy import MorphNet

HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, "runs", args.run_name)
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
print("devices:", jax.devices(), flush=True)

man = json.load(open(os.path.join(HERE, args.bodies, "bodies.json")))
names = args.only or man["train"]
groups = load_groups([os.path.join(args.bodies, n) for n in names], "train")
V_total = sum(g.V for g in groups)
n_env = max(1, args.num_envs // V_total)
Jmax = max(g.J for g in groups)
N = n_env * V_total
body_names = [b.name for g in groups for b in g.bodies]
print(f"{len(groups)} skeleton types, {V_total} bodies: {body_names}", flush=True)
print(f"{n_env} envs per body ({N} total), {Jmax} joint tokens max, token dim {TOKEN_DIM}", flush=True)

# ---- fixed per-env layout: which tokens are real, tree distances, which action numbers count
MASK, DIST, VALID = [], [], []
for g in groups:
    J = g.J
    m = np.zeros(Jmax, bool); m[:J] = True
    dd = np.full((Jmax, Jmax), NBUCKET, np.int32); dd[:J, :J] = g.dist
    MASK.append(np.broadcast_to(m, (g.V * n_env, Jmax)))
    DIST.append(np.broadcast_to(dd, (g.V * n_env, Jmax, Jmax)))
    va = np.zeros((g.V, Jmax, 3), bool); va[:, :J] = np.asarray(g.vs["valid"])
    VALID.append(np.repeat(va, n_env, 0))
MASK, DIST, VALID = (jnp.asarray(np.concatenate(x)) for x in (MASK, DIST, VALID))


def pad(x, J):           # (..., J_g, F) -> (..., Jmax, F)
    return jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, Jmax - J), (0, 0)])


def gather(xs):          # per-group (V, n, J_g, F) -> (N, Jmax, F)
    return jnp.concatenate([pad(x.reshape(-1, g.J, x.shape[-1]), g.J) for x, g in zip(xs, groups)])


pi_net = MorphNet(args.d, args.layers, args.heads, value=False)
v_net = MorphNet(args.d, args.layers, args.heads, value=True)
key = jax.random.PRNGKey(args.seed)
k1, k2, key = jax.random.split(key, 3)
dummy = (jnp.zeros((1, Jmax, TOKEN_DIM)), jnp.ones((1, Jmax), bool), jnp.zeros((1, Jmax, Jmax), jnp.int32))
params = dict(pi=pi_net.init(k1, *dummy), v=v_net.init(k2, *dummy), log_std=jnp.full(3, -1.0, jnp.float32))
norm = dict(mean=jnp.zeros(TOKEN_DIM, jnp.float32), var=jnp.ones(TOKEN_DIM, jnp.float32),
            count=jnp.array(1e-4, dtype=jnp.float32))          # fixed dtypes: no recompiles
if args.resume:
    blob = pickle.load(open(args.resume, "rb"))
    params = jax.tree.map(jnp.asarray, blob["params"])
    norm = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), blob["norm"])
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
opt_state = opt.init(params)
print(f"policy {sum(x.size for x in jax.tree.leaves(params['pi'])):,} parameters, value "
      f"{sum(x.size for x in jax.tree.leaves(params['v'])):,}", flush=True)


def normalize(x, nm):
    return jnp.clip((x - nm["mean"]) / jnp.sqrt(nm["var"] + 1e-6), -10, 10)


def logprob(mean, log_std, a):
    z = (a - mean) / jnp.exp(log_std)
    lp = -0.5 * z ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)
    return jnp.sum(jnp.where(VALID, lp, 0.0), axis=(1, 2))


# ---- rollout
def rollout(params, nm, states, key, gdata):
    def body(carry, _):
        states, key, mom = carry
        key, ka = jax.random.split(key)
        X = gather([s[2] for s in states])
        Xn = normalize(X, nm)
        mean = pi_net.apply(params["pi"], Xn, MASK, DIST)
        a = mean + jnp.exp(params["log_std"]) * jax.random.normal(ka, mean.shape)
        lp = logprob(mean, params["log_std"], a)
        val = v_net.apply(params["v"], Xn, MASK, DIST)
        new, outs, i0 = [], [], 0
        for g, gd, (d, info, _) in zip(groups, gdata, states):
            n = g.V * n_env
            ag = a[i0:i0 + n, :g.J].reshape(g.V, n_env, g.J, 3)
            d, info, obs, tobs, r, done, fell, met = g.step(d, info, ag, gd)
            new.append((d, info, obs)); outs.append((tobs, r, done, fell, met["err"])); i0 += n
        T = normalize(gather([o[0] for o in outs]), nm)
        v_next = v_net.apply(params["v"], T, MASK, DIST)
        cat = lambda k: jnp.concatenate([o[k].reshape(-1) for o in outs])
        w = MASK[..., None].astype(jnp.float32)
        mom = (mom[0] + jnp.sum(X * w, (0, 1)), mom[1] + jnp.sum(X ** 2 * w, (0, 1)), mom[2] + jnp.sum(w))
        step = dict(x=Xn, a=a, lp=lp, v=val, v_next=v_next, r=cat(1), done=cat(2), fell=cat(3), err=cat(4))
        return (new, key, mom), step
    mom0 = (jnp.zeros(TOKEN_DIM), jnp.zeros(TOKEN_DIM), jnp.array(0.0))
    (states, key, mom), traj = jax.lax.scan(body, (states, key, mom0), None, length=args.unroll)
    return states, key, mom, traj


def gae(traj):
    def body(adv, t):
        delta = t["r"] + args.gamma * (1 - t["fell"]) * t["v_next"] - t["v"]
        adv = delta + args.gamma * args.lam * (1 - t["done"]) * adv
        return adv, adv
    _, adv = jax.lax.scan(body, jnp.zeros(N), traj, reverse=True)
    return adv, adv + traj["v"]


def loss_fn(params, b):
    mean = pi_net.apply(params["pi"], b["x"], b["mask"], b["dist"])
    z = (b["a"] - mean) / jnp.exp(params["log_std"])
    lp = jnp.sum(jnp.where(b["valid"], -0.5 * z ** 2 - params["log_std"] - 0.5 * jnp.log(2 * jnp.pi), 0.0), (1, 2))
    ratio = jnp.exp(lp - b["lp"])
    adv = b["adv"]
    pg = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - args.clip, 1 + args.clip) * adv))
    v = v_net.apply(params["v"], b["x"], b["mask"], b["dist"])
    vl = 0.5 * jnp.mean((v - b["ret"]) ** 2)
    return pg + 0.5 * vl, (pg, vl, jnp.mean(jnp.abs(ratio - 1)))


@jax.jit
def iteration(params, opt_state, nm, states, key, gdata):
    states, key, mom, traj = rollout(params, nm, states, key, gdata)
    adv, ret = gae(traj)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    T = args.unroll
    flat = dict(x=traj["x"].reshape(T * N, Jmax, -1), a=traj["a"].reshape(T * N, Jmax, 3), lp=traj["lp"].reshape(-1),
                adv=adv.reshape(-1), ret=ret.reshape(-1))
    mb = (T * N) // args.minibatches

    def epoch(c, k):
        params, opt_state = c
        perm = jax.random.permutation(k, T * N)[: mb * args.minibatches].reshape(args.minibatches, mb)

        def mstep(c, idx):
            params, opt_state = c
            batch = jax.tree.map(lambda x: x[idx], flat)
            e = idx % N                                   # which env each sample came from (row = t * N + env)
            batch.update(mask=MASK[e], dist=DIST[e], valid=VALID[e])
            (l, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
            upd, opt_state = opt.update(grads, opt_state, params)
            return (optax.apply_updates(params, upd), opt_state), aux
        return jax.lax.scan(mstep, (params, opt_state), perm)
    key, ke = jax.random.split(key)
    (params, opt_state), aux = jax.lax.scan(epoch, (params, opt_state), jax.random.split(ke, args.epochs))
    # update observation statistics
    s, ss, c = mom
    bm, bv = s / c, ss / c - (s / c) ** 2
    tot = nm["count"] + c
    delta = bm - nm["mean"]
    nm = dict(mean=nm["mean"] + delta * c / tot,
              var=(nm["var"] * nm["count"] + bv * c + delta ** 2 * nm["count"] * c / tot) / tot, count=tot)
    # per-body stats
    per = lambda x: x.reshape(T, N).sum(0).reshape(-1, n_env).sum(1)          # (V_total,)
    stats = dict(r=per(traj["r"]) / (T * n_env), done=per(traj["done"]), fell=per(traj["fell"]),
                 err=per(traj["err"]) / (T * n_env))
    return params, opt_state, nm, states, key, stats, jax.tree.map(jnp.mean, aux)


def save(tag):
    blob = dict(params=jax.device_get(params), norm=jax.device_get(norm), config=vars(args), token_dim=TOKEN_DIM,
                bodies=body_names, step=int(steps_done))
    for nmf in (f"params_{tag}.pkl", "params_latest.pkl"):
        pickle.dump(blob, open(os.path.join(out, nmf), "wb"))


GDATA = [g.data() for g in groups]          # passed as arguments, not baked into the compiled program
key, kr = jax.random.split(key)
states = []
for g in groups:
    kr, k = jax.random.split(kr)
    d, info, obs = jax.jit(g.reset, static_argnums=1)(k, n_env, g.data())
    states.append((d, info, obs))
iters = max(1, int(args.steps // (args.unroll * N)))
print(f"{iters} iterations of {args.unroll * N:,} steps; compiling (several minutes on a GPU) ...", flush=True)
log = open(os.path.join(out, "progress.csv"), "w", newline="")
w = csv.writer(log)
w.writerow(["iter", "steps", "minutes", "steps_per_s", "reward", "fall_rate", "err"] +
           [f"{b}_{k}" for b in body_names for k in ("fall_rate", "err")])
t0 = time.time()
steps_done = 0
acc = None
for it in range(1, iters + 1):
    params, opt_state, norm, states, key, stats, aux = iteration(params, opt_state, norm, states, key, GDATA)
    steps_done += args.unroll * N
    st = jax.device_get(stats)
    acc = st if acc is None else {k: acc[k] + st[k] for k in st}
    if it % args.log_every == 0 or it == iters:
        k_ = args.log_every if it % args.log_every == 0 else (it % args.log_every)
        fr = acc["fell"] / np.maximum(acc["done"], 1)
        err = acc["err"] / k_
        rew = acc["r"] / k_
        el = time.time() - t0
        w.writerow([it, steps_done, round(el / 60, 1), int(steps_done / el), round(float(rew.mean()), 3),
                    round(float(fr.mean()), 3), round(float(err.mean()), 4)] +
                   [x for b in range(V_total) for x in (round(float(fr[b]), 3), round(float(err[b]), 4))])
        log.flush()
        worst = np.argsort(-fr)[:3]
        print(f"it {it}/{iters} | {steps_done / 1e6:.1f}M steps | {el / 60:.1f} min | {steps_done / el:,.0f} steps/s | "
              f"reward {rew.mean():.3f} | falls/episode {fr.mean():.3f} | err {err.mean():.3f} size | "
              f"worst: " + ", ".join(f"{body_names[b]} {fr[b]:.2f}" for b in worst) +
              f" | ratio dev {float(aux[2]):.3f}", flush=True)
        acc = None
    if it % args.save_every == 0 or it == iters:
        save(f"{steps_done:012d}")
print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)

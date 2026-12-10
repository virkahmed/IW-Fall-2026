"""Motion tracking for many bodies with ONE policy: per-joint token observations.

Every body (any skeleton built by build_skeleton.py / make_bodies.py) is described to the policy as
a set of joint tokens. Each token holds
  - that joint's state     (position and orientation relative to the root, its 3 hinge angles and speeds)
  - its tracking targets   (reference position and angle errors 1, 2, 4 and 8 frames ahead)
  - the whole body's state (root height, tilt, velocity, root targets), repeated on every token
  - what the joint IS      (rest position, bone vector, depth in the tree, number of children,
                            foot or not, its share of the mass, its motor strength, the body's size)
and the policy also gets the tree distance between every pair of joints (as attention bias).
Nothing in the policy is specific to one skeleton, so the same weights can drive any of them.

Bodies with the same joint structure (proportion variants of one skeleton) form a Group and are
simulated in one batch: their MJX models are stacked along a variant axis. Different structures
(humanoid, quadruped) are separate Groups stepped side by side. Lengths are divided by body size
everywhere, so one set of settings fits a 0.4 m quadruped and a 1.7 m humanoid.
"""
import json, os
import numpy as np
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from tracking_env import quat_to_mat, heading_mat, FUTURE, N_SUBSTEPS

HERE = os.path.dirname(os.path.abspath(__file__))
NBUCKET = 8          # tree distances 0..7, 8 = padding
GLOBAL_DIM = 13 + 10 * len(FUTURE)
MORPH_DIM = 14
TOKEN_DIM = 3 + 6 + 3 + 3 + 6 * len(FUTURE) + GLOBAL_DIM + MORPH_DIM
TERM_DIST, ACTION_SCALE = 0.5, 0.5


def to_h(H, v):
    return v @ H


# ------------------------------------------------------------------ static description of one body
class Body:
    """Everything fixed about one body folder: model, references, token layout, morphology features."""
    def __init__(self, folder, split="train"):
        self.folder = folder if os.path.isabs(folder) else os.path.join(HERE, folder)
        self.name = os.path.basename(self.folder.rstrip("/"))
        m = mujoco.MjModel.from_xml_path(os.path.join(self.folder, "body.xml"))
        R = np.load(os.path.join(self.folder, "refs.npz"), allow_pickle=True)
        self.m, self.size = m, float(R["size"])
        self.body_ids = np.asarray(R["body_ids"])
        J = self.J = len(self.body_ids)
        assert all(m.actuator_trnid[i, 0] == i + 1 for i in range(m.nu)), "motor order must follow joint order"
        # token j's three hinges (x, y, z) -> motor index (or -1 for the root)
        act = -np.ones((J, 3), dtype=np.int32)
        for j, b in enumerate(self.body_ids):
            for k, ax in enumerate("xyz"):
                nm = f"{m.body(b).name}_{ax}"
                aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
                act[j, k] = aid
        self.act = act
        self.valid = act >= 0
        # tree structure in skeleton order
        bid2j = {int(b): j for j, b in enumerate(self.body_ids)}
        parents = np.array([bid2j.get(int(m.body_parentid[b]), -1) for b in self.body_ids])
        self.parents = parents
        adj = [[] for _ in range(J)]
        for j, p in enumerate(parents):
            if p >= 0:
                adj[j].append(p); adj[p].append(j)
        dist = np.full((J, J), NBUCKET - 1, dtype=np.int32)
        for s in range(J):
            seen, frontier, dd = {s}, [s], 0
            while frontier:
                for u in frontier:
                    dist[s, u] = min(dd, NBUCKET - 1)
                nxt = [v for u in frontier for v in adj[u] if v not in seen]
                seen.update(nxt); frontier = nxt; dd += 1
        self.dist = dist
        # morphology features
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        tpos = d.xpos[self.body_ids]
        root = int(np.where(parents < 0)[0][0])
        depth = np.zeros(J)
        for j in range(J):
            k, n = j, 0
            while parents[k] >= 0:
                k, n = parents[k], n + 1
            depth[j] = n
        nchild = np.array([np.sum(parents == j) for j in range(J)])
        feet = set(str(f) for f in R["feet"])
        is_foot = np.array([m.body(b).name in feet for b in self.body_ids], float)
        mass = m.body_mass[self.body_ids]
        M = mass.sum()
        tau = np.array([m.actuator_forcerange[act[j, 0], 1] if act[j, 0] >= 0 else 0.0 for j in range(J)])
        bone = np.array([tpos[j] - tpos[parents[j]] if parents[j] >= 0 else np.zeros(3) for j in range(J)])
        s = self.size
        self.morph = np.concatenate([
            (tpos - tpos[root]) / s, bone / s, depth[:, None] / 10, nchild[:, None] / 4, is_foot[:, None],
            (parents < 0)[:, None].astype(float), mass[:, None] / M * 10,
            tau[:, None] / (M * 9.81 * s), np.full((J, 1), np.log(s)), np.full((J, 1), J / 30.0)], -1).astype(np.float32)
        assert self.morph.shape[1] == MORPH_DIM
        # references
        self.qpos, self.qvel, self.body_pos = R["qpos"], R["qvel"], R["body_pos"]
        self.starts, self.lengths = np.asarray(R["starts"]), np.asarray(R["lengths"])
        self.names = [str(n) for n in R["names"]]
        test = np.asarray(R["test"])
        sel = ~test if split == "train" else test if split == "test" else np.ones_like(test)
        if not sel.any():
            sel = np.ones_like(test)
        self.clips = np.where(sel)[0]

    def static(self):
        return dict(size=np.float32(self.size), morph=self.morph, act=self.act, valid=self.valid)


def structure_key(m):
    return (m.nq, m.nv, m.nu, m.nbody, m.ngeom, tuple(m.body_parentid), tuple(m.jnt_type), tuple(m.geom_type),
            tuple(np.round(m.jnt_axis.ravel(), 3)))


# ------------------------------------------------------------------ token observation (shared with eval)
def token_obs(qpos, qvel, xpos, xmat, rq, rp, st):
    """qpos (nq,), qvel (nv,), xpos (J,3), xmat (J,3,3) in skeleton order; rq (K,nq), rp (K,J,3) future
    references; st: dict(size, morph (J,M), act (J,3), valid (J,3)). Returns (J, TOKEN_DIM)."""
    s = 1.0 / st["size"]
    J = xpos.shape[0]
    root_p, root_q = qpos[:3], qpos[3:7]
    H = heading_mat(root_q)
    Rr = quat_to_mat(root_q)
    a = jnp.maximum(st["act"], 0)
    valid = st["valid"]
    pos = to_h(H, xpos - root_p) * s
    ori = jnp.einsum("ba,jbc->jac", H, xmat)[:, :, :2].reshape(J, 6)
    ang = jnp.where(valid, qpos[7 + a], 0.0)
    vel = jnp.where(valid, qvel[6 + a], 0.0) * 0.1
    tg, gl = [], [qpos[2:3] * s, (H.T @ Rr)[:, :2].reshape(-1), to_h(H, qvel[:3]) * s, to_h(H, Rr @ qvel[3:6])]
    for k in range(rq.shape[0]):
        tg += [to_h(H, rp[k] - xpos) * s, jnp.where(valid, rq[k, 7 + a] - qpos[7 + a], 0.0)]
        gl += [rq[k, 2:3] * s, to_h(H, rq[k, :3] - root_p) * s, (H.T @ quat_to_mat(rq[k, 3:7]))[:, :2].reshape(-1)]
    g = jnp.broadcast_to(jnp.concatenate(gl), (J, GLOBAL_DIM))
    return jnp.concatenate([pos, ori, ang, vel] + tg + [g, st["morph"]], -1)


def tokens_to_ctrl(tok_action, st, nu):
    """(J,3) actions -> (nu,) motor vector (root token's actions are dropped)."""
    idx = jnp.where(st["valid"], st["act"], nu).reshape(-1)
    return jnp.zeros(nu).at[idx].set(tok_action.reshape(-1), mode="drop")


# ------------------------------------------------------------------ a group of same-structure bodies
class Group:
    def __init__(self, bodies, impl="jax", push_prob=1 / 90.0):
        self.bodies = bodies
        key0 = structure_key(bodies[0].m)
        for b in bodies[1:]:
            assert structure_key(b.m) == key0, f"{b.name} has a different joint structure from {bodies[0].name}"
        self.V, self.J, self.nu = len(bodies), bodies[0].J, bodies[0].m.nu
        self.push_prob = push_prob
        models = [mjx.put_model(b.m, impl=impl) for b in bodies]
        leaves0, tdef = jax.tree_util.tree_flatten(models[0])
        lv = [jax.tree_util.tree_flatten(mm)[0] for mm in models]
        new, axes = [], []
        for i, l0 in enumerate(leaves0):
            same = all(np.array_equal(np.asarray(l[i]), np.asarray(l0)) for l in lv[1:])
            if same:
                new.append(l0); axes.append(None)
            else:
                new.append(jnp.stack([jnp.asarray(l[i]) for l in lv])); axes.append(0)
        self.model = jax.tree_util.tree_unflatten(tdef, new)
        self.model_axes = jax.tree_util.tree_unflatten(tdef, axes)
        self.mj_model0 = bodies[0].m
        # references of all variants, concatenated; clip tables per variant
        offs, q, v, p = [], [], [], []
        o = 0
        for b in bodies:
            offs.append(o); q.append(b.qpos); v.append(b.qvel); p.append(b.body_pos); o += len(b.qpos)
        self.refs = dict(qpos=jnp.asarray(np.concatenate(q)), qvel=jnp.asarray(np.concatenate(v)),
                         body_pos=jnp.asarray(np.concatenate(p)))
        C = max(len(b.clips) for b in bodies)
        starts = np.zeros((self.V, C), np.int32)
        lens = np.ones((self.V, C), np.int32) * 2
        cnt = np.zeros(self.V, np.int32)
        for i, b in enumerate(bodies):
            n = len(b.clips)
            starts[i, :n] = b.starts[b.clips] + offs[i]
            lens[i, :n] = b.lengths[b.clips]
            cnt[i] = n
        st = [b.static() for b in bodies]
        self.vs = dict(starts=jnp.asarray(starts), lens=jnp.asarray(lens), cnt=jnp.asarray(cnt),
                       size=jnp.asarray(np.array([s["size"] for s in st])),
                       morph=jnp.asarray(np.stack([s["morph"] for s in st])),
                       act=jnp.asarray(np.stack([s["act"] for s in st])),
                       valid=jnp.asarray(np.stack([s["valid"] for s in st])),
                       body_ids=jnp.asarray(np.stack([b.body_ids for b in bodies])))
        self.dist = bodies[0].dist

    # ---- single env (one variant's model and constants)
    def _obs(self, d, info, vs, refs):
        f = jnp.minimum(info["frame"] + jnp.asarray(FUTURE), info["length"] - 1)
        idx = info["start"] + f
        bid = vs["body_ids"]
        return token_obs(d.qpos, d.qvel, d.xpos[bid], d.xmat[bid], refs["qpos"][idx], refs["body_pos"][idx], vs)

    def _init(self, m, vs, refs, key):
        k1, k2, k3 = jax.random.split(key, 3)
        c = jax.random.randint(k1, (), 0, vs["cnt"])
        start, length = vs["starts"][c], vs["lens"][c]
        frame = jax.random.randint(k2, (), 0, jnp.maximum(length - 2, 1))
        g = start + frame
        qpos = refs["qpos"][g].at[2].add(0.01 * vs["size"])
        qvel = refs["qvel"][g] + 0.05 * jax.random.normal(k3, refs["qvel"][g].shape)
        d = mjx.make_data(self.mj_model0, impl="jax").replace(qpos=qpos, qvel=qvel, ctrl=refs["qpos"][g, 7:])
        d = mjx.forward(m, d)
        return d, dict(start=start, length=length, frame=frame.astype(jnp.int32))

    def _reset1(self, m, vs, refs, key):
        k, key = jax.random.split(key)
        d, info = self._init(m, vs, refs, k)
        info["rng"] = key
        return d, info, self._obs(d, info, vs, refs)

    def _step1(self, m, vs, refs, d, info, action):
        rng, k_push, k_dir, k_reset = jax.random.split(info["rng"], 4)
        s = vs["size"]
        g_next = info["start"] + info["frame"] + 1
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        target = refs["qpos"][g_next, 7:] + ACTION_SCALE * tokens_to_ctrl(jnp.clip(action, -1, 1), vs, self.nu)
        d = d.replace(ctrl=jnp.clip(target, lo, hi))
        push = jax.random.uniform(k_push) < self.push_prob
        dv = 0.5 * jnp.sqrt(s) * jax.random.normal(k_dir, (2,))
        d = d.replace(qvel=d.qvel.at[:2].add(jnp.where(push, dv, 0.0)))
        d = jax.lax.fori_loop(0, N_SUBSTEPS, lambda _, dd: mjx.step(m, dd), d)
        rq, rv, rp = refs["qpos"][g_next], refs["qvel"][g_next], refs["body_pos"][g_next]
        xpos = d.xpos[vs["body_ids"]]
        err = jnp.linalg.norm(xpos - rp, axis=-1)
        r_pos = jnp.exp(-40.0 * jnp.mean((err / s) ** 2))
        r_rot = jnp.exp(-2.0 * jnp.mean((d.qpos[7:] - rq[7:]) ** 2))
        r_vel = jnp.exp(-0.05 * jnp.mean((d.qvel[6:] - rv[6:]) ** 2))
        r_root = jnp.exp(-2.0 * jnp.sum(((d.qvel[:3] - rv[:3]) / s) ** 2) - 0.5 * jnp.sum((d.qvel[3:6] - rv[3:6]) ** 2))
        reward = 0.5 * r_pos + 0.2 * r_rot + 0.1 * r_vel + 0.2 * r_root
        frame = info["frame"] + 1
        bad = jnp.any(jnp.isnan(d.qpos))
        fell = (jnp.max(err) > TERM_DIST * s) | bad
        reward = jnp.where(jnp.isnan(reward) | bad, 0.0, reward)
        done = fell | (frame >= info["length"] - 1)
        info_t = dict(info, frame=frame.astype(jnp.int32))
        term_obs = self._obs(d, info_t, vs, refs)
        term_obs = jnp.where(bad, 0.0, term_obs)
        d0, i0 = self._init(m, vs, refs, k_reset)
        d = jax.tree.map(lambda a, b: jnp.where(done, a, b), d0, d)
        info = dict(start=jnp.where(done, i0["start"], info["start"]), length=jnp.where(done, i0["length"], info["length"]),
                    frame=jnp.where(done, i0["frame"], frame).astype(jnp.int32), rng=rng)
        obs = self._obs(d, info, vs, refs)
        metrics = dict(err=jnp.mean(err) / s, fell=fell.astype(jnp.float32), done=done.astype(jnp.float32))
        return d, info, obs, term_obs, reward, done.astype(jnp.float32), fell.astype(jnp.float32), metrics

    # ---- batched: (V variants) x (n envs each)
    # data=(vs, refs) can be passed in as jit ARGUMENTS: the references are hundreds of MB, and closing
    # over them makes XLA embed them as constants (very slow compile)
    def data(self):
        return (self.vs, self.refs)

    def reset(self, key, n, data=None):
        vs, refs = data if data is not None else self.data()
        keys = jax.random.split(key, self.V * n).reshape(self.V, n, -1)
        f = jax.vmap(jax.vmap(self._reset1, in_axes=(None, None, None, 0)), in_axes=(self.model_axes, 0, None, 0))
        return f(self.model, vs, refs, keys)

    def step(self, d, info, action, data=None):
        vs, refs = data if data is not None else self.data()
        f = jax.vmap(jax.vmap(self._step1, in_axes=(None, None, None, 0, 0, 0)),
                     in_axes=(self.model_axes, 0, None, 0, 0, 0))
        return f(self.model, vs, refs, d, info, action)


def load_groups(folders, split="train", impl="jax"):
    """Body folders -> Groups by joint structure (order of first appearance)."""
    groups, keys = [], []
    for f in folders:
        b = Body(f, split)
        k = structure_key(b.m)
        if k in keys:
            groups[keys.index(k)].append(b)
        else:
            keys.append(k); groups.append([b])
    return [Group(g, impl=impl) for g in groups]

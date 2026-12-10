"""Motion-tracking environment (DeepMimic / PHC style) for the Mixamo humanoid, in MuJoCo MJX.

Each episode: pick a random training clip and a random start frame, put the character in exactly
the reference pose and velocity there ("reference state initialization"), then at 30 Hz the policy
sees its own state plus the next reference frames and outputs PD targets for all 63 hinges.
The episode ends when the clip ends (truncation) or the character drifts > `term_dist` from the
reference (termination, i.e. it fell or lost the motion).

The observation function `compute_obs` is shared with eval.py, which runs the same policy in plain
CPU MuJoCo (a different simulator implementation) as a sim-to-sim test.
"""
import os
import jax
import jax.numpy as jnp
import numpy as np
import mujoco
from mujoco import mjx
from brax.envs.base import Env, State

# Compatibility: brax 0.14's PPO still calls jax.device_put_replicated, which newer JAX removed.
try:
    jax.device_put_replicated
except AttributeError:
    def _device_put_replicated(x, devices):
        return jax.tree.map(lambda a: jax.device_put(jnp.stack([jnp.asarray(a)] * len(devices))), x)
    jax.device_put_replicated = _device_put_replicated

HERE = os.path.dirname(os.path.abspath(__file__))
FUTURE = (1, 2, 4, 8)           # reference frames the policy sees ahead (at 30 fps)
N_SUBSTEPS = 8                   # 240 Hz physics / 30 Hz control


# ------------------------------------------------------------------ math (jnp, batched over leading dims)
def quat_to_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack([
        jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def heading_mat(root_quat):
    """Rotation about world z that matches the root's yaw (from its local x axis)."""
    R = quat_to_mat(root_quat)
    yaw = jnp.arctan2(R[..., 1, 0], R[..., 0, 0])
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    z, o = jnp.zeros_like(c), jnp.ones_like(c)
    return jnp.stack([jnp.stack([c, -s, z], -1), jnp.stack([s, c, z], -1), jnp.stack([z, z, o], -1)], -2)


def to_heading(H, v):
    """World vectors v (..., 3) into the heading frame H (3, 3)."""
    return v @ H


# ------------------------------------------------------------------ reference motion
class RefMotion:
    """All clips concatenated; index = clip start + frame."""
    def __init__(self, path, split="train", max_plaus=0.1):
        R = np.load(path, allow_pickle=True)
        self.qpos, self.qvel, self.body_pos = (jnp.asarray(R[k]) for k in ("qpos", "qvel", "body_pos"))
        self.body_ids = np.asarray(R["body_ids"])
        self.names = list(R["names"])
        starts, lengths = np.asarray(R["starts"]), np.asarray(R["lengths"])
        ok = np.asarray(R["plaus"]) < max_plaus
        test = np.asarray(R["test"])
        sel = ok & (~test if split == "train" else test) if split in ("train", "test") else ok
        if not sel.any():          # tiny datasets may have no held-out clips: fall back to all of them
            print(f"[RefMotion] no '{split}' clips in {os.path.basename(path)}; using all {int(ok.sum())} clips")
            sel = ok
        self.clip_ids = np.where(sel)[0]
        # body size relative to the Mixamo humanoid (1.0): lengths in rewards, observations and
        # the fall threshold are divided by it, so one set of settings fits bodies of any size
        self.size = float(R["size"]) if "size" in R.files else 1.0
        self.starts_all, self.lengths_all = starts, lengths
        self.starts = jnp.asarray(starts[self.clip_ids])
        self.lengths = jnp.asarray(lengths[self.clip_ids])
        # sample clips in proportion to their length (= uniform over frames)
        self.p = jnp.asarray(lengths[self.clip_ids] / lengths[self.clip_ids].sum())

    def future_idx(self, start, length, frame):
        """Global indices of the FUTURE reference frames, clamped to the clip end."""
        f = jnp.minimum(frame + jnp.asarray(FUTURE), length - 1)
        return start + f


# ------------------------------------------------------------------ observation (shared with eval)
def compute_obs(qpos, qvel, xpos, ref_qpos, ref_body_pos, size=1.0):
    """qpos (nq,), qvel (nv,), xpos (J, 3) body positions in skeleton-joint order,
    ref_qpos (K, nq), ref_body_pos (K, J, 3) for the K future reference frames.
    Lengths are divided by `size` (body size relative to the Mixamo humanoid)."""
    s = 1.0 / size
    root_p, root_q = qpos[:3], qpos[3:7]
    H = heading_mat(root_q)
    Rr = quat_to_mat(root_q)
    root_rot6 = (H.T @ Rr)[:, :2].reshape(-1)
    lin = to_heading(H, qvel[:3]) * s
    ang = Rr @ qvel[3:6]                       # free-joint angular velocity is in the local frame
    ang = to_heading(H, ang)
    body_local = to_heading(H, xpos - root_p).reshape(-1) * s
    own = [qpos[2:3] * s, root_rot6, lin, ang, qpos[7:], 0.1 * qvel[6:], body_local]

    ref = []
    for k in range(ref_qpos.shape[0]):
        rq = ref_qpos[k]
        Rref = quat_to_mat(rq[3:7])
        ref += [
            rq[2:3] * s,                                           # ref root height
            (H.T @ Rref)[:, :2].reshape(-1),                        # ref root orientation (heading frame)
            to_heading(H, rq[:3] - root_p) * s,                     # ref root offset
            rq[7:] - qpos[7:],                                      # joint angle error
            to_heading(H, ref_body_pos[k] - xpos).reshape(-1) * s,  # body position error
        ]
    return jnp.concatenate(own + ref)


# ------------------------------------------------------------------ environment
class TrackingEnv(Env):
    def __init__(self, refs_path=None,
                 xml_path=os.path.join(HERE, "data", "humanoid.xml"), body=None, split="train",
                 residual=True, action_scale=0.5, term_dist=0.5, push_prob=1 / 90.0,
                 push_vel=0.5, impl="jax", max_plaus=0.1, fall_penalty=0.0):
        if body:      # a folder from build_skeleton.py: <body>/body.xml + <body>/refs.npz
            body = body if os.path.isabs(body) else os.path.join(HERE, body)
            xml_path = os.path.join(body, "body.xml")
            refs_path = refs_path or os.path.join(body, "refs.npz")
        refs_path = refs_path or os.path.join(HERE, "data", "refs.npz")
        self.mj_model = mujoco.MjModel.from_xml_path(xml_path)
        self.mjx_model = mjx.put_model(self.mj_model, impl=impl)
        self.impl = impl
        self.ref = RefMotion(refs_path, split, max_plaus)
        self.body_ids = jnp.asarray(self.ref.body_ids)
        self.size = self.ref.size
        self.residual, self.action_scale, self.term_dist = residual, action_scale, term_dist * self.size
        self.push_prob, self.push_vel = push_prob, push_vel * self.size ** 0.5
        self.fall_penalty = fall_penalty
        self.max_clip_len = int(np.max(np.asarray(self.ref.lengths)))
        m = self.mj_model
        self.lo = jnp.asarray(m.actuator_ctrlrange[:, 0])
        self.hi = jnp.asarray(m.actuator_ctrlrange[:, 1])
        self.mid, self.half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        self._nu = m.nu
        self._obs_size = int(self._obs(self._dummy_data()).shape[0])

    # --- brax API
    @property
    def observation_size(self):
        return self._obs_size

    @property
    def action_size(self):
        return self._nu

    @property
    def backend(self):
        return "mjx"

    def _dummy_data(self):
        d = mjx.make_data(self.mj_model, impl=self.impl)
        info = dict(start=self.ref.starts[0], length=self.ref.lengths[0], frame=jnp.int32(0))
        return d, info

    def _obs(self, d_info):
        d, info = d_info
        idx = self.ref.future_idx(info["start"], info["length"], info["frame"])
        return compute_obs(d.qpos, d.qvel, d.xpos[self.body_ids], self.ref.qpos[idx], self.ref.body_pos[idx], self.size)

    def _init(self, rng):
        """Random clip + frame, character placed in the reference state."""
        k1, k2, k3 = jax.random.split(rng, 3)
        c = jax.random.choice(k1, self.ref.starts.shape[0], p=self.ref.p)
        start, length = self.ref.starts[c], self.ref.lengths[c]
        frame = jax.random.randint(k2, (), 0, jnp.maximum(length - 2, 1))
        g = start + frame
        qpos = self.ref.qpos[g].at[2].add(0.01 * self.size)       # tiny lift so feet don't start in the floor
        qvel = self.ref.qvel[g] + 0.05 * jax.random.normal(k3, (self.mj_model.nv,))
        d = mjx.make_data(self.mj_model, impl=self.impl).replace(qpos=qpos, qvel=qvel, ctrl=self.ref.qpos[g, 7:])
        d = mjx.forward(self.mjx_model, d)
        info = dict(start=start, length=length, frame=frame.astype(jnp.int32))
        return d, info

    def reset(self, rng):
        rng, k = jax.random.split(rng)
        d, info = self._init(k)
        info.update(rng=rng, truncation=jnp.float32(0), time_out=jnp.float32(0), steps=jnp.int32(0))
        metrics = dict(body_err=jnp.float32(0), r_pos=jnp.float32(0), r_rot=jnp.float32(0),
                       r_vel=jnp.float32(0), r_root=jnp.float32(0), fell=jnp.float32(0))
        # per-episode running sums, the bookkeeping brax's PPO logger expects
        info["episode_metrics"] = dict(sum_reward=jnp.float32(0), length=jnp.float32(0),
                                       **{k: jnp.float32(0) for k in metrics})
        info["episode_done"] = jnp.float32(0)
        return State(d, self._obs((d, info)), jnp.float32(0), jnp.float32(0), metrics, info)

    def step(self, state, action):
        d, info = state.pipeline_state, state.info
        rng, k_push, k_dir, k_reset = jax.random.split(info["rng"], 4)
        g_next = info["start"] + info["frame"] + 1

        # --- action -> PD targets
        if self.residual:
            target = self.ref.qpos[g_next, 7:] + self.action_scale * action
        else:
            target = self.mid + self.half * action
        d = d.replace(ctrl=jnp.clip(target, self.lo, self.hi))

        # --- random pushes (robustness)
        push = jax.random.uniform(k_push) < self.push_prob
        dv = self.push_vel * jax.random.normal(k_dir, (2,))
        d = d.replace(qvel=d.qvel.at[:2].add(jnp.where(push, dv, 0.0)))

        def body(_, dd):
            return mjx.step(self.mjx_model, dd)
        d = jax.lax.fori_loop(0, N_SUBSTEPS, body, d)

        # --- reward against reference frame t+1
        rq, rv, rp = self.ref.qpos[g_next], self.ref.qvel[g_next], self.ref.body_pos[g_next]
        xpos = d.xpos[self.body_ids]
        body_err = jnp.linalg.norm(xpos - rp, axis=-1)
        r_pos = jnp.exp(-40.0 * jnp.mean((body_err / self.size) ** 2))
        r_rot = jnp.exp(-2.0 * jnp.mean((d.qpos[7:] - rq[7:]) ** 2))
        r_vel = jnp.exp(-0.05 * jnp.mean((d.qvel[6:] - rv[6:]) ** 2))
        r_root = jnp.exp(-2.0 * jnp.sum(((d.qvel[:3] - rv[:3]) / self.size) ** 2) - 0.5 * jnp.sum((d.qvel[3:6] - rv[3:6]) ** 2))
        reward = 0.5 * r_pos + 0.2 * r_rot + 0.1 * r_vel + 0.2 * r_root

        frame = info["frame"] + 1
        fell = (jnp.max(body_err) > self.term_dist) | jnp.any(jnp.isnan(d.qpos))
        clip_end = frame >= info["length"] - 1
        done = fell | clip_end
        reward = jnp.where(jnp.isnan(reward), 0.0, reward) - self.fall_penalty * fell

        metrics = dict(body_err=jnp.mean(body_err), r_pos=r_pos, r_rot=r_rot, r_vel=r_vel,
                       r_root=r_root, fell=fell.astype(jnp.float32))

        # --- auto-reset inside the env (new random clip/frame), so every episode restarts somewhere new
        d_new, info_new = self._init(k_reset)
        sel = lambda a, b: jnp.where(done, a, b)
        d_out = jax.tree.map(sel, d_new, d)
        info_out = dict(info)
        info_out.update(start=sel(info_new["start"], info["start"]),
                        length=sel(info_new["length"], info["length"]),
                        frame=sel(info_new["frame"], frame).astype(jnp.int32),
                        rng=rng,
                        truncation=(clip_end & ~fell).astype(jnp.float32),
                        steps=jnp.where(info["episode_done"] > 0, 1, info["steps"] + 1).astype(jnp.int32),
                        time_out=(clip_end & ~fell).astype(jnp.float32))
        keep = 1.0 - info["episode_done"]
        em = {k: v * keep for k, v in info["episode_metrics"].items()}
        em["sum_reward"] += reward
        em["length"] += 1.0
        for k, v in metrics.items():
            em[k] += v
        info_out["episode_metrics"] = em
        info_out["episode_done"] = done.astype(jnp.float32)
        obs = self._obs((d_out, info_out))
        return state.replace(pipeline_state=d_out, obs=obs, reward=reward,
                             done=done.astype(jnp.float32), metrics=metrics, info=info_out)

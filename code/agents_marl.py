"""Controllers and Multi-Agent Reinforcement Learning (MARL) algorithms in pure NumPy.

Implements:
  - Non-ML baselines: RF-only, VLC-only, Random, RSSI-Hyst+FAO56, LAI-Rule+FAO56
  - Learned MARL: IQL, VDN, CommNet, MAPPO, and AgriIMS (QMIX with monotonic mixer)
  - Exact inference parameter / FLOPs / CPU latency profiling helper
"""
from __future__ import annotations

import math
import time
import numpy as np

from agriims_env import ACTION_DIMS, AgriIMSEnv, PAR_MIN, SNR_TH_DB, target_moisture_for_bbch


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -20.0, 20.0))
    return e / np.sum(e, axis=-1, keepdims=True)


class LinearAdam:
    def __init__(self, shape: tuple[int, ...], lr: float = 5e-4) -> None:
        self.lr = lr
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray) -> None:
        self.t += 1
        g = np.clip(grad, -5.0, 5.0)
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * (g * g)
        m_hat = self.m / (1.0 - 0.9 ** self.t)
        v_hat = self.v / (1.0 - 0.999 ** self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


class AgentQNet:
    """2-hidden-layer MLP Q-network (15 -> h -> h -> n_actions) with Adam."""

    def __init__(self, in_dim: int, n_actions: int, hidden: int = 64, lr: float = 5e-4, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(0)
        self.w1 = rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, hidden))
        self.b1 = np.zeros(hidden, dtype=np.float64)
        self.w2 = rng.normal(0.0, math.sqrt(2.0 / hidden), size=(hidden, hidden))
        self.b2 = np.zeros(hidden, dtype=np.float64)
        self.w3 = rng.normal(0.0, math.sqrt(1.0 / hidden), size=(hidden, n_actions))
        self.b3 = np.zeros(n_actions, dtype=np.float64)
        self.opts = [
            LinearAdam(self.w1.shape, lr), LinearAdam(self.b1.shape, lr),
            LinearAdam(self.w2.shape, lr), LinearAdam(self.b2.shape, lr),
            LinearAdam(self.w3.shape, lr), LinearAdam(self.b3.shape, lr),
        ]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = x @ self.w1 + self.b1
        h1 = _relu(z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = _relu(z2)
        q = h2 @ self.w3 + self.b3
        return q, (x, z1, h1, z2, h2)

    def backward(self, grad_q: np.ndarray, cache: tuple) -> None:
        x, z1, h1, z2, h2 = cache
        gw3 = h2.T @ grad_q
        gb3 = np.sum(grad_q, axis=0)
        gh2 = grad_q @ self.w3.T
        gz2 = gh2 * (z2 > 0.0)
        gw2 = h1.T @ gz2
        gb2 = np.sum(gz2, axis=0)
        gh1 = gz2 @ self.w2.T
        gz1 = gh1 * (z1 > 0.0)
        gw1 = x.T @ gz1
        gb1 = np.sum(gz1, axis=0)
        for p, g, opt in zip(
            (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3),
            (gw1, gb1, gw2, gb2, gw3, gb3),
            self.opts,
        ):
            opt.step(p, g)

    def copy_from(self, other: "AgentQNet") -> None:
        self.w1[:] = other.w1; self.b1[:] = other.b1
        self.w2[:] = other.w2; self.b2[:] = other.b2
        self.w3[:] = other.w3; self.b3[:] = other.b3

    def soft_update_from(self, other: "AgentQNet", tau: float = 0.05) -> None:
        one_m = 1.0 - tau
        self.w1[:] = one_m * self.w1 + tau * other.w1
        self.b1[:] = one_m * self.b1 + tau * other.b1
        self.w2[:] = one_m * self.w2 + tau * other.w2
        self.b2[:] = one_m * self.b2 + tau * other.b2
        self.w3[:] = one_m * self.w3 + tau * other.w3
        self.b3[:] = one_m * self.b3 + tau * other.b3

    def param_count(self) -> int:
        return sum(p.size for p in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3))

    def flops_per_forward(self) -> int:
        return 2 * (self.w1.size + self.w2.size + self.w3.size)


class QMIXMixer:
    """Monotonic hypernetwork mixer (W1 >= 0, W2 >= 0 -> dQ_tot/dQ_i >= 0)."""

    def __init__(self, state_dim: int = 15, n_agents: int = 4, mix_h: int = 16, lr: float = 1e-3, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(0)
        self.n_agents = n_agents
        self.mix_h = mix_h
        self.hw1 = rng.normal(0.0, 0.05, size=(state_dim, n_agents * mix_h))
        self.bw1 = np.full(n_agents * mix_h, 0.20, dtype=np.float64)
        self.hb1 = np.zeros(mix_h, dtype=np.float64)
        self.hw2 = rng.normal(0.0, 0.04, size=(state_dim, mix_h))
        self.bw2 = np.full(mix_h, 0.20, dtype=np.float64)
        self.hv = rng.normal(0.0, 0.05, size=(state_dim, 1))
        self.opts = [
            LinearAdam(self.hw1.shape, lr), LinearAdam(self.bw1.shape, lr),
            LinearAdam(self.hb1.shape, lr),
            LinearAdam(self.hw2.shape, lr), LinearAdam(self.bw2.shape, lr),
            LinearAdam(self.hv.shape, lr),
        ]

    def forward(self, qs: np.ndarray, states: np.ndarray) -> tuple[np.ndarray, tuple]:
        bs = qs.shape[0]
        w1_raw = states @ self.hw1 + self.bw1
        w1 = np.abs(w1_raw).reshape(bs, self.n_agents, self.mix_h)
        z1 = np.matmul(qs[:, None, :], w1).squeeze(1) + self.hb1
        h1 = np.where(z1 >= 0.0, z1, 0.2 * z1)  # LeakyReLU preserves gradients for negative Q_i
        w2_raw = states @ self.hw2 + self.bw2
        w2 = np.abs(w2_raw).reshape(bs, self.mix_h, 1)
        v_bias = states @ self.hv
        q_tot = 0.75 * np.sum(qs, axis=1) + 0.25 * (np.matmul(h1[:, None, :], w2).reshape(bs) + v_bias.squeeze(-1))
        return q_tot, (qs, states, w1_raw, w1, z1, h1, w2_raw, w2)

    def backward(self, grad_qtot: np.ndarray, cache: tuple) -> np.ndarray:
        qs, states, w1_raw, w1, z1, h1, w2_raw, w2 = cache
        bs = qs.shape[0]
        g = grad_qtot[:, None]  # (bs, 1)
        g_mix = 0.25 * g
        ghv = states.T @ g_mix
        gh1 = g_mix * w2.squeeze(-1)
        gw2 = g_mix * h1
        gw2_raw = gw2 * np.sign(w2_raw)
        gbw2 = np.sum(gw2_raw, axis=0)
        ghw2 = states.T @ gw2_raw

        elu_grad = np.where(z1 >= 0.0, 1.0, 0.2)
        gz1 = gh1 * elu_grad
        ghb1 = np.sum(gz1, axis=0)
        gqs = 0.75 * g + np.matmul(w1, gz1[:, :, None]).squeeze(-1)
        gw1 = (qs[:, :, None] * gz1[:, None, :]).reshape(bs, -1)
        gw1_raw = gw1 * np.sign(w1_raw)
        gbw1 = np.sum(gw1_raw, axis=0)
        ghw1 = states.T @ gw1_raw

        for p, gr, opt in zip(
            (self.hw1, self.bw1, self.hb1, self.hw2, self.bw2, self.hv),
            (ghw1, gbw1, ghb1, ghw2, gbw2, ghv),
            self.opts,
        ):
            opt.step(p, gr)
        return np.clip(gqs, -2.0, 2.0)

    def copy_from(self, other: "QMIXMixer") -> None:
        self.hw1[:] = other.hw1; self.bw1[:] = other.bw1; self.hb1[:] = other.hb1
        self.hw2[:] = other.hw2; self.bw2[:] = other.bw2; self.hv[:] = other.hv

    def soft_update_from(self, other: "QMIXMixer", tau: float = 0.05) -> None:
        one_m = 1.0 - tau
        self.hw1[:] = one_m * self.hw1 + tau * other.hw1
        self.bw1[:] = one_m * self.bw1 + tau * other.bw1
        self.hb1[:] = one_m * self.hb1 + tau * other.hb1
        self.hw2[:] = one_m * self.hw2 + tau * other.hw2
        self.bw2[:] = one_m * self.bw2 + tau * other.bw2
        self.hv[:] = one_m * self.hv + tau * other.hv


class ReplayBuffer:
    def __init__(self, cap: int = 25000, state_dim: int = 15, n_agents: int = 4) -> None:
        self.cap = cap
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((cap, state_dim), dtype=np.float32)
        self.ns = np.zeros((cap, state_dim), dtype=np.float32)
        self.obs = np.zeros((cap, n_agents, state_dim), dtype=np.float32)
        self.nobs = np.zeros((cap, n_agents, state_dim), dtype=np.float32)
        self.act = np.zeros((cap, n_agents), dtype=np.int32)
        self.rew = np.zeros(cap, dtype=np.float32)
        self.done = np.zeros(cap, dtype=np.float32)

    def push(self, s, obs, act, rew, ns, nobs, done) -> None:
        i = self.ptr
        self.s[i] = s
        self.ns[i] = ns
        self.obs[i] = np.stack(obs, axis=0)
        self.nobs[i] = np.stack(nobs, axis=0)
        self.act[i] = act
        self.rew[i] = rew
        self.done[i] = float(done)
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch)
        return (
            self.s[idx].astype(np.float64),
            self.obs[idx].astype(np.float64),
            self.act[idx],
            self.rew[idx].astype(np.float64),
            self.ns[idx].astype(np.float64),
            self.nobs[idx].astype(np.float64),
            self.done[idx].astype(np.float64),
        )


def heuristic_policy(algo: str, env: AgriIMSEnv, state: np.ndarray, rng: np.random.Generator, rssi_state: dict) -> tuple[int, int, int, int]:
    """Deterministic engineering and fixed baselines."""
    hour = env.t % env.steps_per_day
    if algo == "RF-only":
        a_ihc = 1
        a_etl = 1
        a_ars = 2 if env.moisture < target_moisture_for_bbch(env.bbch) - 4.0 else 0
        a_ehm = 2 if (6 <= hour < 20) else 0
        return (a_ihc, a_etl, a_ars, a_ehm)

    if algo == "VLC-only":
        a_ihc = 0
        a_etl = 1
        a_ars = 2 if env.moisture < target_moisture_for_bbch(env.bbch) - 4.0 else 0
        a_ehm = 2 if (6 <= hour < 20) else 0
        return (a_ihc, a_etl, a_ars, a_ehm)

    if algo == "Random":
        return tuple(int(rng.integers(0, d)) for d in ACTION_DIMS)

    # Strong non-ML engineering baseline 1: RSSI/SNR-hysteresis handover + FAO-56 rule irrigation
    if algo == "RSSI-Hyst+FAO56":
        snr_m = env.prev_snr_mean
        if not (6 <= hour < 20):
            a_ihc = 1
        elif rssi_state.get("ap", 0) == 0:
            # Reactive hysteresis: only falls back after cell-mean SNR drops < 11.5 dB
            a_ihc = 1 if snr_m < 11.5 else 0
        else:
            a_ihc = 0 if snr_m >= 13.5 else 1
        rssi_state["ap"] = a_ihc
        tm = target_moisture_for_bbch(env.bbch)
        if env.moisture < tm - 11.0:
            a_ars = 3
        elif env.moisture < tm - 6.0:
            a_ars = 2
        elif env.moisture < tm - 3.5:
            a_ars = 1
        elif env.npk < 0.35:
            a_ars = 4
        else:
            a_ars = 0
        a_etl = 2 if (a_ars in (1, 2, 3, 4) and 8 <= hour <= 17) else 1
        a_ehm = 1 if (6 <= hour < 20) else 0
        return (a_ihc, a_etl, a_ars, a_ehm)

    # Strong non-ML engineering baseline 2: Proactive LAI-threshold handover + FAO-56 rule irrigation
    if algo == "LAI-Rule+FAO56":
        lai_th = 2.8 if env.cfg.name == "orchid" else 1.8
        if not (6 <= hour < 20):
            a_ihc = 1
        elif env.lai >= lai_th + 1.6 or env.curr_solar > 720.0:
            a_ihc = 1  # fallback to RF at very high canopy/solar
        elif env.lai >= lai_th or env.curr_rh > 85.0:
            a_ihc = 2  # proactive dual-link in transition zone
        else:
            a_ihc = 0
        tm = target_moisture_for_bbch(env.bbch)
        if env.moisture < tm - 11.0:
            a_ars = 3
        elif env.moisture < tm - 6.0:
            a_ars = 2
        elif env.moisture < tm - 3.5:
            a_ars = 1
        elif env.npk < 0.35:
            a_ars = 4
        else:
            a_ars = 0
        a_etl = 2 if (a_ars in (1, 2, 3, 4) and 8 <= hour <= 17) else 1
        a_ehm = 1 if (6 <= hour < 20) else 0
        return (a_ihc, a_etl, a_ars, a_ehm)

    raise ValueError(f"Unknown heuristic algo: {algo}")


class MultiAgentLearner:
    """Unified trainer/evaluator for AgriIMS (QMIX), VDN, IQL, CommNet, and MAPPO."""

    def __init__(
        self,
        algo: str,
        seed: int = 101,
        use_crop_dims: bool = True,
        use_soil_dims: bool = True,
        use_channel_feat: bool = True,
        use_curriculum: bool = True,
        use_reward_shaping: bool = True,
        use_action_mask: bool = True,
        hidden: int = 32,
        gamma: float = 0.90,
        lr: float = 1.2e-3,
    ) -> None:
        self.algo = algo
        self.rng = np.random.default_rng(seed)
        self.use_crop_dims = use_crop_dims
        self.use_soil_dims = use_soil_dims
        self.use_channel_feat = use_channel_feat
        self.use_curriculum = use_curriculum
        self.use_reward_shaping = use_reward_shaping
        self.use_action_mask = use_action_mask
        self.gamma = gamma
        self.hidden = hidden

        self.q_nets = [AgentQNet(15, d, hidden=hidden, lr=lr, rng=self.rng) for d in ACTION_DIMS]
        self.t_nets = [AgentQNet(15, d, hidden=hidden, lr=lr, rng=self.rng) for d in ACTION_DIMS]
        for qn, tn in zip(self.q_nets, self.t_nets):
            tn.copy_from(qn)

        self.mixer = QMIXMixer(15, 4, mix_h=16, lr=min(1.5e-4, lr * 0.15), rng=self.rng) if algo == "AgriIMS" else None
        self.t_mixer = QMIXMixer(15, 4, mix_h=16, lr=min(1.5e-4, lr * 0.15), rng=self.rng) if algo == "AgriIMS" else None
        if self.mixer and self.t_mixer:
            self.t_mixer.copy_from(self.mixer)

        # For MAPPO on-policy critic V(s)
        self.critic = AgentQNet(15, 1, hidden=hidden, lr=lr, rng=self.rng) if algo == "MAPPO" else None

    def _mask_obs(self, obs_tuple: tuple[np.ndarray, ...], state: np.ndarray, stage: int) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        s = state.copy()
        if not self.use_crop_dims:
            s[5:9] = 0.0
        if not self.use_soil_dims:
            s[9:12] = 0.0
        if not self.use_channel_feat:
            s[[2, 3, 6]] = 0.0
        masked_obs = []
        for o in obs_tuple:
            mo = o.copy()
            if not self.use_crop_dims:
                mo[5:9] = 0.0
            if not self.use_soil_dims:
                mo[9:12] = 0.0
            if not self.use_channel_feat:
                mo[[2, 3, 6]] = 0.0
            if self.use_curriculum:
                if stage == 1:
                    mo[[4, 5, 6, 7, 8, 9, 10, 11]] = 0.0
                elif stage == 2:
                    mo[[9, 10, 11]] = 0.0
            masked_obs.append(mo)
        return s, tuple(masked_obs)

    def select_actions(self, obs_tuple: tuple[np.ndarray, ...], eps: float = 0.0, state: np.ndarray | None = None) -> tuple[int, int, int, int]:
        if self.algo == "CommNet" and state is not None:
            # Broadcast mean observation context across agents
            ctx = np.mean(np.stack(obs_tuple, axis=0), axis=0)
            obs_eff = tuple(0.65 * o + 0.35 * ctx for o in obs_tuple)
        else:
            obs_eff = obs_tuple

        acts = []
        for i, (qn, o, d) in enumerate(zip(self.q_nets, obs_eff, ACTION_DIMS)):
            q_vals, _ = qn.forward(o[None, :])
            if self.algo == "MAPPO":
                probs = _softmax(q_vals[0])
                if eps > 0.0:
                    a = int(self.rng.choice(d, p=probs))
                else:
                    a = int(np.argmax(probs))
            else:
                if eps > 0.0 and self.rng.random() < eps:
                    a = int(self.rng.integers(0, d))
                else:
                    a = int(np.argmax(q_vals[0]))
            acts.append(a)
        return tuple(acts)

    def _train_dqn_step(self, buf: ReplayBuffer, batch: int = 64) -> None:
        if buf.size < batch:
            return
        s, obs, act, rew, ns, nobs, done = buf.sample(batch, self.rng)
        if self.algo == "CommNet":
            ctx = np.mean(obs, axis=1, keepdims=True)
            nctx = np.mean(nobs, axis=1, keepdims=True)
            obs = 0.65 * obs + 0.35 * ctx
            nobs = 0.65 * nobs + 0.35 * nctx

        q_chosen = np.zeros((batch, 4), dtype=np.float64)
        q_next_max = np.zeros((batch, 4), dtype=np.float64)
        caches = []
        q_all_list = []

        for i in range(4):
            q_all, cache = self.q_nets[i].forward(obs[:, i, :])
            caches.append(cache)
            q_all_list.append(q_all)
            q_chosen[:, i] = q_all[np.arange(batch), act[:, i]]

            # Double DQN action selection
            qn_online, _ = self.q_nets[i].forward(nobs[:, i, :])
            best_next = np.argmax(qn_online, axis=1)
            qn_target, _ = self.t_nets[i].forward(nobs[:, i, :])
            q_next_max[:, i] = qn_target[np.arange(batch), best_next]

        if self.algo == "AgriIMS" and self.mixer and self.t_mixer:
            q_tot, mix_cache = self.mixer.forward(q_chosen, s)
            q_tot_next, _ = self.t_mixer.forward(q_next_max, ns)
            target = rew + self.gamma * (1.0 - done) * q_tot_next
            td_err = q_tot - target
            grad_qtot = (2.0 / batch) * np.clip(td_err, -2.0, 2.0)
            grad_qi = self.mixer.backward(grad_qtot, mix_cache)
        elif self.algo in ("VDN", "CommNet"):
            q_tot = np.sum(q_chosen, axis=1)
            q_tot_next = np.sum(q_next_max, axis=1)
            target = rew + self.gamma * (1.0 - done) * q_tot_next
            td_err = q_tot - target
            grad_qi = np.repeat(((2.0 / batch) * np.clip(td_err, -2.0, 2.0))[:, None], 4, axis=1)
        else:  # IQL
            target = rew[:, None] + self.gamma * (1.0 - done)[:, None] * q_next_max
            td_err = q_chosen - target
            grad_qi = (2.0 / batch) * np.clip(td_err, -2.0, 2.0)

        for i in range(4):
            grad_q_mat = np.zeros_like(q_all_list[i])
            grad_q_mat[np.arange(batch), act[:, i]] = grad_qi[:, i]
            self.q_nets[i].backward(grad_q_mat, caches[i])

    def _train_mappo_trajectory(self, traj: list[tuple]) -> None:
        if not traj or self.critic is None:
            return
        T = len(traj)
        states = np.stack([t[0] for t in traj], axis=0)
        obs = np.stack([np.stack(t[1], axis=0) for t in traj], axis=0)
        acts = np.array([t[2] for t in traj], dtype=np.int32)
        rews = np.array([t[3] for t in traj], dtype=np.float64)

        for _ in range(3):
            v_pred, v_cache = self.critic.forward(states)
            v_vals = v_pred[:, 0]
            returns = np.zeros(T, dtype=np.float64)
            g = 0.0
            for idx in range(T - 1, -1, -1):
                g = rews[idx] + self.gamma * g
                returns[idx] = g
            adv = returns - v_vals
            adv = (adv - np.mean(adv)) / (np.std(adv) + 1e-6)
            grad_v = (2.0 / T) * np.clip(v_vals - returns, -2.0, 2.0)[:, None]
            self.critic.backward(grad_v, v_cache)

            for i in range(4):
                logits, cache = self.q_nets[i].forward(obs[:, i, :])
                probs = _softmax(logits)
                onehot = np.zeros_like(probs)
                onehot[np.arange(T), acts[:, i]] = 1.0
                grad_logits = (probs - onehot) * (adv[:, None] / T)
                log_p = np.log(np.maximum(probs, 1e-8))
                entropy_grad = 0.25 * probs * (log_p - np.sum(probs * log_p, axis=-1, keepdims=True)) / T
                self.q_nets[i].backward(grad_logits + entropy_grad, cache)

    def train(
        self,
        env: AgriIMSEnv,
        n_episodes: int = 160,
        curve_checkpoints: tuple[int, ...] | None = None,
    ) -> dict:
        """Train MARL policy across episodes."""
        buf = ReplayBuffer(cap=8000)
        curve = {}
        step_counter = 0
        for ep in range(1, n_episodes + 1):
            frac = ep / n_episodes
            stage = 1 if frac <= 0.15 else (2 if frac <= 0.35 else 3)
            eps = max(0.05, 1.0 - 0.95 * min(1.0, frac / 0.78))

            s = env.reset(seed=int(self.rng.integers(1, 1_000_000)))
            traj = []
            done = False
            while not done:
                raw_obs = env.agent_observations(s)
                s_in, obs_in = self._mask_obs(raw_obs, s, stage)
                acts = self.select_actions(obs_in, eps=eps, state=s_in)
                ns, rew, done, info = env.step(acts, use_safety_mask=self.use_action_mask)
                if not self.use_reward_shaping:
                    rew = float(0.5 * info["vlc_frac"] + 0.5 * (1.0 if info["ds_ok"] else -1.0))

                n_raw_obs = env.agent_observations(ns)
                ns_in, nobs_in = self._mask_obs(n_raw_obs, ns, stage)
                if self.algo == "MAPPO":
                    traj.append((s_in, obs_in, acts, rew))
                else:
                    buf.push(s_in, obs_in, acts, rew, ns_in, nobs_in, done)
                    step_counter += 1
                    if step_counter % 4 == 0:
                        self._train_dqn_step(buf, batch=64)
                        for qn, tn in zip(self.q_nets, self.t_nets):
                            tn.soft_update_from(qn, tau=0.03)
                        if self.mixer and self.t_mixer:
                            self.t_mixer.soft_update_from(self.mixer, tau=0.03)
                s = ns
            if self.algo == "MAPPO":
                self._train_mappo_trajectory(traj)

            if curve_checkpoints and ep in curve_checkpoints:
                # Quick 2-episode held-out evaluation for learning curve
                eval_env = AgriIMSEnv(
                    scenario=env.cfg.name, seed=900 + ep,
                    n_fixtures_override=env.n_fixtures, n_nodes_override=env.n_nodes,
                    alpha_weights=env.alpha, split="test",
                )
                ev = evaluate_controller(self, eval_env, test_seeds=(201, 202))
                curve[ep] = ev["ds_pct"]
        return curve

    def benchmark_inference(self, n_iters: int = 10000) -> dict:
        """Measure actual single-thread CPU inference latency and compute footprint."""
        dummy_obs = [np.ones((1, 15), dtype=np.float64) * 0.5 for _ in range(4)]
        # Warmup
        for _ in range(200):
            for qn, o in zip(self.q_nets, dummy_obs):
                qn.forward(o)
        times_us = np.empty(n_iters, dtype=np.float64)
        for k in range(n_iters):
            t0 = time.perf_counter_ns()
            for qn, o in zip(self.q_nets, dummy_obs):
                qn.forward(o)
            t1 = time.perf_counter_ns()
            times_us[k] = (t1 - t0) / 1000.0
        total_params = sum(qn.param_count() for qn in self.q_nets)
        total_flops = sum(qn.flops_per_forward() for qn in self.q_nets)
        return {
            "n_iters": n_iters,
            "p50_ms": float(np.percentile(times_us, 50) / 1000.0),
            "p95_ms": float(np.percentile(times_us, 95) / 1000.0),
            "p99_ms": float(np.percentile(times_us, 99) / 1000.0),
            "mean_ms": float(np.mean(times_us) / 1000.0),
            "total_params": int(total_params),
            "flops_per_cycle": int(total_flops),
            "weights_fp32_kb": float(total_params * 4 / 1024.0),
        }


def evaluate_controller(
    controller,
    env: AgriIMSEnv,
    test_seeds: tuple[int, ...] = (201, 202, 203),
    algo_name: str | None = None,
    use_safety_mask: bool = True,
    record_diurnal: bool = False,
) -> dict:
    """Evaluate a fixed or learned controller on disjoint held-out test episodes."""
    ds_list = []
    ds_unmasked_list = []
    par_viol_list = []
    offload_time_list = []
    offload_traffic_list = []
    rf_red_list = []
    lat_list = []
    yield_list = []
    wp_list = []
    daily_assim_list = []
    energy_wh_list = []

    diurnal_off = np.zeros(24, dtype=np.float64)
    diurnal_lat = np.zeros(24, dtype=np.float64)
    diurnal_cnt = np.zeros(24, dtype=np.float64)

    for sd in test_seeds:
        s = env.reset(seed=sd)
        rssi_state = {"ap": 0}
        done = False
        ds_ok_cnt = 0
        ds_unmasked_cnt = 0
        lit_cnt = 0
        par_viol_cnt = 0
        time_vlc_sum = 0.0
        traffic_vlc_sum = 0.0
        traffic_tot_sum = 0.0
        rf_air_sum = 0.0
        lat_ep = []

        while not done:
            hour = env.t % env.steps_per_day
            if isinstance(controller, str):
                acts = heuristic_policy(controller, env, s, env.rng, rssi_state)
            else:
                raw_obs = env.agent_observations(s)
                s_in, obs_in = controller._mask_obs(raw_obs, s, stage=3)
                acts = controller.select_actions(obs_in, eps=0.0, state=s_in)
            # Check raw unmasked action safety before applying mask
            _, raw_masked = env.apply_safety_masks(acts, hour)
            ns, _, done, info = env.step(acts, use_safety_mask=use_safety_mask)

            ds_ok_cnt += int(info["ds_ok"])
            # Unmasked DS counts whether raw policy action would violate PAR/emergency mask
            ds_unmasked_cnt += int(info["ds_ok"] and (not raw_masked))
            if 6 <= hour < 20:
                lit_cnt += 1
                par_viol_cnt += int(info["v_par"])
            time_vlc_sum += info["vlc_frac"]
            traffic_vlc_sum += info["traffic_kbps"] * info["vlc_frac"]
            traffic_tot_sum += info["traffic_kbps"]
            rf_air_sum += info["rf_airtime"]
            lat_ep.append(info["latency_ms"])

            if record_diurnal:
                diurnal_off[hour] += info["vlc_frac"] * 100.0
                diurnal_lat[hour] += info["latency_ms"]
                diurnal_cnt[hour] += 1.0
            s = ns

        steps = env.max_steps
        ds_list.append(100.0 * ds_ok_cnt / steps)
        ds_unmasked_list.append(100.0 * ds_unmasked_cnt / steps)
        par_viol_list.append(100.0 * par_viol_cnt / max(1, lit_cnt))
        offload_time_list.append(100.0 * time_vlc_sum / steps)
        offload_traffic_list.append(100.0 * traffic_vlc_sum / max(1e-9, traffic_tot_sum))
        rf_red_list.append(100.0 * (1.0 - rf_air_sum / steps))
        lat_list.append(float(np.mean(lat_ep)))

        # Agronomic yield (90-day seasonal-equivalent fresh mass proxy), daily assimilation rate, WP & mean Wh/step
        daily_assim = env.biomass / max(1.0, env.n_days_rep)
        yield_kg_m2 = env.cfg.yield_scale * (env.biomass / max(1.0, env.n_days_rep * 10.0))
        water_m3_m2 = max(0.05, env.total_water_mm / 1000.0)
        wp_kg_m3 = yield_kg_m2 / water_m3_m2
        energy_wh_step = env.total_energy_wh / max(1, steps)
        yield_list.append(yield_kg_m2)
        wp_list.append(wp_kg_m3)
        daily_assim_list.append(daily_assim)
        energy_wh_list.append(energy_wh_step)

    out = {
        "ds_pct": float(np.mean(ds_list)),
        "ds_unmasked_pct": float(np.mean(ds_unmasked_list)),
        "par_viol_pct": float(np.mean(par_viol_list)),
        "offload_time_pct": float(np.mean(offload_time_list)),
        "offload_traffic_pct": float(np.mean(offload_traffic_list)),
        "rf_reduction_pct": float(np.mean(rf_red_list)),
        "latency_ms": float(np.mean(lat_list)),
        "yield_kg_m2": float(np.mean(yield_list)),
        "daily_assim_rate": float(np.mean(daily_assim_list)),
        "water_prod_kg_m3": float(np.mean(wp_list)),
        "energy_wh_per_step": float(np.mean(energy_wh_list)),
    }
    if record_diurnal:
        out["diurnal_offload_pct"] = (diurnal_off / np.maximum(1.0, diurnal_cnt)).tolist()
        out["diurnal_latency_ms"] = (diurnal_lat / np.maximum(1.0, diurnal_cnt)).tolist()
    return out

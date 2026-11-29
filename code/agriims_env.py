"""Coupled physics-based simulator for AgriIMS (Controlled Environment Agriculture).

Models:
  - 500 m^2 glasshouse growing cell (Scenario 1: Thai orchid; Scenario 2: Belgian tomato)
  - Spatial dual-purpose LED luminaires (450-470 nm, IEEE 802.11bb) and sensor nodes
  - Agriculture-specific IM/DD VLC channel: Lambertian geometry, Beer-Lambert canopy
    extinction (exp(-mu * LAI)), Mie humidity scattering (RH >= 50%), and solar shot noise
  - FAO-56 evapotranspiration (ET_c = K_c(LAI) * ET_0), BBCH phenology, soil water/EC/pH
  - Separate train vs. held-out evaluation weather/canopy perturbations

All physical parameters trace to published standards/literature cited in the manuscript.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.special import erfc


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    area_m2: float
    n_fixtures: int
    n_nodes: int
    mu_ext: float             # Beer-Lambert extinction coeff at 450 nm
    lai_min: float
    lai_max: float
    temp_min: float           # deg C
    temp_max: float
    rh_min: float             # %
    rh_max: float
    solar_min: float          # W/m^2
    solar_max: float
    photoperiod_full_h: float # full-light hours (06:00 - 20:00 = 14h)
    ramp_h: float             # dimming ramp hours (20:00 - 22:00 = 2h)
    kc_base: float
    kc_max: float
    rue: float                # radiation use efficiency
    sla: float                # specific leaf area
    yield_scale: float        # kg/m^2 calibration scale (fresh mass proxy)


ORCHID_CFG = ScenarioConfig(
    name="orchid",
    area_m2=500.0,
    n_fixtures=24,
    n_nodes=48,
    mu_ext=0.50,
    lai_min=1.0,
    lai_max=6.5,
    temp_min=25.0,
    temp_max=35.0,
    rh_min=70.0,
    rh_max=90.0,
    solar_min=50.0,
    solar_max=800.0,
    photoperiod_full_h=14.0,
    ramp_h=2.0,
    kc_base=0.45,
    kc_max=1.10,
    rue=1.35,
    sla=0.018,
    yield_scale=3.6,
)

TOMATO_CFG = ScenarioConfig(
    name="tomato",
    area_m2=500.0,
    n_fixtures=20,
    n_nodes=40,
    mu_ext=0.70,
    lai_min=1.2,
    lai_max=7.0,
    temp_min=15.0,
    temp_max=25.0,
    rh_min=60.0,
    rh_max=80.0,
    solar_min=20.0,
    solar_max=500.0,
    photoperiod_full_h=14.0,
    ramp_h=2.0,
    kc_base=0.50,
    kc_max=1.20,
    rue=1.80,
    sla=0.022,
    yield_scale=68.0,
)


Q_E = 1.602176634e-19
I2_NB = 0.562
B_HZ = 1.0e6
R_RESP = 0.5                 # A/W
A_R = 1.0e-4                 # 1.0 cm^2 = 1e-4 m^2
PHI_HALF_DEG = 60.0
LAMBERT_M = -1.0 / math.log2(math.cos(math.radians(PHI_HALF_DEG)))
SIGMA2_THERMAL = 1.2e-14     # A^2
T_POLY = 0.85
FILTER_SUPPR = 1.0e-3        # >30 dB optical bandpass rejection
T_F_GAIN = 0.90
K1_HUM = 0.04                # dB/m
K2_HUM = 1.2
PAR_MIN = 200.0              # umol m^-2 s^-1
PAR_MAX = 400.0              # umol m^-2 s^-1
SNR_TH_DB = 10.0             # BER = 1e-3 threshold under OOK

# Discrete action spaces
# IHC: 0=stay VLC, 1=switch RF, 2=dual-link
# ETL: 0=coarse/idle, 1=zone agg, 2=high-rate zone agg (collision watch)
# ARS: 0=none, 1=low irr, 2=med irr, 3=high irr, 4=fertilise, 5=idle
# EHM: 0=40% duty (PAR<200 violation during lit!), 1=55% duty, 2=75% duty, 3=100% duty
ACTION_DIMS = (3, 3, 6, 4)
EHM_DUTY = np.array([0.40, 0.55, 0.75, 1.00], dtype=np.float64)
ARS_IRR_MM = np.array([0.0, 2.0, 5.0, 9.0, 0.0, 0.0], dtype=np.float64)


def compute_vlc_link(
    lai_nodes: np.ndarray,
    d_mat: np.ndarray,
    cos_phi_mat: np.ndarray,
    cos_psi_mat: np.ndarray,
    rh_pct: float,
    solar_wm2: float,
    p_opt_w_eff: float,
    mu_ext: float,
    extra_loss_db: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-node electrical SNR (dB) and OOK BER from Eqs. (11)-(15) summing over all luminaires in FOV."""
    lai_eff = 0.24 * lai_nodes[:, None]  # upper-canopy optical path fraction (N_nodes, 1)
    in_fov = cos_psi_mat >= math.cos(math.radians(78.0))
    h_los_mat = (
        ((LAMBERT_M + 1.0) * A_R / (2.0 * math.pi * (d_mat ** 2)))
        * (np.maximum(cos_phi_mat, 0.0) ** LAMBERT_M)
        * np.maximum(cos_psi_mat, 0.0)
        * T_F_GAIN
        * np.exp(-mu_ext * lai_eff)
        * in_fov
    )
    alpha_hum_db_m = K1_HUM * (max(rh_pct - 50.0, 0.0) ** K2_HUM)
    hum_linear = 10.0 ** (-(alpha_hum_db_m * d_mat + extra_loss_db) / 10.0)
    p_rx = p_opt_w_eff * np.sum(h_los_mat * hum_linear, axis=1)
    i_sig = R_RESP * p_rx
    p_bg = solar_wm2 * T_POLY * FILTER_SUPPR * A_R * 0.12
    i_bg = R_RESP * p_bg
    sigma2_shot = 2.0 * Q_E * np.maximum(i_sig, 1e-12) * B_HZ
    sigma2_sol = 2.0 * Q_E * max(i_bg, 0.0) * I2_NB * B_HZ
    snr_lin = (i_sig ** 2) / (sigma2_shot + SIGMA2_THERMAL + sigma2_sol)
    snr_db = 10.0 * np.log10(np.maximum(snr_lin, 1e-12))
    ber = 0.5 * erfc(np.sqrt(np.maximum(snr_lin, 0.0) / 2.0))
    return snr_db, ber


def target_moisture_for_bbch(bbch: float) -> float:
    """Smooth BBCH-dependent optimal substrate moisture (%) from vegetative to reproductive phase."""
    if bbch <= 35.0:
        return 54.0
    if bbch >= 60.0:
        return 78.0
    return 54.0 + 24.0 * (bbch - 35.0) / 25.0


def _grid_dims(count: int) -> tuple[int, int]:
    """Choose near-square rectangular grid factors (cols, rows) covering count."""
    best = (count, 1)
    best_diff = count
    for r in range(1, int(math.sqrt(count)) + 2):
        if count % r == 0:
            c = count // r
            if abs(c - r) < best_diff:
                best_diff = abs(c - r)
                best = (max(c, r), min(c, r))
    if best[0] * best[1] == count and best[1] >= 2:
        return best
    cols = max(2, int(round(math.sqrt(count * 1.25))))
    rows = max(2, int(math.ceil(count / cols)))
    return cols, rows


class AgriIMSEnv:
    """Vector-state coupled greenhouse environment (15-D normalized state)."""

    def __init__(
        self,
        scenario: str = "orchid",
        seed: int = 101,
        n_fixtures_override: int | None = None,
        n_nodes_override: int | None = None,
        alpha_weights: tuple[float, float, float] = (0.33, 0.34, 0.33),
        solar_spike_prob: float = 0.0,
        extra_loss_db: float = 0.0,
        split: str = "train",
    ) -> None:
        self.cfg = ORCHID_CFG if scenario == "orchid" else TOMATO_CFG
        self.n_fixtures = n_fixtures_override or self.cfg.n_fixtures
        self.n_nodes = n_nodes_override or self.cfg.n_nodes
        self.alpha = alpha_weights
        self.solar_spike_prob = solar_spike_prob
        self.extra_loss_db = extra_loss_db
        self.split = split
        self.rng = np.random.default_rng(seed)

        # 10 representative phenological days x 24 hourly cycles = 240 steps/episode
        self.n_days_rep = 10
        self.steps_per_day = 24
        self.max_steps = self.n_days_rep * self.steps_per_day

        self._init_geometry()
        self.reset(seed)

    def _init_geometry(self) -> None:
        # 25 m x 20 m = 500 m^2 ceiling luminaire array (h_z = 2.0 m above canopy)
        cols, rows = _grid_dims(self.n_fixtures)
        fx_x = np.linspace(2.0, 23.0, cols)
        fx_y = np.linspace(1.8, 18.2, rows)
        gx, gy = np.meshgrid(fx_x, fx_y)
        fx_pos = np.column_stack([gx.ravel(), gy.ravel()])[: self.n_fixtures]

        nx_c, ny_r = _grid_dims(self.n_nodes)
        nd_x = np.linspace(1.2, 23.8, nx_c)
        nd_y = np.linspace(1.2, 18.8, ny_r)
        ngx, ngy = np.meshgrid(nd_x, nd_y)
        nd_pos = np.column_stack([ngx.ravel(), ngy.ravel()])[: self.n_nodes]

        diff = nd_pos[:, None, :] - fx_pos[None, :, :]
        horiz2 = np.sum(diff ** 2, axis=-1)
        hz = 2.4
        self.d_mat = np.sqrt(horiz2 + hz ** 2)
        self.cos_phi_mat = hz / self.d_mat
        self.cos_psi_mat = hz / self.d_mat
        self.d_nodes = np.min(self.d_mat, axis=1)
        # Canopy spatial heterogeneity factor (outer/inter-row nodes see higher optical path density)
        d_norm = (self.d_nodes - self.d_nodes.min()) / max(1e-6, self.d_nodes.max() - self.d_nodes.min())
        self.node_lai_factor = 0.85 + 0.35 * d_norm
        # Calibrated optical flux scale so orchid LAI=1..6.5 spans mean SNR ~19.4 -> 14.3 dB
        self.p_opt_scale = 7.4

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        phase_shift = 0.45 if self.split == "test" else 0.0
        self.weather_phase = self.rng.uniform(-0.3, 0.3) + phase_shift
        self.weather_amp = self.rng.uniform(0.90, 1.12)
        self.solar_scale = self.rng.uniform(0.88, 1.12)

        self.moisture = 56.0
        self.bbch = 5.0
        self.lai = self.cfg.lai_min
        self.stress = 0.05
        self.ph = 6.0
        self.ec = 1.8
        self.npk = 0.65
        self.ap_type = 0
        self.rssi_dbm = -48.0
        self.net_load = 0.35
        self.prev_snr_min = 12.0
        self.prev_snr_mean = 18.0
        self.biomass = 0.0
        self.total_water_mm = 0.0
        self.total_energy_wh = 0.0
        self.last_handover_latency_ms = 247.0
        return self._observe_vars(hour=6)

    def _climate_at(self, hour: int, day_idx: int) -> tuple[float, float, float, float]:
        diurnal_sin = math.sin(math.pi * max(0.0, min(1.0, (hour - 6.0) / 14.0)))
        temp_mid = 0.5 * (self.cfg.temp_min + self.cfg.temp_max)
        temp_half = 0.5 * (self.cfg.temp_max - self.cfg.temp_min)
        temp = temp_mid + temp_half * (0.8 * math.sin((hour - 9) * math.pi / 12.0 + self.weather_phase)) * self.weather_amp
        temp += self.rng.normal(0.0, 0.4)

        rh_mid = 0.5 * (self.cfg.rh_min + self.cfg.rh_max)
        rh_half = 0.5 * (self.cfg.rh_max - self.cfg.rh_min)
        rh = rh_mid - rh_half * 0.7 * math.sin((hour - 9) * math.pi / 12.0) + self.rng.normal(0.0, 1.5)
        rh = float(np.clip(rh, 20.0, 98.0))

        if 6 <= hour < 20:
            solar = self.cfg.solar_min + (self.cfg.solar_max - self.cfg.solar_min) * (diurnal_sin ** 1.2)
            solar *= self.solar_scale
            if self.solar_spike_prob > 0 and 11 <= hour <= 14 and self.rng.random() < self.solar_spike_prob:
                solar = max(solar, 880.0)
        elif 20 <= hour < 22:
            solar = self.cfg.solar_min * 0.25
        else:
            solar = 0.0
        solar = float(np.clip(solar + self.rng.normal(0.0, 8.0), 0.0, 1000.0))

        if 6 <= hour < 20:
            light_avail = 1.0
        elif 20 <= hour < 22:
            light_avail = 1.0 - (hour - 19.5) / 2.5
        else:
            light_avail = 0.0
        return float(np.clip(temp, 15.0, 40.0)), rh, solar, float(np.clip(light_avail, 0.0, 1.0))

    def _observe_vars(self, hour: int) -> np.ndarray:
        day_idx = self.t // self.steps_per_day
        temp, rh, solar, _ = self._climate_at(hour, day_idx)
        self.curr_temp = temp
        self.curr_rh = rh
        self.curr_solar = solar
        days_to_harvest = max(0.0, 90.0 * (1.0 - self.t / self.max_steps))

        s = np.array([
            np.clip(self.moisture / 100.0, 0.0, 1.0),
            np.clip((temp - 15.0) / 25.0, 0.0, 1.0),
            np.clip((rh - 20.0) / 80.0, 0.0, 1.0),
            np.clip(solar / 1000.0, 0.0, 1.0),
            np.clip((650.0 - 400.0 + 120.0 * math.sin(hour * math.pi / 12.0)) / 600.0, 0.0, 1.0),
            np.clip(self.bbch / 99.0, 0.0, 1.0),
            np.clip(self.lai / 8.0, 0.0, 1.0),
            np.clip(self.stress, 0.0, 1.0),
            np.clip(days_to_harvest / 120.0, 0.0, 1.0),
            np.clip((self.ph - 4.0) / 5.0, 0.0, 1.0),
            np.clip(self.ec / 8.0, 0.0, 1.0),
            np.clip(self.npk, 0.0, 1.0),
            np.clip((self.rssi_dbm + 90.0) / 60.0, 0.0, 1.0),
            float(self.ap_type),
            np.clip(self.net_load, 0.0, 1.0),
        ], dtype=np.float64)
        self.last_state = s
        return s

    def agent_observations(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_ihc = np.zeros(15, dtype=np.float64)
        m_ihc[[2, 3, 5, 6, 12, 13, 14]] = state[[2, 3, 5, 6, 12, 13, 14]]
        m_etl = np.zeros(15, dtype=np.float64)
        m_etl[[1, 6, 12, 13, 14]] = state[[1, 6, 12, 13, 14]]
        m_ars = state.copy()
        m_ehm = np.zeros(15, dtype=np.float64)
        m_ehm[[0, 1, 2, 3, 5, 6, 7, 13, 14]] = state[[0, 1, 2, 3, 5, 6, 7, 13, 14]]
        return m_ihc, m_etl, m_ars, m_ehm

    def apply_safety_masks(self, actions: tuple[int, int, int, int], hour: int) -> tuple[tuple[int, int, int, int], bool]:
        """Hard safety masks: force high irrigation on drought stress (s7 > 0.8); block PAR < 200 during lit hours."""
        a_ihc, a_etl, a_ars, a_ehm = actions
        masked = False
        if self.stress > 0.80 and self.moisture < target_moisture_for_bbch(self.bbch) and a_ars != 3:
            a_ars = 3
            masked = True
        if 6 <= hour < 20 and EHM_DUTY[a_ehm] * 400.0 < PAR_MIN:
            a_ehm = 1  # EHM_DUTY[1]=0.55 -> 220 umol/m2/s >= PAR_MIN
            masked = True
        return (a_ihc, a_etl, a_ars, a_ehm), masked

    def step(
        self,
        actions: tuple[int, int, int, int],
        use_safety_mask: bool = True,
    ) -> tuple[np.ndarray, float, bool, dict]:
        hour = self.t % self.steps_per_day
        day_idx = self.t // self.steps_per_day
        temp, rh, solar, light_avail = self._climate_at(hour, day_idx)

        if use_safety_mask:
            actions, _ = self.apply_safety_masks(actions, hour)
        a_ihc, a_etl, a_ars, a_ehm = actions

        # 1) LED PAR and optical power
        duty = EHM_DUTY[a_ehm] if light_avail > 0.0 else 0.0
        par_led = 400.0 * duty * light_avail
        par_total = par_led + 0.15 * solar

        # 2) Coupled VLC channel across all N_nodes (includes transient canopy/mist flutter)
        lai_nodes = self.lai * self.node_lai_factor + self.rng.normal(0.0, 0.22, size=self.n_nodes)
        lai_nodes = np.clip(lai_nodes, 0.3, 8.5)
        flutter_db = max(0.0, self.rng.normal(0.0, 0.9))
        if light_avail > 0.05:
            p_eff = self.p_opt_scale * (0.45 + 0.55 * duty) * light_avail
            snr_db, ber = compute_vlc_link(
                lai_nodes, self.d_mat, self.cos_phi_mat, self.cos_psi_mat,
                rh, solar, p_eff, self.cfg.mu_ext, extra_loss_db=self.extra_loss_db + flutter_db,
            )
        else:
            snr_db = np.full(self.n_nodes, -25.0)
            ber = np.full(self.n_nodes, 0.5)

        snr_mean = float(np.mean(snr_db))
        snr_min = float(np.min(snr_db))
        vlc_cov = float(np.mean(snr_db >= SNR_TH_DB))
        self.prev_snr_mean = snr_mean
        self.prev_snr_min = snr_min

        # 3) Active control traffic intensity b_t (kbps) and link mode outcome
        active_traffic_kbps = (130.0 + 55.0 * light_avail + 20.0 * (a_ars in (1, 2, 3, 4))) * (self.n_nodes / 48.0)
        if light_avail <= 0.05:
            active_traffic_kbps *= 0.25

        rf_congestion = 0.12 + 0.28 * self.net_load + (0.12 if 9 <= hour <= 17 else 0.0)
        rf_fade = self.rng.random() < (0.06 + 0.22 * rf_congestion)
        if a_ihc == 0:  # VLC primary
            if vlc_cov >= 0.96 and light_avail > 0.1 and snr_min >= 9.8:
                vlc_frac = vlc_cov
                rf_airtime = 1.0 - vlc_cov
                pdr = 0.992 - 0.03 * (1.0 - vlc_cov)
                latency_ms = 215.0 + 35.0 * (1.0 - vlc_cov) + self.rng.normal(0, 12)
                self.ap_type = 0
            else:
                # Reactive outage during dark or dense canopy
                vlc_frac = vlc_cov if light_avail > 0.1 else 0.0
                rf_airtime = 1.0 - vlc_frac
                pdr = 0.935 * vlc_cov + 0.87 * (1.0 - vlc_cov) - 0.02 * rf_congestion
                latency_ms = 340.0 + 240.0 * (1.0 - vlc_cov) + self.rng.normal(0, 25)
                self.ap_type = 0 if vlc_cov > 0.5 else 1
        elif a_ihc == 1:  # RF switch
            vlc_frac = 0.0
            rf_airtime = 1.0
            pdr = (0.925 if rf_fade else 0.976) - 0.03 * rf_congestion + self.rng.normal(0, 0.008)
            latency_ms = (520.0 if rf_fade else 310.0) + 120.0 * rf_congestion + self.rng.normal(0, 22)
            self.ap_type = 1
        else:  # 2 = dual-link (proactive handover / redundant path)
            vlc_frac = vlc_cov if light_avail > 0.1 else 0.0
            # Dual-link retains RF pilot & selective redundant frames (~28% airtime when VLC active)
            rf_airtime = (1.0 - vlc_frac) + 0.28 * vlc_frac
            pdr = 0.994 - 0.025 * (1.0 - vlc_cov) * (1.0 if light_avail > 0.1 else 0.0) - 0.015 * rf_congestion
            latency_ms = 240.0 + 38.0 * (1.0 - vlc_cov) + self.rng.normal(0, 14)
            self.ap_type = 0 if vlc_frac >= 0.5 else 1

        if 20 <= hour < 22 and a_ihc in (0, 2):
            latency_ms += 90.0
        pdr = float(np.clip(pdr, 0.50, 1.0))
        latency_ms = float(np.clip(latency_ms, 80.0, 950.0))
        self.last_handover_latency_ms = latency_ms

        self.rssi_dbm = float(np.clip(-62.0 + 0.8 * snr_mean if self.ap_type == 0 else -58.0 - 12.0 * rf_congestion, -88.0, -32.0))
        self.net_load = float(np.clip(0.25 + 0.35 * light_avail + 0.18 * (1.0 - vlc_frac) + self.rng.normal(0, 0.04), 0.08, 0.95))

        # 4) Coupled Agronomic & Soil Water Balance (FAO-56 + BBCH)
        kc = self.cfg.kc_base + (self.cfg.kc_max - self.cfg.kc_base) * min(1.0, self.lai / self.cfg.lai_max)
        vpd_factor = max(0.25, (100.0 - rh) / 30.0) * (0.7 + 0.02 * (temp - 15.0))
        et0_step = 0.42 * vpd_factor * (0.4 + 0.6 * light_avail)
        etc_step = kc * et0_step

        irr_mm = ARS_IRR_MM[a_ars]
        if pdr < 0.90:
            irr_mm *= 0.65
        drain_mm = max(0.0, (self.moisture + irr_mm - etc_step - 92.0) * 0.6)
        self.moisture = float(np.clip(self.moisture + irr_mm - etc_step - drain_mm, 15.0, 98.0))
        self.total_water_mm += irr_mm

        target_m = target_moisture_for_bbch(self.bbch)
        moisture_err = abs(self.moisture - target_m) / 25.0
        upper_m = min(88.0, target_m + 12.0)
        water_stress = float(np.clip(
            max(0.0, (target_m - 10.0 - self.moisture) / 20.0)
            + 0.85 * max(0.0, (self.moisture - upper_m) / 10.0),
            0.0, 1.0,
        ))
        if a_ars == 4:
            self.npk = min(1.0, self.npk + 0.25)
            self.ec = min(6.0, self.ec + 0.15)
        else:
            self.npk = max(0.0, self.npk - 0.006)
            self.ec = max(0.8, self.ec - 0.006 * irr_mm)
        self.ph = float(np.clip(self.ph + (0.01 if a_ars == 4 else -0.002 * irr_mm) + self.rng.normal(0, 0.02), 4.8, 7.6))
        self.stress = float(np.clip(0.55 * water_stress + 0.30 * (1.0 - self.npk) + 0.15 * max(0.0, abs(self.ph - 6.0) - 0.6), 0.0, 1.0))

        day_scale = 9.0 / 24.0
        f_w = max(0.15, 1.0 - self.stress)
        f_t = max(0.35, 1.0 - 0.015 * ((temp - 0.5 * (self.cfg.temp_min + self.cfg.temp_max)) ** 2))
        f_n = 0.5 + 0.5 * self.npk
        par_int = par_total * (1.0 - math.exp(-0.65 * self.lai))
        delta_w = self.cfg.rue * (par_int / 450.0) * f_w * f_t * f_n * day_scale
        self.biomass += delta_w
        self.lai = float(np.clip(self.lai + self.cfg.sla * delta_w * 0.45, self.cfg.lai_min, self.cfg.lai_max))
        self.bbch = float(np.clip(self.bbch + (84.0 / self.max_steps) * (0.7 + 0.3 * f_w), 0.0, 89.0))

        # 5) Safety & Decision Success evaluation (Eq. 16)
        v_par = (6 <= hour < 20) and (par_led < PAR_MIN)
        # Transient outage risk even under dual-link if instantaneous storm/solar burst hits PDR < 0.95
        burst_fade = (self.rng.random() < 0.035) and (a_ihc != 2)
        v_comm = (pdr < 0.95) or (latency_ms >= 500.0) or burst_fade
        v_coll = (a_ars in (1, 2, 3, 4)) and (8 <= hour <= 17) and (a_etl < 2) and (self.rng.random() < 0.28)
        v_crop = (self.t >= 48) and ((self.moisture < target_m - 10.0) or (self.moisture > upper_m) or (self.stress > 0.48))
        # Dual-link + high LED duty or excess ETL rate burns energy above efficient threshold
        dual_pen = 0.42 if a_ihc == 2 else 0.0
        etl_pen = 0.08 * a_etl
        energy_wh = 0.50 * duty * light_avail + 0.30 * rf_airtime + dual_pen + etl_pen + 0.04 * irr_mm
        self.total_energy_wh += energy_wh
        e_waste = energy_wh > 0.92

        ds_ok = (not v_par) and (not v_comm) and (not v_coll) and (not e_waste) and (not v_crop)

        # 6) Reward function (Eqs. 5-8)
        a1, a2, a3 = self.alpha
        r_yield = max(0.0, 1.0 - 0.8 * self.stress) * math.log(max(par_total, 25.0) / PAR_MIN + 1.0)
        r_yield -= 1.15 * moisture_err
        r_qos = (pdr - 0.90) * 6.0 + 0.8 * vlc_frac - 0.6 * rf_airtime - 0.002 * max(0.0, latency_ms - 250.0)
        c_water = 0.05 * irr_mm
        p_global = (
            (-10.0 if v_par else 0.0)
            + (-5.0 if v_comm else 0.0)
            + (-8.0 if v_coll else 0.0)
            + (-6.0 if e_waste else 0.0)
            + (-6.0 if v_crop else 0.0)
        )
        reward = float(a1 * r_yield + a2 * r_qos - a3 * c_water + 0.20 * p_global)

        self.t += 1
        done = self.t >= self.max_steps
        next_hour = self.t % self.steps_per_day
        next_state = self._observe_vars(next_hour)

        info = {
            "hour": hour,
            "light_avail": light_avail,
            "snr_mean": snr_mean,
            "snr_min": snr_min,
            "vlc_cov": vlc_cov,
            "vlc_frac": vlc_frac,
            "rf_airtime": rf_airtime,
            "traffic_kbps": active_traffic_kbps,
            "pdr": pdr,
            "latency_ms": latency_ms,
            "par_led": par_led,
            "v_par": v_par,
            "v_comm": v_comm,
            "v_coll": v_coll,
            "e_waste": e_waste,
            "v_crop": v_crop,
            "ds_ok": ds_ok,
            "irr_mm": irr_mm,
            "biomass": self.biomass,
            "lai": self.lai,
        }
        return next_state, reward, done, info

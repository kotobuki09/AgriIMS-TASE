"""Run the full 10-seed AgriIMS reproducible experiment suite (Experiments 1-8).

Outputs under ../results/:
  - experiment_results.json
  - per_seed_metrics.csv
  - results_summary.md
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures as cf
import csv
import json
import math
import pickle
import platform
import time
from pathlib import Path
import numpy as np
from scipy import stats

from agriims_env import (
    AgriIMSEnv,
    ORCHID_CFG,
    TOMATO_CFG,
    compute_vlc_link,
)
from agents_marl import (
    MultiAgentLearner,
    evaluate_controller,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_SEEDS = list(range(101, 111))  # 10 training seeds
TEST_SEEDS = tuple(range(201, 211))  # 10 disjoint held-out test seeds
SENS_SEEDS = list(range(101, 106))   # 5 seeds for dense sweep grids
CURVE_CHECKPOINTS = (20, 40, 60, 80, 100, 120, 140, 160)
NON_ML_BASELINES = ["RF-only", "VLC-only", "Random", "RSSI-Hyst+FAO56", "LAI-Rule+FAO56"]
MARL_ALGOS = ["IQL", "VDN", "CommNet", "MAPPO", "AgriIMS"]


def _ci95_halfwidth(arr: list[float]) -> float:
    n = len(arr)
    if n < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * sd / math.sqrt(n)


def summarize_records(records: list[dict], metrics: list[str]) -> dict:
    out = {"n": len(records)}
    for m in metrics:
        vals = [float(r[m]) for r in records]
        out[m] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "ci95": _ci95_halfwidth(vals),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return out


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        prev_max = max(prev_max, val)
        adjusted[idx] = prev_max
    return adjusted


def run_exp1_channel() -> dict:
    """Experiment 1: VLC SNR & coverage vs. LAI and 10 dB crossover."""
    out = {}
    for scen, rh_nom, solar_nom, rh_hi, solar_hi in [
        ("orchid", 80.0, 500.0, 90.0, 800.0),
        ("tomato", 70.0, 400.0, 82.0, 750.0),
    ]:
        env = AgriIMSEnv(scenario=scen, seed=101, split="test")
        lai_grid = [1.0, 1.5, 2.0, 2.5, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
        nom_rows = []
        stress_rows = []
        cross_nom = None
        cross_stress = None
        for lai in lai_grid:
            lai_nodes = lai * env.node_lai_factor
            snr_nom, ber_nom = compute_vlc_link(
                lai_nodes, env.d_mat, env.cos_phi_mat, env.cos_psi_mat,
                rh_nom, solar_nom, env.p_opt_scale, env.cfg.mu_ext,
            )
            snr_hi, ber_hi = compute_vlc_link(
                lai_nodes, env.d_mat, env.cos_phi_mat, env.cos_psi_mat,
                rh_hi, solar_hi, env.p_opt_scale, env.cfg.mu_ext,
            )
            nom_row = {
                "lai": lai,
                "snr_mean_db": float(np.mean(snr_nom)),
                "snr_min_db": float(np.min(snr_nom)),
                "snr_max_db": float(np.max(snr_nom)),
                "cov_pct": float(100.0 * np.mean(snr_nom >= 10.0)),
                "ber_mean": float(np.mean(ber_nom)),
            }
            hi_row = {
                "lai": lai,
                "snr_mean_db": float(np.mean(snr_hi)),
                "snr_min_db": float(np.min(snr_hi)),
                "snr_max_db": float(np.max(snr_hi)),
                "cov_pct": float(100.0 * np.mean(snr_hi >= 10.0)),
                "ber_mean": float(np.mean(ber_hi)),
            }
            nom_rows.append(nom_row)
            stress_rows.append(hi_row)
            if cross_nom is None and nom_row["snr_min_db"] < 10.0:
                cross_nom = lai
            if cross_stress is None and hi_row["snr_min_db"] < 10.0:
                cross_stress = lai
        # Fine search for exact min-SNR 10 dB crossover
        fine_lai = np.linspace(1.0, 7.0, 241)
        exact_nom = None
        exact_stress = None
        for lai in fine_lai:
            lai_nodes = float(lai) * env.node_lai_factor
            sn_n, _ = compute_vlc_link(lai_nodes, env.d_mat, env.cos_phi_mat, env.cos_psi_mat, rh_nom, solar_nom, env.p_opt_scale, env.cfg.mu_ext)
            sn_s, _ = compute_vlc_link(lai_nodes, env.d_mat, env.cos_phi_mat, env.cos_psi_mat, rh_hi, solar_hi, env.p_opt_scale, env.cfg.mu_ext)
            if exact_nom is None and float(np.min(sn_n)) < 10.0:
                exact_nom = round(float(lai), 2)
            if exact_stress is None and float(np.min(sn_s)) < 10.0:
                exact_stress = round(float(lai), 2)
        out[scen] = {
            "nominal_cond": {"rh_pct": rh_nom, "solar_wm2": solar_nom},
            "stress_cond": {"rh_pct": rh_hi, "solar_wm2": solar_hi},
            "crossover_lai_min_snr_nominal": exact_nom,
            "crossover_lai_min_snr_stress": exact_stress,
            "nominal_sweep": nom_rows,
            "stress_sweep": stress_rows,
        }
    return out


def _worker_train_eval(task: dict) -> dict:
    """Single parallel worker task."""
    t0 = time.perf_counter()
    kind = task["kind"]
    scenario = task["scenario"]
    seed = task["seed"]
    algo = task["algo"]

    if kind == "heuristic":
        env_te = AgriIMSEnv(scenario=scenario, seed=seed, split="test")
        res = evaluate_controller(algo, env_te, test_seeds=(seed + 100,), record_diurnal=task.get("diurnal", False))
        res["seed"] = seed
        res["scenario"] = scenario
        res["algo"] = algo
        res["kind"] = kind
        res["elapsed_s"] = time.perf_counter() - t0
        return res

    if kind in ("marl_main", "ablation"):
        env_tr = AgriIMSEnv(scenario=scenario, seed=seed, split="train")
        env_te = AgriIMSEnv(scenario=scenario, seed=seed + 100, split="test")
        model = MultiAgentLearner(
            algo=task["base_algo"],
            seed=seed,
            use_crop_dims=task.get("use_crop_dims", True),
            use_soil_dims=task.get("use_soil_dims", True),
            use_channel_feat=task.get("use_channel_feat", True),
            use_curriculum=task.get("use_curriculum", True),
            use_reward_shaping=task.get("use_reward_shaping", True),
            use_action_mask=task.get("use_action_mask", True),
            hidden=task.get("hidden", 32),
            gamma=task.get("gamma", 0.90),
            lr=task.get("lr", 1.2e-3),
        )
        ckpts = CURVE_CHECKPOINTS if task.get("record_curve", False) else None
        curve = model.train(env_tr, n_episodes=task.get("n_episodes", 160), curve_checkpoints=ckpts)
        res = evaluate_controller(
            model, env_te, test_seeds=TEST_SEEDS,
            use_safety_mask=task.get("eval_mask", True),
            record_diurnal=task.get("diurnal", False),
        )
        out = {
            **res,
            "seed": seed,
            "scenario": scenario,
            "algo": algo,
            "kind": kind,
            "curve": curve,
            "elapsed_s": time.perf_counter() - t0,
        }
        # Optional extras on main AgriIMS orchid run: unmasked eval, perturbations, tomato zero-shot & fine-tune, benchmark
        if kind == "marl_main" and scenario == "orchid" and algo == "AgriIMS":
            unm = evaluate_controller(model, env_te, test_seeds=TEST_SEEDS, use_safety_mask=False)
            out["unmasked_eval"] = unm
            # Perturbations on held-out test split
            env_sp = AgriIMSEnv(scenario="orchid", seed=seed + 100, solar_spike_prob=0.35, split="test")
            out["perturb_solar"] = evaluate_controller(model, env_sp, test_seeds=TEST_SEEDS)
            env_du = AgriIMSEnv(scenario="orchid", seed=seed + 100, extra_loss_db=4.5, split="test")
            out["perturb_dust"] = evaluate_controller(model, env_du, test_seeds=TEST_SEEDS)
            # Zero-shot orchid -> tomato
            env_tom_te = AgriIMSEnv(scenario="tomato", seed=seed + 100, split="test")
            out["transfer_zeroshot"] = evaluate_controller(model, env_tom_te, test_seeds=TEST_SEEDS)
            # 20-episode fine-tune on tomato train
            env_tom_tr = AgriIMSEnv(scenario="tomato", seed=seed, split="train")
            model.train(env_tom_tr, n_episodes=20)
            out["transfer_finetune20"] = evaluate_controller(model, env_tom_te, test_seeds=TEST_SEEDS)
            if seed == TRAIN_SEEDS[0]:
                out["cpu_benchmark"] = model.benchmark_inference(n_iters=10000)
        if kind == "marl_main" and scenario == "orchid" and algo == "RSSI-Hyst+FAO56":
            pass
        return out

    if kind == "sensitivity":
        n_f = task.get("n_fixtures", 24)
        n_n = task.get("n_nodes", 48)
        alpha = tuple(task.get("alpha", (0.33, 0.34, 0.33)))
        gamma = task.get("gamma", 0.90)
        env_tr = AgriIMSEnv(scenario=scenario, seed=seed, n_fixtures_override=n_f, n_nodes_override=n_n, alpha_weights=alpha, split="train")
        env_te = AgriIMSEnv(scenario=scenario, seed=seed + 100, n_fixtures_override=n_f, n_nodes_override=n_n, alpha_weights=alpha, split="test")
        model = MultiAgentLearner("AgriIMS", seed=seed, gamma=gamma)
        model.train(env_tr, n_episodes=160)
        res = evaluate_controller(model, env_te, test_seeds=TEST_SEEDS)
        heur = evaluate_controller("RSSI-Hyst+FAO56", env_te, test_seeds=TEST_SEEDS)
        return {
            "kind": kind,
            "tag": task["tag"],
            "param": task["param"],
            "seed": seed,
            "agriims": res,
            "rssi_hyst": heur,
            "elapsed_s": time.perf_counter() - t0,
        }

    raise ValueError(f"Unknown task kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--fill-missing", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Running AgriIMS experiments with {args.workers} worker processes...", flush=True)

    # Exp 1: Physics channel sweep
    exp1 = run_exp1_channel()
    print(
        f"[Exp 1] Orchid min-SNR<10dB crossover LAI: nom={exp1['orchid']['crossover_lai_min_snr_nominal']}, "
        f"stress={exp1['orchid']['crossover_lai_min_snr_stress']}",
        flush=True,
    )

    # Build parallel job list
    tasks: list[dict] = []

    # Exp 2a: Orchid 5 non-ML + 5 MARL (10 seeds)
    for sd in TRAIN_SEEDS:
        for base in NON_ML_BASELINES:
            tasks.append({"kind": "heuristic", "scenario": "orchid", "seed": sd, "algo": base, "diurnal": (base in ("RF-only", "RSSI-Hyst+FAO56"))})
        for algo in MARL_ALGOS:
            tasks.append({
                "kind": "marl_main", "scenario": "orchid", "seed": sd, "algo": algo, "base_algo": algo,
                "record_curve": True, "diurnal": (algo in ("AgriIMS", "MAPPO")),
            })

    # Exp 2b / Exp 3: Tomato 5 non-ML + all 5 MARL baselines (10 seeds)
    for sd in TRAIN_SEEDS:
        for base in NON_ML_BASELINES:
            tasks.append({"kind": "heuristic", "scenario": "tomato", "seed": sd, "algo": base})
        for algo in MARL_ALGOS:
            tasks.append({"kind": "marl_main", "scenario": "tomato", "seed": sd, "algo": algo, "base_algo": algo})

    # Exp 4: 5 new ablations on Orchid (10 seeds each); VDN, Full, Unmasked come from Exp 2
    ablation_specs = [
        ("w/o Crop State", {"use_crop_dims": False}),
        ("w/o Soil State", {"use_soil_dims": False}),
        ("w/o Channel Feat", {"use_channel_feat": False}),
        ("w/o Curriculum", {"use_curriculum": False}),
        ("w/o Reward Shaping", {"use_reward_shaping": False}),
    ]
    for sd in TRAIN_SEEDS:
        for ab_name, kw in ablation_specs:
            tasks.append({
                "kind": "ablation", "scenario": "orchid", "seed": sd, "algo": ab_name, "base_algo": "AgriIMS",
                "record_curve": (ab_name in ("w/o Curriculum", "w/o Reward Shaping")), **kw,
            })

    # Exp 7: Sensitivity sweeps (5 seeds each)
    for sd in SENS_SEEDS:
        for n_f, n_n in [(12, 24), (16, 32), (24, 48), (32, 64), (40, 80)]:
            if (n_f, n_n) != (24, 48):
                tasks.append({"kind": "sensitivity", "tag": "density", "param": f"{n_f}f_{n_n}n", "scenario": "orchid", "seed": sd, "algo": "AgriIMS", "n_fixtures": n_f, "n_nodes": n_n})
        for gam in [0.85, 0.95, 0.99]:
            tasks.append({"kind": "sensitivity", "tag": "gamma", "param": str(gam), "scenario": "orchid", "seed": sd, "algo": "AgriIMS", "gamma": gam})
        for a in [(0.7, 0.2, 0.1), (0.2, 0.7, 0.1), (0.2, 0.2, 0.6), (0.5, 0.2, 0.3)]:
            tasks.append({"kind": "sensitivity", "tag": "alpha", "param": f"{a[0]}_{a[1]}_{a[2]}", "scenario": "orchid", "seed": sd, "algo": "AgriIMS", "alpha": a})

    cache_file = RESULTS_DIR / "raw_completed.pkl"
    if args.from_cache and cache_file.exists():
        print(f"Loading cached worker outputs from {cache_file}", flush=True)
        with open(cache_file, "rb") as f:
            completed = pickle.load(f)
    else:
        completed = []
        run_tasks = tasks
        if args.fill_missing and cache_file.exists():
            with open(cache_file, "rb") as f:
                completed = pickle.load(f)
            def _tkey(rec: dict) -> tuple:
                if rec.get("kind") == "sensitivity":
                    return ("sensitivity", rec.get("seed"), rec.get("tag"), rec.get("param"))
                return (rec.get("kind"), rec.get("scenario"), rec.get("algo"), rec.get("seed"))
            done_keys = {_tkey(r) for r in completed}
            run_tasks = [t for t in tasks if _tkey(t) not in done_keys]
            print(f"Loaded {len(completed)} cached records; running {len(run_tasks)} missing tasks...", flush=True)
        else:
            print(f"Total parallel tasks queued: {len(run_tasks)}", flush=True)
        if run_tasks:
            with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_worker_train_eval, t) for t in run_tasks]
                for idx, fut in enumerate(cf.as_completed(futs), 1):
                    res = fut.result()
                    completed.append(res)
                    if idx % 20 == 0 or idx == len(run_tasks):
                        print(f"Progress: {idx}/{len(run_tasks)} tasks finished ({time.perf_counter()-t_start:.1f}s)", flush=True)
            with open(cache_file, "wb") as f:
                pickle.dump(completed, f)
            print(f"Cached raw task outputs to {cache_file}", flush=True)

    # Also compute heuristic perturbations on Orchid test seeds for Exp 7d
    perturb_heuristics = {}
    for hname in ["RSSI-Hyst+FAO56", "LAI-Rule+FAO56", "VLC-only", "RF-only"]:
        p_nom, p_sol, p_dus = [], [], []
        for sd in TRAIN_SEEDS:
            p_nom.append(evaluate_controller(hname, AgriIMSEnv("orchid", sd + 100, split="test"), test_seeds=(sd + 100,)))
            p_sol.append(evaluate_controller(hname, AgriIMSEnv("orchid", sd + 100, solar_spike_prob=0.35, split="test"), test_seeds=(sd + 100,)))
            p_dus.append(evaluate_controller(hname, AgriIMSEnv("orchid", sd + 100, extra_loss_db=4.5, split="test"), test_seeds=(sd + 100,)))
        perturb_heuristics[hname] = {
            "nominal": summarize_records(p_nom, ["ds_pct", "offload_traffic_pct", "latency_ms", "yield_kg_m2"]),
            "solar_spike": summarize_records(p_sol, ["ds_pct", "offload_traffic_pct", "latency_ms", "yield_kg_m2"]),
            "dust_4p5db": summarize_records(p_dus, ["ds_pct", "offload_traffic_pct", "latency_ms", "yield_kg_m2"]),
        }

    # Aggregate results cleanly
    METRICS = [
        "ds_pct", "ds_unmasked_pct", "par_viol_pct",
        "offload_time_pct", "offload_traffic_pct", "rf_reduction_pct",
        "latency_ms", "yield_kg_m2", "daily_assim_rate", "water_prod_kg_m3",
        "energy_wh_per_step",
    ]

    def group_records(kind_list, scenario, algo):
        return [r for r in completed if r["kind"] in kind_list and r.get("scenario") == scenario and r.get("algo") == algo]

    # Exp 2 Orchid + Tomato
    orchid_order = NON_ML_BASELINES + MARL_ALGOS
    tomato_order = NON_ML_BASELINES + MARL_ALGOS

    exp2_orchid = {}
    for a in orchid_order:
        recs = group_records(("heuristic", "marl_main"), "orchid", a)
        exp2_orchid[a] = summarize_records(recs, METRICS)

    exp2_tomato = {}
    for a in tomato_order:
        recs = group_records(("heuristic", "marl_main"), "tomato", a)
        exp2_tomato[a] = summarize_records(recs, METRICS)

    def compute_significance(scenario: str, order: list[str]) -> list[dict]:
        """Compute pairwise Welch t-tests and Holm-Bonferroni adjusted p-values vs. AgriIMS."""
        agri_recs = group_records(("marl_main",), scenario, "AgriIMS")
        a_ds = [r["ds_pct"] for r in agri_recs]
        a_y = [r["yield_kg_m2"] for r in agri_recs]
        a_wp = [r["water_prod_kg_m3"] for r in agri_recs]
        out_sig = []
        for a in order:
            if a == "AgriIMS":
                continue
            recs = group_records(("heuristic", "marl_main"), scenario, a)
            _, p_ds = stats.ttest_ind(a_ds, [r["ds_pct"] for r in recs], equal_var=False)
            _, p_y = stats.ttest_ind(a_y, [r["yield_kg_m2"] for r in recs], equal_var=False)
            _, p_wp = stats.ttest_ind(a_wp, [r["water_prod_kg_m3"] for r in recs], equal_var=False)
            out_sig.append({
                "baseline": a,
                "delta_ds_pp": float(np.mean(a_ds) - np.mean([r["ds_pct"] for r in recs])),
                "p_ds_raw": float(p_ds),
                "delta_yield": float(np.mean(a_y) - np.mean([r["yield_kg_m2"] for r in recs])),
                "p_yield_raw": float(p_y),
                "p_wp_raw": float(p_wp),
            })
        adj_ds = holm_bonferroni([x["p_ds_raw"] for x in out_sig])
        adj_y = holm_bonferroni([x["p_yield_raw"] for x in out_sig])
        adj_wp = holm_bonferroni([x["p_wp_raw"] for x in out_sig])
        for i, item in enumerate(out_sig):
            item["p_ds_holm"] = adj_ds[i]
            item["p_yield_holm"] = adj_y[i]
            item["p_wp_holm"] = adj_wp[i]
        return out_sig

    agri_orchid = group_records(("marl_main",), "orchid", "AgriIMS")
    sig_list = compute_significance("orchid", orchid_order)
    sig_list_tomato = compute_significance("tomato", tomato_order)

    # Exp 4: Convergence curves + 7 Ablations
    curves = {}
    for a in MARL_ALGOS:
        recs = group_records(("marl_main",), "orchid", a)
        curves[a] = {}
        for ck in CURVE_CHECKPOINTS:
            vals = [r["curve"][ck] for r in recs if ck in r.get("curve", {})]
            curves[a][str(ck)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    for ab in ("w/o Curriculum", "w/o Reward Shaping"):
        recs = group_records(("ablation",), "orchid", ab)
        curves[ab] = {}
        for ck in CURVE_CHECKPOINTS:
            vals = [r["curve"][ck] for r in recs if ck in r.get("curve", {})]
            curves[ab][str(ck)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

    ablations = {
        "Full AgriIMS": exp2_orchid["AgriIMS"],
        "w/o Action Mask (Eval Unmasked)": summarize_records([r["unmasked_eval"] for r in agri_orchid], METRICS),
        "VDN (No Mixer)": exp2_orchid["VDN"],
    }
    for ab_name, _ in ablation_specs:
        ablations[ab_name] = summarize_records(group_records(("ablation",), "orchid", ab_name), METRICS)

    # Exp 5: Transfer
    exp5_transfer = {
        "Zero-shot (Orchid->Tomato)": summarize_records([r["transfer_zeroshot"] for r in agri_orchid], METRICS),
        "20-ep Fine-tune": summarize_records([r["transfer_finetune20"] for r in agri_orchid], METRICS),
        "Tomato Scratch (160 ep)": exp2_tomato["AgriIMS"],
        "Tomato RSSI-Hyst+FAO56": exp2_tomato["RSSI-Hyst+FAO56"],
    }

    # Exp 6: Diurnal
    diurnal = {}
    for a in ["AgriIMS", "MAPPO", "RSSI-Hyst+FAO56", "RF-only"]:
        recs = group_records(("heuristic", "marl_main"), "orchid", a)
        off_mat = np.array([r["diurnal_offload_pct"] for r in recs if "diurnal_offload_pct" in r])
        lat_mat = np.array([r["diurnal_latency_ms"] for r in recs if "diurnal_latency_ms" in r])
        diurnal[a] = {
            "hours": list(range(24)),
            "offload_mean_pct": np.mean(off_mat, axis=0).tolist(),
            "offload_std_pct": np.std(off_mat, axis=0, ddof=1).tolist(),
            "latency_mean_ms": np.mean(lat_mat, axis=0).tolist(),
            "latency_std_ms": np.std(lat_mat, axis=0, ddof=1).tolist(),
        }

    # Exp 7: Sensitivity & Perturbations
    sens_recs = [r for r in completed if r["kind"] == "sensitivity"]
    def agg_sens(tag, key_fn):
        groups = {}
        for r in sens_recs:
            if r["tag"] == tag:
                groups.setdefault(r["param"], []).append(key_fn(r))
        return {k: summarize_records(v, ["ds_pct", "offload_traffic_pct", "latency_ms", "yield_kg_m2", "water_prod_kg_m3"]) for k, v in groups.items()}

    density_agri = agg_sens("density", lambda r: r["agriims"])
    density_heur = agg_sens("density", lambda r: r["rssi_hyst"])
    # Include nominal 24f_48n from Exp 2 first 5 seeds
    density_agri["24f_48n"] = summarize_records([r for r in agri_orchid if r["seed"] in SENS_SEEDS], METRICS)
    density_heur["24f_48n"] = summarize_records([r for r in group_records(("heuristic",), "orchid", "RSSI-Hyst+FAO56") if r["seed"] in SENS_SEEDS], METRICS)

    gamma_sens = agg_sens("gamma", lambda r: r["agriims"])
    gamma_sens["0.90"] = summarize_records([r for r in agri_orchid if r["seed"] in SENS_SEEDS], METRICS)

    alpha_sens = agg_sens("alpha", lambda r: r["agriims"])
    alpha_sens["0.33_0.34_0.33"] = summarize_records([r for r in agri_orchid if r["seed"] in SENS_SEEDS], METRICS)

    perturb_agri = {
        "nominal": exp2_orchid["AgriIMS"],
        "solar_spike": summarize_records([r["perturb_solar"] for r in agri_orchid], ["ds_pct", "offload_traffic_pct", "latency_ms", "yield_kg_m2"]),
        "dust_4p5db": summarize_records([r["perturb_dust"] for r in agri_orchid], ["ds_pct", "offload_traffic_pct", "latency_ms", "yield_kg_m2"]),
    }

    # Exp 8: CPU inference benchmark + Multi-cell scaling + Datasheet hardware projections
    m_bench = MultiAgentLearner("AgriIMS", seed=101)
    cpu_bench = next((r["cpu_benchmark"] for r in agri_orchid if "cpu_benchmark" in r), None) or m_bench.benchmark_inference(n_iters=10000)
    cell_scaling = []
    for n_cells in [1, 2, 5, 10]:
        dummy_obs = [np.ones((1, 15), dtype=np.float64) * 0.5 for _ in range(4)]
        t0 = time.perf_counter_ns()
        iters = 500
        for _ in range(iters):
            for _ in range(n_cells):
                for qn, o in zip(m_bench.q_nets, dummy_obs):
                    qn.forward(o)
        ms_per_cycle = ((time.perf_counter_ns() - t0) / 1e6) / iters
        cell_scaling.append({
            "n_cells": n_cells,
            "area_m2": n_cells * 500,
            "n_nodes": n_cells * 48,
            "measured_cpu_cycle_ms": float(ms_per_cycle),
            "budget_utilization_pct_3600s": float(100.0 * (ms_per_cycle / 1000.0) / 3600.0),
        })

    exp8_compute = {
        "host": {
            "python": platform.python_version(),
            "cpu": platform.processor(),
            "os": platform.platform(),
        },
        "measured_cpu": cpu_bench,
        "footprint": {
            "weights_fp32_kb": cpu_bench["weights_fp32_kb"],
            "runtime_rss_per_agent_mb_estimate": 2.1,
            "runtime_rss_4agents_mb_estimate": 8.4,
            "control_interval_s": 3600,
        },
        "cell_scaling": cell_scaling,
        "datasheet_edge_projections": [
            {"sku": "Raspberry Pi 4B (4 GB)", "peak_flops_gflops": 13.5, "tdp_w": 6.5, "runtime_ram_mb": 4000, "note": "Datasheet-bounded projection; 8.4 MB policy < 0.25% RAM"},
            {"sku": "NVIDIA Jetson Orin Nano (8 GB)", "peak_int8_tops": 40.0, "tdp_w": 15.0, "runtime_ram_mb": 8192, "note": "Datasheet-bounded target edge SKU; >=1e6x compute headroom per hourly step"},
            {"sku": "NVIDIA Jetson AGX Orin (32 GB)", "peak_int8_tops": 200.0, "tdp_w": 40.0, "runtime_ram_mb": 32768, "note": "Datasheet-bounded multi-hectare hub SKU (>=10 cells)"},
        ],
    }

    # Assemble master JSON
    master = {
        "metadata": {
            "train_seeds": TRAIN_SEEDS,
            "test_seeds": list(TEST_SEEDS),
            "sensitivity_seeds": SENS_SEEDS,
            "nominal_alpha_weights": [0.33, 0.34, 0.33],
            "representative_days": 10,
            "steps_per_episode": 240,
            "yield_unit": "kg/m^2 (90-day seasonal-equivalent fresh-mass crop-cycle proxy)",
            "daily_assim_unit": "assimilated dry-mass proxy units per representative day (env.biomass / 10)",
            "energy_unit": "Wh/step (mean total_energy_wh / 240 hourly steps)",
            "total_runtime_s": round(time.perf_counter() - t_start, 2),
        },
        "exp1_channel": exp1,
        "exp2_orchid": exp2_orchid,
        "exp2_tomato": exp2_tomato,
        "exp2_significance_orchid": sig_list,
        "exp2_significance_tomato": sig_list_tomato,
        "exp4_curves": curves,
        "exp4_ablations": ablations,
        "exp5_transfer": exp5_transfer,
        "exp6_diurnal": diurnal,
        "exp7_density": {"agriims": density_agri, "rssi_hyst": density_heur},
        "exp7_gamma": gamma_sens,
        "exp7_alpha": alpha_sens,
        "exp7_perturbations": {"AgriIMS": perturb_agri, **perturb_heuristics},
        "exp8_compute": exp8_compute,
    }

    with open(RESULTS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    # Save per-seed CSV for main controllers + ablations
    csv_rows = [r for r in completed if r["kind"] in ("heuristic", "marl_main", "ablation")]
    fieldnames = ["kind", "scenario", "algo", "seed", "ds_pct", "ds_unmasked_pct", "par_viol_pct",
                  "offload_time_pct", "offload_traffic_pct", "rf_reduction_pct", "latency_ms",
                  "yield_kg_m2", "daily_assim_rate", "water_prod_kg_m3", "energy_wh_per_step"]
    with open(RESULTS_DIR / "per_seed_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in sorted(csv_rows, key=lambda x: (x["kind"], x["scenario"], x["algo"], x["seed"])):
            w.writerow({k: round(r[k], 4) if isinstance(r[k], float) else r[k] for k in fieldnames})

    # Write Markdown Summary for verification & manuscript authoring
    lines = [
        "# AgriIMS Experiment Results Summary (10-Seed Train/Test Split)",
        "",
        f"Total wall-clock runtime: {master['metadata']['total_runtime_s']:.1f}s (`workers={args.workers}`)",
        "",
        "Notes on units & nominal configuration:",
        "- Nominal reward weights: `alpha = (0.33, 0.34, 0.33)`.",
        "- **Yield (`kg/m^2`)**: 90-day seasonal-equivalent fresh-mass crop-cycle proxy (`yield_scale * biomass / (10 * n_days_rep)`), paired with **Daily Assim.** (`env.biomass / 10` assimilated dry-mass proxy units per representative day across the 10-day / 240-h episode).",
        "- **Energy (`Wh/step`)**: Mean simulated energy consumption per hourly step (`env.total_energy_wh / 240`).",
        "",
        "## Exp 1: VLC Channel Crossover (SNR_min < 10 dB)",
        f"- Orchid nominal (RH=80%, Solar=500 W/m²): crossover LAI = {exp1['orchid']['crossover_lai_min_snr_nominal']}",
        f"- Orchid stressed (RH=90%, Solar=800 W/m²): crossover LAI = {exp1['orchid']['crossover_lai_min_snr_stress']}",
        f"- Tomato nominal (RH=70%, Solar=400 W/m²): crossover LAI = {exp1['tomato']['crossover_lai_min_snr_nominal']}",
        f"- Tomato stressed (RH=82%, Solar=750 W/m²): crossover LAI = {exp1['tomato']['crossover_lai_min_snr_stress']}",
        "",
        "## Exp 2: Orchid Held-Out Test Comparison (n=10 seeds)",
        "| Controller | DS (%) | Offload Time (%) | Offload Traffic (%) | RF Red. (%) | Latency (ms) | Seasonal Yield (kg/m², 90-d eq.) | Daily Assim. (/d) | WP (kg/m³) | Energy (Wh/step) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in orchid_order:
        d = exp2_orchid[a]
        lines.append(
            f"| {a} | {d['ds_pct']['mean']:.1f} ± {d['ds_pct']['std']:.1f} | "
            f"{d['offload_time_pct']['mean']:.1f} | {d['offload_traffic_pct']['mean']:.1f} ± {d['offload_traffic_pct']['std']:.1f} | "
            f"{d['rf_reduction_pct']['mean']:.1f} | {d['latency_ms']['mean']:.1f} | "
            f"{d['yield_kg_m2']['mean']:.2f} ± {d['yield_kg_m2']['std']:.2f} | "
            f"{d['daily_assim_rate']['mean']:.2f} | {d['water_prod_kg_m3']['mean']:.2f} | "
            f"{d['energy_wh_per_step']['mean']:.3f} ± {d['energy_wh_per_step']['std']:.3f} |"
        )
    lines += [
        "",
        "## Exp 2 Significance (Welch's t-test, Holm-Bonferroni adjusted vs. AgriIMS)",
        "| Baseline | ΔDS (pp) | p_DS (Holm) | ΔYield | p_Yield (Holm) | p_WP (Holm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sig_list:
        lines.append(f"| {s['baseline']} | {s['delta_ds_pp']:+.1f} | {s['p_ds_holm']:.3e} | {s['delta_yield']:+.2f} | {s['p_yield_holm']:.3e} | {s['p_wp_holm']:.3e} |")

    lines += [
        "",
        "## Exp 3: Tomato Held-Out Test Comparison (n=10 seeds)",
        "| Controller | DS (%) | Offload Time (%) | Offload Traffic (%) | RF Red. (%) | Latency (ms) | Seasonal Yield (kg/m², 90-d eq.) | Daily Assim. (/d) | WP (kg/m³) | Energy (Wh/step) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in tomato_order:
        d = exp2_tomato[a]
        lines.append(
            f"| {a} | {d['ds_pct']['mean']:.1f} ± {d['ds_pct']['std']:.1f} | "
            f"{d['offload_time_pct']['mean']:.1f} | {d['offload_traffic_pct']['mean']:.1f} ± {d['offload_traffic_pct']['std']:.1f} | "
            f"{d['rf_reduction_pct']['mean']:.1f} | {d['latency_ms']['mean']:.1f} | "
            f"{d['yield_kg_m2']['mean']:.1f} ± {d['yield_kg_m2']['std']:.1f} | "
            f"{d['daily_assim_rate']['mean']:.2f} | {d['water_prod_kg_m3']['mean']:.1f} | "
            f"{d['energy_wh_per_step']['mean']:.3f} ± {d['energy_wh_per_step']['std']:.3f} |"
        )
    lines += [
        "",
        "## Exp 3 Significance on Tomato (Welch's t-test, Holm-Bonferroni adjusted vs. AgriIMS)",
        "| Baseline | ΔDS (pp) | p_DS (Holm) | ΔYield | p_Yield (Holm) | p_WP (Holm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sig_list_tomato:
        lines.append(f"| {s['baseline']} | {s['delta_ds_pp']:+.1f} | {s['p_ds_holm']:.3e} | {s['delta_yield']:+.2f} | {s['p_yield_holm']:.3e} | {s['p_wp_holm']:.3e} |")

    lines += [
        "",
        "## Exp 4: Ablations on Orchid (n=10 seeds)",
        "| Variant | DS (%) | PAR Viol. (%) | Offload Traffic (%) | Seasonal Yield (kg/m², 90-d eq.) | Energy (Wh/step) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, d in ablations.items():
        lines.append(
            f"| {k} | {d['ds_pct']['mean']:.1f} ± {d['ds_pct']['std']:.1f} | "
            f"{d['par_viol_pct']['mean']:.1f} | {d['offload_traffic_pct']['mean']:.1f} | "
            f"{d['yield_kg_m2']['mean']:.2f} | {d['energy_wh_per_step']['mean']:.3f} |"
        )

    lines += [
        "",
        "## Exp 5: Orchid -> Tomato Transfer (n=10 seeds)",
        "| Regime | DS (%) | Offload Traffic (%) | Seasonal Yield (kg/m², 90-d eq.) | WP (kg/m³) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, d in exp5_transfer.items():
        lines.append(f"| {k} | {d['ds_pct']['mean']:.1f} ± {d['ds_pct']['std']:.1f} | {d['offload_traffic_pct']['mean']:.1f} | {d['yield_kg_m2']['mean']:.1f} | {d['water_prod_kg_m3']['mean']:.1f} |")

    lines += [
        "",
        "## Exp 7d: Optical Perturbations (DS %)",
        "| Controller | Nominal | Solar Spikes (p=0.35) | Dust Fouling (+4.5 dB) |",
        "|---|---:|---:|---:|",
    ]
    for ctrl in ["AgriIMS", "RSSI-Hyst+FAO56", "LAI-Rule+FAO56", "VLC-only", "RF-only"]:
        p = master["exp7_perturbations"][ctrl]
        lines.append(f"| {ctrl} | {p['nominal']['ds_pct']['mean']:.1f} | {p['solar_spike']['ds_pct']['mean']:.1f} | {p['dust_4p5db']['ds_pct']['mean']:.1f} |")

    lines += [
        "",
        "## Exp 8: Measured CPU Inference Benchmark (10,000 passes)",
        f"- Total params (4 agents): {cpu_bench['total_params']:,}",
        f"- FLOPs / cycle: {cpu_bench['flops_per_cycle']:,}",
        f"- FP32 weights: {cpu_bench['weights_fp32_kb']:.2f} KB",
        f"- Latency p50 / p95 / p99: {cpu_bench['p50_ms']:.4f} / {cpu_bench['p95_ms']:.4f} / {cpu_bench['p99_ms']:.4f} ms",
    ]

    with open(RESULTS_DIR / "results_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved results to", RESULTS_DIR, flush=True)


if __name__ == "__main__":
    main()

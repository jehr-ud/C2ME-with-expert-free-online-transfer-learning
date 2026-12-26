import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments" / "results" / "efontl"
OUT = ROOT / "analysis" / "baseline_efontl"
DATA = OUT / "data"
FIG = OUT / "figures"
REPORTS = OUT / "reports"
RNG = np.random.default_rng(20261226)

RUNS = {
    "CartPole": [
        "CartPole-v1_EF-OnTL_seed7_cart-pole_params_json_20261224T015512Z",
        "CartPole-v1_EF-OnTL_seed21_cart-pole_params_json_20261224T031139Z",
        "CartPole-v1_EF-OnTL_seed42_cart-pole_params_json_20261224T033043Z",
        "CartPole-v1_EF-OnTL_seed84_cart-pole_params_json_20261224T035042Z",
        "CartPole-v1_EF-OnTL_seed123_cart-pole_params_json_20261224T040611Z",
    ],
    "MsPacman": [
        "ALE_MsPacman-v5_EF-OnTL_seed7_pacman_params_json_20261224T042956Z",
        "ALE_MsPacman-v5_EF-OnTL_seed21_pacman_params_json_20261224T060153Z",
        "ALE_MsPacman-v5_EF-OnTL_seed42_pacman_params_json_20261224T073627Z",
        "ALE_MsPacman-v5_EF-OnTL_seed84_pacman_params_json_20261224T090917Z",
        "ALE_MsPacman-v5_EF-OnTL_seed123_pacman_params_json_20261224T104401Z",
    ],
}

COLORS = {"CartPole": "#1f77b4", "MsPacman": "#d95f02"}


def load():
    out = {}
    for env, rids in RUNS.items():
        items = []
        for rid in rids:
            d = BASE / rid
            items.append({
                "run_id": rid,
                "seed": int(pd.read_csv(d / "run_summary.csv").iloc[0]["seed"]),
                "ep": pd.read_csv(d / "episodes.csv"),
                "ss": pd.read_csv(d / "source_selection.csv"),
                "te": pd.read_csv(d / "transfer_events.csv"),
                "rs": pd.read_csv(d / "run_summary.csv").iloc[0].to_dict(),
            })
        out[env] = items
    return out


def desc(x, n_boot=10000):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n == 0:
        return {"n": 0}
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    q25, q75 = np.percentile(x, [25, 75])
    if n > 1:
        idx = RNG.integers(0, n, size=(n_boot, n))
        means = x[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
    else:
        lo, hi = float(x[0]), float(x[0])
    return {
        "n": n,
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "std": sd,
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def paired_effect(d, n_boot=10000):
    d = np.asarray(pd.Series(d).dropna(), dtype=float)
    n = len(d)
    if n < 2:
        return {"n": n, "mean_diff": float(d.mean()) if n else np.nan}
    sd = float(np.std(d, ddof=1))
    dz = float(d.mean() / sd) if sd > 0 else 0.0
    j = 1 - 3 / (4 * n - 1)
    idx = RNG.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean_diff": float(d.mean()),
        "std_diff": sd,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "cohens_dz": dz,
        "hedges_gz": float(j * dz),
    }


def fmt(v, digits=2):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if 0 < abs(v) < 0.01:
            return f"{v:.3e}"
        return f"{v:.{digits}f}"
    return str(v)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=180)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def run_level_tables(data):
    run_rows, agent_rows, curve_rows, seed_curve_rows = [], [], [], []
    cand_rows, corr_rows, event_rows, source_count_rows = [], [], [], []
    for env, items in data.items():
        for it in items:
            rid, seed, ep, ss, te, rs = it["run_id"], it["seed"], it["ep"], it["ss"], it["te"], it["rs"]
            r = ep.groupby("episode")["episode_reward"].mean().reset_index()
            r["smoothed50"] = r["episode_reward"].rolling(50, min_periods=1).mean()
            r["run_id"] = rid
            r["environment"] = env
            r["seed"] = seed
            curve_rows.extend(r.to_dict("records"))

            ea = ep.sort_values(["agent_id", "episode"]).copy()
            ea["smoothed50"] = ea.groupby("agent_id")["episode_reward"].transform(lambda s: s.rolling(50, min_periods=1).mean())
            ea["run_id"] = rid
            ea["environment"] = env
            seed_curve_rows.extend(ea[["run_id", "environment", "seed", "agent_id", "episode", "episode_reward", "smoothed50", "average_uncertainty"]].to_dict("records"))

            first200 = ep[ep.episode < 200]["episode_reward"]
            last100 = ep[ep.episode >= 1700]["episode_reward"]
            last200 = ep[ep.episode >= 1600]["episode_reward"]
            bins = ep.groupby(ep.episode // 100)["episode_reward"].mean()
            slope = float(np.polyfit(bins.index.to_numpy(), bins.to_numpy(), 1)[0]) if len(bins) > 1 else np.nan
            applied = te[te.transfer_status == "applied"]
            skipped = te[te.transfer_status != "applied"]
            ss2 = ss.copy()
            ss2["estimated_quality_rank"] = ss2.groupby("transfer_event_id")["source_uncertainty"].rank(method="first")
            ss2["observed_quality_rank"] = ss2["source_rank"]
            ss2["rank_gap_observed_minus_estimated"] = ss2["observed_quality_rank"] - ss2["estimated_quality_rank"]
            ss2["metric_scope"] = "algo:source_uncertainty,estimated_quality_rank; eval:source_recent_reward,observed_quality_rank"
            ss2["environment"] = env
            sel = ss2[ss2.is_selected_source].copy()
            cand_rows.extend(ss2.to_dict("records"))
            rho_s = float(ss2["source_uncertainty"].corr(ss2["source_recent_reward"], method="spearman"))
            rho_p = float(ss2["source_uncertainty"].corr(ss2["source_recent_reward"], method="pearson"))
            corr_rows.append({
                "run_id": rid, "environment": env, "seed": seed,
                "eval_spearman_uncertainty_recent_reward": rho_s,
                "eval_pearson_uncertainty_recent_reward": rho_p,
                "n_candidate_rows": len(ss2),
            })
            for eid, g in te.groupby("transfer_event_id"):
                ap = g[g.transfer_status == "applied"]
                event_rows.append({
                    "run_id": rid, "environment": env, "seed": seed,
                    "transfer_event_id": eid, "episode": int(g.episode.iloc[0]),
                    "algo_status": str(g.transfer_status.iloc[0]),
                    "algo_n_applications": len(ap),
                    "algo_source_agent_id": ap.source_agent_id.iloc[0] if len(ap) else np.nan,
                    "algo_available_experiences": float(ap.available_experiences.mean()) if len(ap) else 0.0,
                    "algo_requested_experiences": float(ap.requested_experiences.mean()) if len(ap) else 0.0,
                    "algo_selected_experiences": float(ap.selected_experiences.mean()) if len(ap) else 0.0,
                    "algo_learned_experiences_sum": float(ap.learned_experiences.sum()) if len(ap) else 0.0,
                    "algo_returned_candidates_count": float(ap.returned_candidates_count.mean()) if len(ap) else 0.0,
                })
            sc = sel.groupby("candidate_agent_id").size().to_dict()
            for aid in range(5):
                source_count_rows.append({
                    "run_id": rid, "environment": env, "seed": seed,
                    "algo_source_agent_id": aid,
                    "algo_selection_count": int(sc.get(aid, 0)),
                })
            run_rows.append({
                "run_id": rid, "environment": env, "seed": seed,
                "eval_mean_reward_all": float(ep.episode_reward.mean()),
                "eval_median_reward_all": float(ep.episode_reward.median()),
                "eval_std_reward_all": float(ep.episode_reward.std(ddof=1)),
                "eval_mean_reward_first200": float(first200.mean()),
                "eval_mean_reward_last100": float(last100.mean()),
                "eval_median_reward_last100": float(last100.median()),
                "eval_mean_reward_last200": float(last200.mean()),
                "eval_median_reward_last200": float(last200.median()),
                "eval_std_reward_last200": float(last200.std(ddof=1)),
                "eval_learning_delta_last200_minus_first200": float(last200.mean() - first200.mean()),
                "eval_slope_reward_per_100ep": slope,
                "eval_mean_average_uncertainty_all": float(ep.average_uncertainty.mean()),
                "eval_mean_average_uncertainty_last200": float(ep[ep.episode >= 1600].average_uncertainty.mean()),
                "algo_transfer_event_checks": int(te.transfer_event_id.nunique()),
                "algo_applied_event_checks": int(applied.transfer_event_id.nunique()),
                "algo_skipped_event_checks": int(skipped.transfer_event_id.nunique()),
                "algo_transfer_applications": len(applied),
                "algo_available_experiences_per_application": float(applied.available_experiences.mean()) if len(applied) else 0.0,
                "algo_requested_experiences_per_application": float(applied.requested_experiences.mean()) if len(applied) else 0.0,
                "algo_learned_experiences_total": float(applied.learned_experiences.sum()),
                "eval_selected_source_mean_recent_reward": float(sel.source_recent_reward.mean()),
                "eval_selected_source_mean_reward_rank": float(sel.source_rank.mean()),
                "eval_selected_source_top1_reward_rank_rate": float((sel.source_rank == 1).mean()),
                "eval_selected_source_mean_uncertainty_rank": float(sel.estimated_quality_rank.mean()) if "estimated_quality_rank" in sel else 1.0,
                "eval_corr_spearman_uncertainty_reward": rho_s,
                "wall_clock_seconds": float(rs["wall_clock_seconds"]),
                "total_environment_steps": int(rs["total_environment_steps"]),
            })
            for aid, g in ep.groupby("agent_id"):
                a_first = g[g.episode < 200]["episode_reward"]
                a_last100 = g[g.episode >= 1700]["episode_reward"]
                a_last200 = g[g.episode >= 1600]["episode_reward"]
                abins = g.groupby(g.episode // 100)["episode_reward"].mean()
                aslope = float(np.polyfit(abins.index.to_numpy(), abins.to_numpy(), 1)[0])
                agent_rows.append({
                    "run_id": rid, "environment": env, "seed": seed, "agent_id": int(aid),
                    "eval_mean_reward_all": float(g.episode_reward.mean()),
                    "eval_median_reward_all": float(g.episode_reward.median()),
                    "eval_mean_reward_first200": float(a_first.mean()),
                    "eval_mean_reward_last100": float(a_last100.mean()),
                    "eval_median_reward_last100": float(a_last100.median()),
                    "eval_mean_reward_last200": float(a_last200.mean()),
                    "eval_median_reward_last200": float(a_last200.median()),
                    "eval_std_reward_last200": float(a_last200.std(ddof=1)),
                    "eval_learning_delta_last200_minus_first200": float(a_last200.mean() - a_first.mean()),
                    "eval_slope_reward_per_100ep": aslope,
                    "eval_mean_average_uncertainty_all": float(g.average_uncertainty.mean()),
                    "eval_mean_average_uncertainty_last200": float(g[g.episode >= 1600].average_uncertainty.mean()),
                })
    frames = {
        "run_level_summary.csv": pd.DataFrame(run_rows),
        "agent_run_level.csv": pd.DataFrame(agent_rows),
        "fig01_learning_curves.csv": pd.DataFrame(curve_rows),
        "fig02_seed_curves.csv": pd.DataFrame(seed_curve_rows),
        "candidate_source_selection.csv": pd.DataFrame(cand_rows),
        "uncertainty_reward_correlation.csv": pd.DataFrame(corr_rows),
        "transfer_event_summary.csv": pd.DataFrame(event_rows),
        "source_selection_frequency.csv": pd.DataFrame(source_count_rows),
    }
    ar = frames["agent_run_level.csv"]
    run_mean = ar.groupby("run_id")["eval_mean_reward_last200"].transform("mean")
    ar["eval_last200_minus_run_mean"] = ar["eval_mean_reward_last200"] - run_mean
    frames["agent_run_level.csv"] = ar
    for name, df in frames.items():
        df.to_csv(DATA / name, index=False)
    return frames


def aggregate_tables(frames):
    rl = frames["run_level_summary.csv"]
    ar = frames["agent_run_level.csv"]
    metric_cols = [c for c in rl.columns if c.startswith(("eval_", "algo_", "wall_", "total_"))]
    agg_rows = []
    for env, g in rl.groupby("environment"):
        for c in metric_cols:
            s = desc(g[c])
            agg_rows.append({
                "environment": env, "metric": c, "unit": "run", "n_runs": s["n"],
                "mean": s["mean"], "median": s["median"], "std": s["std"],
                "q25": s["q25"], "q75": s["q75"], "iqr": s["iqr"],
                "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"],
                "run_ids": ";".join(g.run_id),
            })
    pd.DataFrame(agg_rows).to_csv(DATA / "aggregate_stats.csv", index=False)

    prog_rows = []
    for env, g in rl.groupby("environment"):
        eff = paired_effect(g["eval_learning_delta_last200_minus_first200"])
        prog_rows.append({"environment": env, "comparison": "last200_mean_minus_first200_mean", "unit": "run", **eff, "run_ids": ";".join(g.run_id)})
    pd.DataFrame(prog_rows).to_csv(DATA / "learning_progression_effect.csv", index=False)

    eff_rows = []
    for env, g in ar.groupby("environment"):
        for aid, ga in g.groupby("agent_id"):
            eff = paired_effect(ga["eval_last200_minus_run_mean"])
            eff_rows.append({"environment": env, "agent_id": int(aid), "comparison": "agent_last200_minus_run_mean_last200", "unit": "run", **eff, "run_ids": ";".join(ga.run_id)})
    pd.DataFrame(eff_rows).to_csv(DATA / "agent_effects.csv", index=False)
    return pd.DataFrame(agg_rows), pd.DataFrame(prog_rows), pd.DataFrame(eff_rows)


def make_figures(frames):
    curve = frames["fig01_learning_curves.csv"]
    seed_curve = frames["fig02_seed_curves.csv"]
    ar = frames["agent_run_level.csv"]
    rl = frames["run_level_summary.csv"]
    cand = frames["candidate_source_selection.csv"]
    freq = frames["source_selection_frequency.csv"]
    ev = frames["transfer_event_summary.csv"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, env in zip(axes, RUNS):
        g = curve[curve.environment == env]
        piv = g.pivot(index="episode", columns="run_id", values="smoothed50")
        m = piv.mean(axis=1)
        sd = piv.std(axis=1)
        ax.plot(m.index, m.values, color=COLORS[env], lw=2, label="Media entre 5 semillas")
        ax.fill_between(m.index, (m - sd).values, (m + sd).values, color=COLORS[env], alpha=0.2, label="DE entre semillas")
        ax.axvline(600, color="k", ls="--", lw=1, alpha=0.6, label="ep 600 (inicio transferencia)")
        ax.set_title(f"{env}: curva de aprendizaje (media por semilla, suavizado 50 eps)")
        ax.set_xlabel("Episodio")
        ax.set_ylabel("Recompensa por episodio")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    save(fig, "fig01_learning_curves_by_env")

    for env in RUNS:
        fig, axes = plt.subplots(1, 5, figsize=(17, 3.2), sharey=True)
        g = seed_curve[seed_curve.environment == env]
        for ax, seed in zip(axes, sorted(g.seed.unique())):
            gs = g[g.seed == seed]
            for aid, ga in gs.groupby("agent_id"):
                ax.plot(ga.episode, ga.smoothed50, lw=1, alpha=0.75, label=f"A{aid}")
            ax.axvline(600, color="k", ls="--", lw=0.8, alpha=0.5)
            ax.set_title(f"seed {seed}")
            ax.set_xlabel("Episodio")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Recompensa (media móvil 50 eps)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=5, fontsize=8)
        fig.suptitle(f"{env}: curvas individuales por semilla y agente", y=1.03)
        save(fig, f"fig02_seed_curves_{env.lower()}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    agent_summary = ar.groupby(["environment", "agent_id"])["eval_mean_reward_last200"].agg(["mean", "std"]).reset_index()
    for ax, env in zip(axes, RUNS):
        g = agent_summary[agent_summary.environment == env]
        ax.bar(g.agent_id, g["mean"], yerr=g["std"], capsize=4, color=COLORS[env], alpha=0.8)
        ax.set_title(f"{env}: recompensa últimos 200 eps por agente")
        ax.set_xlabel("Agente")
        ax.set_ylabel("Media ± DE entre 5 semillas")
        ax.set_xticks(range(5))
        ax.grid(axis="y", alpha=0.3)
    save(fig, "fig03_agent_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, env in zip(axes, RUNS):
        g = ar[ar.environment == env]
        data_box = [g[g.agent_id == aid]["eval_mean_reward_last200"].values for aid in range(5)]
        ax.boxplot(data_box, tick_labels=[f"A{i}" for i in range(5)], showmeans=True)
        run_means = rl[rl.environment == env]["eval_mean_reward_last200"].values
        ax.scatter(np.arange(1, 6), np.full(5, np.nanmean(run_means)), color="red", marker="D", s=24, label="Media de medias de run")
        ax.set_title(f"{env}: distribución de recompensa final (últimos 200 eps)")
        ax.set_ylabel("Recompensa media por agente en últimos 200 eps")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, "fig04_final_reward_distributions")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, env in zip(axes, RUNS):
        sel = cand[(cand.environment == env) & cand.is_selected_source]
        counts = sel.source_rank.value_counts().reindex(range(1, 6), fill_value=0)
        ax.bar(counts.index, counts.values, color=COLORS[env], alpha=0.85)
        ax.axvline(1, color="k", ls="--", lw=1, alpha=0.6)
        ax.set_title(f"{env}: ranking observado de la fuente seleccionada")
        ax.set_xlabel("Rank de recompensa reciente (1 = mejor; solo evaluación)")
        ax.set_ylabel("Frecuencia (30 selecciones = 5 runs × 6 eventos)")
        ax.set_xticks(range(1, 6))
        ax.grid(axis="y", alpha=0.3)
    save(fig, "fig05_source_ranking")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    corr = pd.read_csv(DATA / "uncertainty_reward_correlation.csv")
    for ax, env in zip(axes, RUNS):
        g = cand[cand.environment == env]
        rho = corr[corr.environment == env]["eval_spearman_uncertainty_recent_reward"].mean()
        ax.scatter(g.source_uncertainty, g.source_recent_reward, c=g.is_selected_source.map({False: "lightgrey", True: COLORS[env]}), s=14, alpha=0.7)
        ax.set_title(f"{env}: incertidumbre vs recompensa reciente (ρ media={rho:.2f})")
        ax.set_xlabel("Algo: source_uncertainty (SS)")
        ax.set_ylabel("Eval: source_recent_reward")
        ax.grid(alpha=0.3)
    save(fig, "fig06_uncertainty_vs_reward")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, env in zip(axes, RUNS):
        g = freq[freq.environment == env].groupby("algo_source_agent_id")["algo_selection_count"].sum().reindex(range(5), fill_value=0)
        ax.bar(g.index, g.values, color=COLORS[env], alpha=0.85)
        ax.set_title(f"{env}: frecuencia de selección de fuente")
        ax.set_xlabel("Agente fuente")
        ax.set_ylabel("Selecciones (5 runs × 6 eventos)")
        ax.set_xticks(range(5))
        ax.grid(axis="y", alpha=0.3)
    save(fig, "fig07_source_selection_frequency")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, env in zip(axes, RUNS):
        g = ev[ev.environment == env]
        status = g.algo_status.value_counts()
        ap = g[g.algo_status == "applied"]
        ax.bar([0, 1], [status.get("applied", 0), status.get("skipped_no_teacher", 0)], color=[COLORS[env], "grey"], alpha=0.85, label="Chequeos de evento")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Aplicados", "Omitidos (sin teacher)"])
        ax.set_ylabel("Número de chequeos (5 runs × 8 = 40)")
        ax.set_title(f"{env}: transferencias aplicadas vs omitidas")
        ax2 = ax.twinx()
        ax2.plot([0], [ap.algo_learned_experiences_sum.sum() / 5], "o", color="k", label="Experiencias aprendidas / run")
        ax2.set_ylabel("Experiencias aprendidas por run (inferidas)", color="k")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    save(fig, "fig08_transfer_summary")


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_reports(frames, agg, prog, eff):
    rl = frames["run_level_summary.csv"]
    ar = frames["agent_run_level.csv"]
    cand = frames["candidate_source_selection.csv"]
    freq = frames["source_selection_frequency.csv"]
    ev = frames["transfer_event_summary.csv"]
    corr = frames["uncertainty_reward_correlation.csv"]

    metrics = ["eval_mean_reward_all", "eval_median_reward_all", "eval_mean_reward_last100", "eval_mean_reward_last200", "eval_slope_reward_per_100ep", "eval_mean_average_uncertainty_last200"]
    sub = agg[agg.metric.isin(metrics)][["environment", "metric", "mean", "median", "std", "iqr", "ci95_low", "ci95_high"]]
    sel = cand[cand.is_selected_source]
    ss_tbl = []
    for env in RUNS:
        s = sel[sel.environment == env]
        ss_tbl.append({
            "environment": env,
            "selecciones": len(s),
            "rank_observado_medio": float(s.source_rank.mean()),
            "rank_observado_mediana": float(s.source_rank.median()),
            "top1_recompensa_reciente": float((s.source_rank == 1).mean()),
            "ultimo_rank_recompensa": float((s.source_rank == 5).mean()),
            "brecha_media_observado_menos_estimado": float(s.rank_gap_observed_minus_estimated.mean()),
            "spearman_incertidumbre_recompensa_medio": float(corr[corr.environment == env].eval_spearman_uncertainty_recent_reward.mean()),
        })
    freq_pivot = freq.groupby(["environment", "algo_source_agent_id"])["algo_selection_count"].sum().reset_index().pivot(index="algo_source_agent_id", columns="environment", values="algo_selection_count").reset_index()

    tech = [
        "# Informe técnico del baseline EF-OnTL",
        "",
        "Baseline congelado de 10 ejecuciones (5 CartPole-v1 + 5 ALE/MsPacman-v5), semillas `7,21,42,84,123`, configuración original efectiva, 1800 episodios, 5 agentes, TF=200, TS=600, TB=5000, dispositivo `cpu`.",
        "Procedencia completa: `reports/reproducibilidad_baseline.md`, `data/provenance_runs.csv`.",
        "",
        "## 1. Aprendizaje por entorno",
        "",
        "Las semillas se tratan como unidades experimentales independientes (n=5 por entorno); los episodios dentro de una misma ejecución no se usan como observaciones independientes para inferencia.",
        "",
        "### 1.1 Resumen por ejecución",
        "",
        md_table(rl[["environment", "seed", "eval_mean_reward_all", "eval_median_reward_all", "eval_mean_reward_first200", "eval_mean_reward_last100", "eval_mean_reward_last200", "eval_slope_reward_per_100ep", "total_environment_steps"]]),
        "",
        "### 1.2 Agregados por entorno (n=5 ejecuciones, IC 95% bootstrap sobre semillas)",
        "",
        md_table(sub),
        "",
        "### 1.3 Rendimiento por agente (últimos 200 episodios; valores por semilla y agente)",
        "",
        md_table(ar.groupby(["environment", "agent_id"])["eval_mean_reward_last200"].agg(["mean", "median", "std"]).reset_index()),
        "",
        "## 2. Transferencia: métricas del algoritmo frente a métricas de evaluación",
        "",
        "- **Métricas del algoritmo (producidas por EF-OnTL)**: `source_uncertainty`, `estimated_quality_rank` (rango ascendente de incertidumbre; la SS `avg_uncertainty` eligió siempre rango 1 en los 60 eventos aplicados), `algo_available_experiences`, `algo_requested_experiences`, `algo_selected_experiences`, `algo_learned_experiences` (inferidas según la regla original, `learn_from_samples` no devuelve valor), `algo_status`, `algo_source_agent_id`, `algo_selection_count`.",
        "- **Métricas de evaluación (observacionales, NO usadas por la SS)**: `source_recent_reward` (media de los últimos `evaluation_range=5` episodios de cada agente), `source_rank` (rango descendente de recompensa reciente, 1=mejor), `observed_quality_rank`, `rank_gap_observed_minus_estimated` y todas las recompensas de `episodes.csv`.",
        "",
        "### 2.1 Eventos y volúmenes",
        "",
        md_table(rl[["environment", "seed", "algo_transfer_event_checks", "algo_applied_event_checks", "algo_skipped_event_checks", "algo_transfer_applications", "algo_available_experiences_per_application", "algo_requested_experiences_per_application", "algo_learned_experiences_total"]]),
        "",
        "Los 2 chequeos omitidos por entorno y semilla ocurren en eps 200 y 400 (`skipped_no_teacher`, antes de `ep_start_sharing=600`). En los 6 eventos aplicados (eps 600..1600) hay 4 aplicaciones por evento (una por agente destino salvo la fuente): 24 aplicaciones/semilla, 120/entorno, 120,000 experiencias aprendidas inferidas/entorno.",
        "",
        "### 2.2 Calidad estimada por SS vs calidad observada",
        "",
        md_table(pd.DataFrame(ss_tbl)),
        "",
        "### 2.3 Frecuencia de selección de fuentes",
        "",
        md_table(freq_pivot),
        "",
        "### 2.4 Diferencias descriptivas entre entornos",
        "",
        f"- CartPole: `source_uncertainty` y `source_recent_reward` presentan correlación de Spearman media de {ss_tbl[0]['spearman_incertidumbre_recompensa_medio']:.2f} (menor incertidumbre se asocia a mayor recompensa); el rango observado medio de la fuente elegida es {ss_tbl[0]['rank_observado_medio']:.2f} y la recompensa final alcanza el techo de 500 en muchos episodios (mediana 500 en últimos 100/200).",
        f"- MsPacman: la correlación de Spearman media es {ss_tbl[1]['spearman_incertidumbre_recompensa_medio']:.2f} (menor incertidumbre se asocia a menor recompensa reciente); el rango observado medio de la fuente elegida es {ss_tbl[1]['rank_observado_medio']:.2f}, con rango 5 como el más frecuente; la recompensa final es más dispersa y sin techo artificial.",
        "- No se agrupan los dos entornos en una sola distribución ni se realizan comparaciones inferenciales entre ellos.",
        "- No se afirma efecto causal de la transferencia sobre el aprendizaje: no existe control sin transferencia.",
        "",
        "## 3. Trazabilidad",
        "",
        "Todos los CSV agregados conservan `run_id` o `run_ids` y derivan exclusivamente de `<run_id>/episodes.csv`, `<run_id>/source_selection.csv`, `<run_id>/transfer_events.csv` y `<run_id>/run_summary.csv`. Figuras en `figures/*.png` y `figures/*.pdf`; datos de cada figura en `data/fig0*_*.csv` y tablas base en `data/*.csv`.",
    ]
    (REPORTS / "informe_tecnico.md").write_text("\n".join(str(x) for x in tech) + "\n", encoding="utf-8")

    stat = [
        "# Informe estadístico del baseline EF-OnTL",
        "",
        "Unidad de análisis: **ejecución (semilla)**, n=5 por entorno. Los episodios y agentes dentro de una ejecución se agregan primero a un valor por ejecución o por par ejecución-agente antes de aplicar inferencia; nunca se tratan 9000 episodios como 9000 observaciones independientes.",
        "Bootstrap: remuestreo de 5 unidades con reposición, B=10000, semilla `20261226`, IC percentil 95%. Tamaños del efecto: `dz = media(diferencia apareada)/DE(diferencia apareada)` y `gz = dz*(1-3/(4n-1))` (corrección de Hedges para n pequeño).",
        "",
        "## 1. Estadísticos descriptivos por entorno",
        "",
        md_table(agg[agg.metric.isin(["eval_mean_reward_all", "eval_median_reward_all", "eval_mean_reward_last100", "eval_mean_reward_last200", "eval_slope_reward_per_100ep"])][["environment", "metric", "n_runs", "mean", "median", "std", "iqr", "ci95_low", "ci95_high"]]),
        "",
        "## 2. Progresión de aprendizaje (últimos 200 vs primeros 200 episodios, apareado por semilla)",
        "",
        md_table(prog),
        "",
        "## 3. Diferencias entre agentes dentro de cada entorno",
        "",
        "Cada valor es `media_recompensa_ultimos200_agente - media_recompensa_ultimos200_de_la_misma_ejecucion`, apareado por semilla (la suma de deltas de los 5 agentes en una ejecución es 0).",
        "",
        md_table(eff),
        "",
        "## 4. Limitaciones de potencia",
        "",
        "- Con n=5 ejecuciones por entorno, el IC 95% bootstrap es amplio y sensible a una sola semilla; la potencia para detectar diferencias modestas es baja.",
        "- `dz`/`gz` cuantifican magnitud, no significancia; no se realizan pruebas de hipótesis con supuestos de normalidad sobre 5 unidades ni se declaran diferencias estadísticamente concluyentes.",
        "- CartPole y MsPacman se analizan por separado: escalas de recompensa, dinámica y techo (500 en CartPole) no son comparables en una distribución común.",
        "- No hay control EF-OnTL sin transferencia; por tanto todo análisis de transferencia es descriptivo y no causal.",
    ]
    (REPORTS / "informe_estadistico.md").write_text("\n".join(stat) + "\n", encoding="utf-8")

    lim = [
        "# Documento de limitaciones experimentales",
        "",
        "1. **Ausencia de control sin transferencia**: los 10 runs ejecutan EF-OnTL con transferencia activa desde el ep 600; no puede atribuirse causalmente a la transferencia ninguna ganancia de recompensa.",
        "2. **Tamaño muestral**: 5 semillas independientes por entorno; potencia estadística limitada e IC 95% amplios.",
        "3. **Dispositivo**: ejecución en CPU (aunque MPS estaba disponible); los tiempos de wall-clock no son comparables con logs históricos en CUDA.",
        "4. **Techo y escala**: CartPole satura en 500; MsPacman no tiene techo equivalente y presenta mayor variabilidad; no se agrupan en una distribución única.",
        "5. **Métricas inferidas**: `learned_experiences` se infiere de la regla original de `transfer_higher_delta_confidence` (`learn_from_samples` no retorna valor); `training_loss` no está expuesta por `DDQNAgent.train()` y queda vacía.",
        "6. **Métricas de evaluación pasivas**: `source_recent_reward` y `source_rank` se registran desde `rewards_histories` sin intervenir en la decisión de la SS; no son señal utilizada por el algoritmo.",
        "7. **Rutas legacy**: los `.pth` y CSV legacy se escriben en rutas derivadas de `config.experiment`; un reintento de la misma semilla podría sobrescribirlos (existen backups de seed 7 en `<run_id>/legacy_backup/`).",
        "8. **Trazabilidad Git**: `git_dirty=True` y `git_diff_hash` varía por ejecución porque el hash incluye el árbol rastreado con artefactos generados; el código EF-OnTL y las configs efectivas permanecen congelados (ver `reports/reproducibilidad_baseline.md`).",
        "9. **Sin análisis comparativo de protocolos**: en esta fase no se comparan SNN, HRR, MLP ni se implementa C2ME.",
    ]
    (REPORTS / "limitaciones_experimentales.md").write_text("\n".join(lim) + "\n", encoding="utf-8")

    rec = [
        "# Recomendaciones para diseñar la fase experimental C2ME",
        "",
        "1. **Control experimental explícito**: incluir al menos (a) EF-OnTL sin transferencia (TF activo pero sin aprendizaje de experiencias transferidas) y (b) EF-OnTL puro congelado, antes de atribuir efecto a C2ME; mantener semillas `7,21,42,84,123` apareadas.",
        "2. **Unidad y potencia**: aumentar el número de semillas independientes (p. ej. 10-20 por condición) o usar diseño apareado por semilla con análisis a nivel de ejecución; justificar potencia antes de lanzar la fase.",
        "3. **Congelamiento verificable**: commit Dedicated para la fase C2ME sin artefactos generados en el índice Git (o hash sobre rutas de código/config únicamente) para que `git_diff_hash` sea estable y comparable entre runs.",
        "4. **Separación de métricas**: conservar la distinción `algo_*` vs `eval_*`; en C2ME registrar qué señal usa el coordinador, selección de fuente, presupuesto y coste de comunicación, sin mezclar con la recompensa observada usada solo para evaluación.",
        "5. **Diseño por entorno**: evaluar CartPole y MsPacman por separado; en CartPole considerar métricas adicionales al techo 500 (p. ej. pasos hasta convergencia, estabilidad de las últimas 200 ventanas), y en MsPacman estratificar por episodio y agente.",
        "6. **Pre-registro**: fijar hipótesis, métrica primaria (recompensa media últimos 200 episodios a nivel de semilla), análisis estadístico y criterios de aceptación antes de ejecutar C2ME.",
        "7. **Reproducibilidad de artefactos**: conservar `config.resolved.json`, `manifest.json`, logs y hashes SHA-256 por `run_id`, y respaldar legacy antes de cualquier reintento.",
    ]
    (REPORTS / "recomendaciones_c2me.md").write_text("\n".join(rec) + "\n", encoding="utf-8")


def figure_manifest():
    mapping = {
        "fig01_learning_curves_by_env": "fig01_learning_curves.csv",
        "fig02_seed_curves_cartpole": "fig02_seed_curves.csv",
        "fig02_seed_curves_mspacman": "fig02_seed_curves.csv",
        "fig03_agent_comparison": "agent_run_level.csv",
        "fig04_final_reward_distributions": "agent_run_level.csv;run_level_summary.csv",
        "fig05_source_ranking": "candidate_source_selection.csv",
        "fig06_uncertainty_vs_reward": "candidate_source_selection.csv;uncertainty_reward_correlation.csv",
        "fig07_source_selection_frequency": "source_selection_frequency.csv",
        "fig08_transfer_summary": "transfer_event_summary.csv;run_level_summary.csv",
    }
    rows = []
    for fig, data_files in mapping.items():
        rows.append({
            "figure_png": f"figures/{fig}.png",
            "figure_pdf": f"figures/{fig}.pdf",
            "data_files": ";".join(f"data/{f}" for f in data_files.split(";")),
            "original_files": "experiments/results/efontl/<run_id>/episodes.csv;source_selection.csv;transfer_events.csv;run_summary.csv",
            "run_ids": ";".join(RUNS["CartPole"] + RUNS["MsPacman"]),
        })
    pd.DataFrame(rows).to_csv(DATA / "figure_data_manifest.csv", index=False)


def main():
    for p in (DATA, FIG, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
    data = load()
    frames = run_level_tables(data)
    agg, prog, eff = aggregate_tables(frames)
    make_figures(frames)
    write_reports(frames, agg, prog, eff)
    figure_manifest()
    print("analysis complete:", len(list(DATA.glob("*.csv"))), "csv,", len(list(FIG.glob("*.png"))), "png,", len(list(FIG.glob("*.pdf"))), "pdf,", len(list(REPORTS.glob("*.md"))), "reports")


if __name__ == "__main__":
    main()

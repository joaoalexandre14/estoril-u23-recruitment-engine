from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import percentileofscore
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")
OUT_DIR = Path("outputs/ESTORIL_AUDIT")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# === OPCIONAL: Podes fixar nomes especificos ou deixar None (automatico) ===
# None em ESTORIL_STARTER escolhe automaticamente o jogador do Estoril com mais minutos no setor
ESTORIL_STARTER_OVERRIDE = {
    "FW": None,
    "MF": None,
    "DF": None,
}
LP_BENCHMARK_OVERRIDE = {
    "FW": None,   # Ex: "Vangelis Pavlidis" ou None (automatico #1 da Liga Portugal)
    "MF": None,
    "DF": None,
}

BG = "#0F172A"
CARD = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GOLD = "#F5C518"       # Referencia Liga Portugal
ESTORIL_COL = "#FB923C" # Titular atual do Estoril (Laranja vivo para contraste)
BLUE = "#38BDF8"       # Upgrade Sub-23 Realista
GREEN = "#34D399"      # Upgrade 24+ Realista
RED = "#F87171"

ADJ_FEATURES = [
    "npg_p90_adj",
    "ast_p90_adj",
    "sh_p90_adj",
    "sot_pct_adj",
    "npg_per_sh_adj",
    "crs_p90_adj",
    "fld_p90_adj",
    "tklw_int_p90_adj",
]

FEATURE_LABELS = [
    "Non-Pen Goals / 90",
    "Assists / 90",
    "Shots / 90",
    "Shot Acc. (SoT%)",
    "Conversion (NPG/Sh)",
    "Crosses / 90",
    "Fouls Drawn / 90",
    "TklW + Int / 90",
]

ROLE_WEIGHTS = {
    "FW": np.array([0.25, 0.16, 0.16, 0.10, 0.15, 0.06, 0.08, 0.04]),
    "MF": np.array([0.10, 0.22, 0.10, 0.05, 0.05, 0.14, 0.16, 0.18]),
    "DF": np.array([0.04, 0.14, 0.04, 0.02, 0.02, 0.22, 0.12, 0.40]),
}


def fmt_age(val) -> str:
    return f"{int(val)}y" if pd.notna(val) else "?y"


def format_league(key: str) -> str:
    pretty = {
        "liga_portugal": "Liga Portugal",
        "eredivisie": "Eredivisie",
        "belgian_pro_league": "Belgium Pro",
        "brasileirao": "Brasileirão",
        "super_lig_turkey": "Süper Lig",
        "liga_argentina": "Argentina LPF",
        "liga_mx": "Liga MX",
        "austrian_bundesliga": "Austria BL",
        "danish_superliga": "Denmark SL",
        "swiss_super_league": "Swiss SL",
        "2_bundesliga": "2. Bundesliga",
        "czech_first_league": "Czech 1st",
        "super_league_greece": "Greece SL",
        "segunda_division": "LaLiga 2",
        "scottish_premiership": "Scotland Prem",
        "serie_b": "Serie B",
        "croatian_hnl": "Croatia HNL",
        "ekstraklasa": "Ekstraklasa",
        "ligue2": "Ligue 2",
        "eliteserien": "Eliteserien",
        "allsvenskan": "Allsvenskan",
        "serbian_superliga": "Serbia SL",
    }
    return pretty.get(key, key.replace("_", " ").title())


def analyze_sector(df: pd.DataFrame, pos: str):
    pool = df[df["primary_pos"] == pos].copy().reset_index(drop=True)
    scaler = StandardScaler()
    Z = scaler.fit_transform(pool[ADJ_FEATURES])
    pool["role_score"] = Z @ ROLE_WEIGHTS[pos]

    # Percentil dentro da propria Liga Portugal (para auditar o plantel no contexto real da liga)
    lp = pool[pool["league"] == "liga_portugal"].copy()
    pool["lp_pct"] = pool["role_score"].apply(lambda v: round(percentileofscore(lp["role_score"], v), 1))
    pool["global_pct"] = pool["role_score"].apply(lambda v: round(percentileofscore(pool["role_score"], v), 1))

    # Selecionar Benchmark da Liga Portugal
    bm_query = LP_BENCHMARK_OVERRIDE.get(pos)
    if bm_query:
        m = lp[lp["Player"].str.contains(bm_query, case=False, na=False)]
        bm_idx = m.index[0] if not m.empty else lp[lp["nineties"] >= 5.0]["role_score"].idxmax()
    else:
        lp_reg = lp[(lp["nineties"] >= 5.0) & lp["age_num"].notna()]
        bm_idx = (lp_reg if not lp_reg.empty else lp)["role_score"].idxmax()

    bm_name = pool.loc[bm_idx, "Player"]
    sim = cosine_similarity(Z[bm_idx : bm_idx + 1], Z)[0]
    pool["similarity"] = np.round(((sim + 1) / 2) * 100, 1)
    score_norm = (pool["role_score"] - pool["role_score"].min()) / (
        pool["role_score"].max() - pool["role_score"].min() + 1e-9
    ) * 100
    pool["recruitment_index"] = np.round(0.45 * pool["similarity"] + 0.55 * score_norm, 1)

    # Plantel atual do Estoril neste setor
    est_squad = pool[pool["Squad"].str.contains("Estoril", case=False, na=False)].sort_values(
        "nineties", ascending=False
    )

    # Selecionar jogador do Estoril para comparacao direta (override ou titular com mais minutos)
    est_query = ESTORIL_STARTER_OVERRIDE.get(pos)
    if est_query:
        m = est_squad[est_squad["Player"].str.contains(est_query, case=False, na=False)]
        est_row = m.iloc[0] if not m.empty else est_squad.iloc[0]
    else:
        est_row = est_squad.iloc[0]

    # Top #1 Realista Sub-23 e Top #1 Realista 24+
    top_u23 = (
        pool[pool["is_realistic_u23"] & (pool["Player"] != bm_name)]
        .sort_values("recruitment_index", ascending=False)
        .iloc[0]
    )
    top_exp = (
        pool[pool["is_realistic_experienced"] & (pool["Player"] != bm_name)]
        .sort_values("recruitment_index", ascending=False)
        .iloc[0]
    )

    return pool, est_squad, est_row, pool.loc[bm_idx], top_u23, top_exp


def plot_estoril_squad_audit(all_estoril: pd.DataFrame):
    """Radiografia de todo o plantel do Estoril Praia (FW, MF, DF) vs. Liga Portugal."""
    df_plot = all_estoril.sort_values(["primary_pos", "lp_pct"], ascending=[False, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12.2, max(6.5, len(df_plot) * 0.42 + 1.8)), facecolor=BG)
    ax.set_facecolor(CARD)

    y = np.arange(len(df_plot))
    colors = [
        GREEN if p >= 75 else (BLUE if p >= 50 else (ESTORIL_COL if p >= 30 else RED))
        for p in df_plot["lp_pct"]
    ]

    ax.barh(y, df_plot["lp_pct"], color=colors, alpha=0.90, height=0.68)
    ax.axvline(50, color=TEXT, linestyle="--", linewidth=1.3, alpha=0.85, label="Liga Portugal Median (50th pct)")
    ax.axvline(75, color=GOLD, linestyle=":", linewidth=1.5, alpha=0.90, label="Liga Portugal Top Quartile (75th pct)")

    labels = [
        f"[{r['primary_pos']}] {r['Player']} ({fmt_age(r['age_int'])} · {r['nineties']:.1f} 90s)"
        for _, r in df_plot.iterrows()
    ]
    for i, r in df_plot.iterrows():
        ax.text(r["lp_pct"] + 1.2, i, f"{r['lp_pct']:.0f}th pct  (G-PK:{int(r['G_PK'])} A:{int(r['Ast'])})", va="center", color=TEXT, fontsize=8.4, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TEXT, fontsize=9, fontweight="bold")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Positional Role Score Percentile vs. Liga Portugal 2026/27 Peers", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.35)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.8)

    ax.set_title(
        "Estoril Praia 2026/27 Squad Audit: Current Players (>=270 min) vs. Liga Portugal Benchmarks",
        color=GOLD, fontsize=13, fontweight="bold", pad=14
    )
    fig.text(0.01, 0.01, "Colors: Green >=75th | Blue 50–74th | Orange 30–49th | Red <30th (Priority Upgrade Zones)", color=MUTED, fontsize=8.2)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(OUT_DIR / "01_estoril_squad_audit_vs_lp.png", dpi=220, facecolor=BG)
    plt.close()


def plot_upgrade_comparison(pool, pos, est_row, bm_row, u23_row, exp_row):
    """Comparacao direta 4-em-1: Titular Estoril vs. Referencia LP vs. Alvo U23 vs. Alvo 24+."""
    lp_pool = pool[pool["league"] == "liga_portugal"]

    delta_u23 = u23_row["lp_pct"] - est_row["lp_pct"]
    delta_exp = exp_row["lp_pct"] - est_row["lp_pct"]

    candidates = [
        (f"Estoril Starter: {est_row['Player']} ({fmt_age(est_row['age_int'])}, {est_row['nineties']:.1f} 90s | {est_row['lp_pct']:.0f}th LP)", est_row, ESTORIL_COL),
        (f"LP Reference: {bm_row['Player']} ({bm_row['Squad']}, {fmt_age(bm_row['age_int'])} | {bm_row['lp_pct']:.0f}th LP)", bm_row, GOLD),
        (f"U23 Upgrade: {u23_row['Player']} ({u23_row['Squad']}, {fmt_age(u23_row['age_int'])} · {format_league(u23_row['league'])} | {delta_u23:+.0f} pct vs Estoril)", u23_row, BLUE),
        (f"24+ Upgrade: {exp_row['Player']} ({exp_row['Squad']}, {fmt_age(exp_row['age_int'])} · {format_league(exp_row['league'])} | {delta_exp:+.0f} pct vs Estoril)", exp_row, GREEN),
    ]

    y = np.arange(len(FEATURE_LABELS))
    h = 0.19
    offsets = [1.5 * h, 0.5 * h, -0.5 * h, -1.5 * h]

    fig, ax = plt.subplots(figsize=(12.6, 7.6), facecolor=BG)
    ax.set_facecolor(CARD)

    for (lbl, row, col), off in zip(candidates, offsets):
        # Percentil de cada metrica ajustada face ao padrao da Liga Portugal
        pcts = [percentileofscore(lp_pool[c], row[c]) for c in ADJ_FEATURES]
        ax.barh(y + off, pcts, height=h * 0.90, color=col, alpha=0.92, label=lbl)
        for i, p in enumerate(pcts):
            ax.text(p + 0.9, i + off, f"{p:.0f}", va="center", color=col, fontsize=7.6, fontweight="bold")

    ax.axvline(50, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(FEATURE_LABELS, color=TEXT, fontsize=9.6, fontweight="bold")
    ax.set_xlim(0, 110)
    ax.set_xlabel("League-Adjusted Metric Percentile vs. Liga Portugal 2026/27 Positional Distribution", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.35)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.3)

    ax.set_title(
        f"Squad Upgrade Blueprint ({pos}): Estoril Starter vs. Liga Portugal Reference vs. Realistic Targets",
        color=TEXT, fontsize=12.6, fontweight="bold", pad=14
    )
    fig.text(0.01, 0.01, "All targets translated to Liga Portugal equivalent strength & shrunk for sample size before computing LP percentiles", color=MUTED, fontsize=8.1)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(OUT_DIR / f"02_upgrade_comparison_{pos.lower()}.png", dpi=220, facecolor=BG)
    plt.close()


if __name__ == "__main__":
    df = pd.read_parquet(DATA_DIR / "players_22leagues_2026_27_adjusted.parquet")
    estoril_frames = []

    print("\n================ AUDITORIA AO PLANTEL DO ESTORIL PRAIA (2026/27) ================")
    for pos in ["FW", "MF", "DF"]:
        pool, est_squad, est_row, bm_row, u23_row, exp_row = analyze_sector(df, pos)
        estoril_frames.append(est_squad)

        print(f"\n--- SETOR {pos} | Plantel Estoril (>=270 min) ---")
        cols = ["Player", "Pos", "age_num", "nineties", "G_PK", "Ast", "role_score", "lp_pct"]
        print(est_squad[cols].round(2).to_string(index=False))
        print(f"  > Comparacao gerada: {est_row['Player']} (Estoril, {est_row['lp_pct']:.0f}th LP) vs "
              f"{bm_row['Player']} (Ref LP) vs {u23_row['Player']} (U23) vs {exp_row['Player']} (24+)")

        plot_upgrade_comparison(pool, pos, est_row, bm_row, u23_row, exp_row)

    all_est = pd.concat(estoril_frames, ignore_index=True)
    all_est[["primary_pos", "Player", "Pos", "age_num", "nineties", "G_PK", "Ast", "role_score", "lp_pct", "global_pct"]].round(2).to_csv(
        OUT_DIR / "estoril_squad_audit.csv", index=False
    )
    plot_estoril_squad_audit(all_est)
    print(f"\nConcluido! Auditoria do plantel + 3 comparacoes de upgrade guardadas em {OUT_DIR}/")
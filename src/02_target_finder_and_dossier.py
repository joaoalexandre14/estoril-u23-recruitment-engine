from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import percentileofscore
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")
OUT_ROOT = Path("outputs")
OUT_ROOT.mkdir(exist_ok=True)

# === CONFIGURACAO ===
POSITIONS_TO_RUN = ["FW", "MF", "DF"]

# Podes fixar um benchmark especifico por setor ou deixar None para selecao automatica do #1 da Liga Portugal
BENCHMARKS = {
    "FW": None,   # Ex: "Vangelis Pavlidis" ou None (automatico)
    "MF": None,
    "DF": None,
}

BG = "#0F172A"
CARD = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GOLD = "#F5C518"
BLUE = "#38BDF8"
GREEN = "#34D399"
CORAL = "#FB7185"
PURPLE = "#A78BFA"
ORANGE = "#FB923C"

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
    "Non-Pen\nGoals / 90",
    "Assists\n/ 90",
    "Shots\n/ 90",
    "Shot Acc.\n(SoT%)",
    "Conversion\n(NPG/Sh)",
    "Crosses\n/ 90",
    "Fouls Drawn\n/ 90",
    "TklW + Int\n/ 90",
]

# Pesos do Indice Macro por setor
ROLE_WEIGHTS = {
    "FW": np.array([0.25, 0.16, 0.16, 0.10, 0.15, 0.06, 0.08, 0.04]),
    "MF": np.array([0.10, 0.22, 0.10, 0.05, 0.05, 0.14, 0.16, 0.18]),
    "DF": np.array([0.04, 0.14, 0.04, 0.02, 0.02, 0.22, 0.12, 0.40]),
}

# Definicao de Sub-Perfis Taticos (Camada 2 — baseados nas caracteristicas estatisticas)
SUBROLE_DEFS = {
    "FW": {
        "Striker (#9 / PL)":           np.array([0.34, 0.05, 0.24, 0.15, 0.22, -0.18, 0.04, 0.00]),
        "Winger / Creator (EE/ED/SA)": np.array([0.14, 0.28, 0.08, 0.02, 0.04, 0.32, 0.24, 0.06]),
    },
    "MF": {
        "Holding (#6 / MDC)":          np.array([-0.05, 0.04, -0.15, 0.00, 0.00, -0.05, 0.18, 0.65]),
        "Box-to-Box (#8 / MC)":        np.array([0.14, 0.18, 0.12, 0.04, 0.04, 0.10, 0.22, 0.32]),
        "Playmaker / Wide (#10)":      np.array([0.24, 0.30, 0.20, 0.06, 0.08, 0.24, 0.14, -0.15]),
    },
    "DF": {
        "Center-Back (DC)":            np.array([0.02, -0.05, -0.05, 0.00, 0.00, -0.35, 0.05, 0.65]),
        "Full-Back / WB (DD/DE)":      np.array([0.04, 0.24, 0.08, 0.02, 0.02, 0.48, 0.20, 0.12]),
    },
}

SUBROLE_COLORS = {
    "Striker (#9 / PL)": CORAL,
    "Winger / Creator (EE/ED/SA)": BLUE,
    "Holding (#6 / MDC)": GREEN,
    "Box-to-Box (#8 / MC)": GOLD,
    "Playmaker / Wide (#10)": PURPLE,
    "Center-Back (DC)": ORANGE,
    "Full-Back / WB (DD/DE)": BLUE,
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


def assign_subroles(pool: pd.DataFrame, Z: np.ndarray, pos: str) -> pd.DataFrame:
    sub_defs = SUBROLE_DEFS[pos]
    raw_scores = {}
    for sr_name, w in sub_defs.items():
        s = Z @ w
        # Pequeno bonus de contexto para etiquetas duplas do FBref (ex: FW,MF / FWMF -> Winger; DF,MF / DFMF -> Full-Back)
        if pos == "FW" and "Winger" in sr_name:
            s = s + np.where(pool["Pos"].str.contains("MF", na=False), 0.35, 0.0)
        elif pos == "DF" and "Full-Back" in sr_name:
            s = s + np.where(pool["Pos"].str.contains("MF", na=False), 0.45, 0.0)
        raw_scores[sr_name] = s

    sr_names = list(sub_defs.keys())
    mat = np.column_stack([raw_scores[k] for k in sr_names])
    mat_z = StandardScaler().fit_transform(mat)

    best_idx = np.argmax(mat_z, axis=1)
    pool["sub_role"] = [sr_names[i] for i in best_idx]
    pool["sub_role_score"] = np.round([mat[r, best_idx[r]] for r in range(len(pool))], 2)

    for i in range(len(sr_names)):
        pool[f"sr_score_{i}"] = np.round(mat[:, i], 2)
    return pool


def run_scouting_engine(df: pd.DataFrame, pos: str, out_dir: Path, benchmark_query=None):
    pool = df[df["primary_pos"] == pos].copy().reset_index(drop=True)
    if pool.empty:
        raise ValueError(f"Sem jogadores para a posicao '{pos}'.")

    scaler = StandardScaler()
    Z = scaler.fit_transform(pool[ADJ_FEATURES])
    for i, col in enumerate(ADJ_FEATURES):
        pool[f"z_{col}"] = Z[:, i]

    weights = ROLE_WEIGHTS[pos]
    pool["role_score"] = Z @ weights
    pool = assign_subroles(pool, Z, pos)

    lp = pool[pool["league"] == "liga_portugal"]
    if lp.empty:
        lp = pool

    if benchmark_query:
        match = lp[lp["Player"].str.contains(benchmark_query, case=False, na=False)]
        if match.empty:
            raise ValueError(f"Benchmark '{benchmark_query}' nao encontrado em {pos}.")
        bm_idx = match.index[0]
    else:
        lp_reg = lp[(lp["nineties"] >= 5.0) & lp["age_num"].notna()]
        bm_idx = (lp_reg if not lp_reg.empty else lp)["role_score"].idxmax()

    bm_name = pool.loc[bm_idx, "Player"]
    bm_vec = Z[bm_idx : bm_idx + 1]
    sim = cosine_similarity(bm_vec, Z)[0]
    pool["similarity"] = np.round(((sim + 1) / 2) * 100, 1)

    score_norm = (pool["role_score"] - pool["role_score"].min()) / (
        pool["role_score"].max() - pool["role_score"].min() + 1e-9
    ) * 100
    pool["recruitment_index"] = np.round(0.45 * pool["similarity"] + 0.55 * score_norm, 1)

    cols_show = [
        "Player", "Squad", "league", "sub_role", "age_num", "nineties",
        "G_PK", "Ast", "role_score", "similarity", "recruitment_index"
    ]

    def get_top(mask, n=8):
        return (
            pool[mask & (pool["Player"] != bm_name)]
            .sort_values("recruitment_index", ascending=False)
            .head(n)
            .copy()
        )

    shortlists = {
        "u23": get_top(pool["is_realistic_u23"]),
        "all_ages": get_top(pool["is_realistic_all_ages"]),
        "exp": get_top(pool["is_realistic_experienced"]),
        "stretch_u23": get_top(pool["is_stretch_u23"]),
        "stretch_all": get_top(pool["is_stretch_all_ages"]),
    }

    print(f"\n{'='*90}")
    print(
        f"SETOR: {pos} ({len(pool):,} jogadores) | "
        f"BENCHMARK LP: {bm_name} ({pool.loc[bm_idx, 'Squad']}, "
        f"{pool.loc[bm_idx, 'age_num']:.1f}y · {pool.loc[bm_idx, 'sub_role']})"
    )
    print(f"{'='*90}")

    for key, label in [
        ("u23", "TRACK A: TOP 8 REALISTAS SUB-23 (<24 ANOS)"),
        ("exp", "TRACK B: TOP 8 REALISTAS EXPERIENTES (24+ ANOS)"),
        ("stretch_u23", "TRACK C1: TOP 8 MENOS REALISTAS SUB-23 (EMPRESTIMO / TOP CLUBS)"),
    ]:
        sl = shortlists[key]
        print(f"\n--- {label} ---")
        if not sl.empty:
            print(sl[cols_show].round(2).to_string(index=False))

    # Exportar CSVs macro
    for key, sl in shortlists.items():
        if not sl.empty:
            sl[cols_show].round(2).to_csv(out_dir / f"{pos.lower()}_shortlist_{key}.csv", index=False)

    # Exportar CSV dedicado por Sub-Perfil (Top 5 Realistas U23 + Top 5 Realistas 24+ + Top 3 Stretch U23)
    subrole_rows = []
    print(f"\n--- RESUMO TOP 3 REALISTAS SUB-23 POR SUB-PERFIL ({pos}) ---")
    for sr in SUBROLE_DEFS[pos].keys():
        sr_pool = pool[(pool["sub_role"] == sr) & (pool["Player"] != bm_name)]
        top_u23 = sr_pool[sr_pool["is_realistic_u23"]].sort_values("sub_role_score", ascending=False).head(5).copy()
        top_u23["track"] = "Realistic U23 (<24)"
        top_exp = sr_pool[sr_pool["is_realistic_experienced"]].sort_values("sub_role_score", ascending=False).head(5).copy()
        top_exp["track"] = "Realistic Exp (24+)"
        top_loan = sr_pool[sr_pool["is_stretch_u23"]].sort_values("sub_role_score", ascending=False).head(3).copy()
        top_loan["track"] = "Stretch U23 Loan"

        print(f"\n  [{sr}]")
        if not top_u23.empty:
            print(
                top_u23[["Player", "Squad", "league", "age_num", "nineties", "sub_role_score", "recruitment_index"]]
                .head(3).round(2).to_string(index=False)
            )
        subrole_rows.extend([top_u23, top_exp, top_loan])

    if subrole_rows:
        sr_df = pd.concat(subrole_rows, ignore_index=True)
        sr_cols = [
            "sub_role", "track", "Player", "Squad", "league", "age_num",
            "nineties", "G_PK", "Ast", "sub_role_score", "recruitment_index"
        ]
        sr_df[sr_cols].round(2).to_csv(out_dir / f"{pos.lower()}_shortlist_by_subrole.csv", index=False)

    return pool, bm_idx, shortlists


def plot_age_vs_output(pool, bm_idx, shortlists, pos, out_dir: Path):
    fig, ax = plt.subplots(figsize=(12.5, 7.2), facecolor=BG)
    ax.set_facecolor(CARD)

    real_u23 = pool[pool["is_realistic_u23"]]
    real_exp = pool[pool["is_realistic_experienced"]]
    stretch = pool[pool["is_stretch_all_ages"]]
    other = pool[~(pool["is_realistic_all_ages"] | pool["is_stretch_all_ages"])]

    ax.scatter(other["age_num"], other["role_score"], s=24, color=MUTED, alpha=0.18, label="Low Sample (<450 mins) / Estoril")
    ax.scatter(real_u23["age_num"], real_u23["role_score"], s=50, color=BLUE, alpha=0.58, label="Realistic U23 (<24 yrs)")
    ax.scatter(real_exp["age_num"], real_exp["role_score"], s=50, color=GREEN, alpha=0.50, label="Realistic Experienced (24+ yrs)")
    ax.scatter(stretch["age_num"], stretch["role_score"], s=62, color=CORAL, marker="D", alpha=0.70, label="Stretch / Top-Club Loan")

    y_top = pool["role_score"].max() + 0.35
    y_thresh = np.percentile(pool["role_score"], 75)

    ax.add_patch(Rectangle((17.0, y_thresh), 6.9, y_top - y_thresh, facecolor=BLUE, alpha=0.09, edgecolor=BLUE, linestyle="--", linewidth=1.2))
    ax.text(17.2, y_top - 0.08, "U23 HIGH-UPSIDE ZONE (<24)\n(Buy or Top-Club Loan)", color=BLUE, fontsize=8.3, fontweight="bold", va="top")

    ax.add_patch(Rectangle((24.1, y_thresh), 7.5, y_top - y_thresh, facecolor=GREEN, alpha=0.08, edgecolor=GREEN, linestyle="--", linewidth=1.2))
    ax.text(24.3, y_top - 0.08, "IMMEDIATE IMPACT ZONE\n(Proven Prime 24–31)", color=GREEN, fontsize=8.3, fontweight="bold", va="top")

    bm = pool.loc[bm_idx]
    ax.scatter(bm["age_num"], bm["role_score"], s=240, color=GOLD, edgecolors="white", linewidth=2, zorder=7, label=f"LP Benchmark: {bm['Player']}")
    ax.annotate(f"{bm['Player']} (LP Benchmark)", (bm["age_num"], bm["role_score"]), xytext=(8, 7), textcoords="offset points", color=GOLD, fontweight="bold", fontsize=9)

    for _, row in shortlists["u23"].head(3).iterrows():
        ax.scatter(row["age_num"], row["role_score"], s=135, color="white", edgecolors=BLUE, linewidth=2, zorder=6)
        ax.annotate(f"{row['Player']} ({fmt_age(row['age_int'])})", (row["age_num"], row["role_score"]), xytext=(7, -3), textcoords="offset points", color=TEXT, fontsize=8.2)

    for _, row in shortlists["exp"].head(3).iterrows():
        ax.scatter(row["age_num"], row["role_score"], s=135, color="white", edgecolors=GREEN, linewidth=2, zorder=6)
        ax.annotate(f"{row['Player']} ({fmt_age(row['age_int'])})", (row["age_num"], row["role_score"]), xytext=(7, -3), textcoords="offset points", color=TEXT, fontsize=8.2)

    for _, row in shortlists["stretch_all"].head(3).iterrows():
        ax.scatter(row["age_num"], row["role_score"], s=140, color="white", edgecolors=CORAL, marker="D", linewidth=2, zorder=6)
        ax.annotate(f"{row['Player']} ({row['Squad']})", (row["age_num"], row["role_score"]), xytext=(7, 5), textcoords="offset points", color=CORAL, fontsize=8.1, fontweight="bold")

    ax.set_title(f"3-Tier Recruitment Map ({pos} | {pool['league'].nunique()} Leagues): Age vs. League-Adjusted Role Score", color=TEXT, fontsize=13.5, fontweight="bold", pad=14)
    ax.set_xlabel("Player Age (Years)", color=MUTED)
    ax.set_ylabel("League-Adjusted & Reliability-Weighted Role Score", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", alpha=0.35)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.2)
    fig.text(0.01, 0.01, f"Data: 2026/27 & 2026 Leagues (FBref) | Multi-League Translation + Empirical Bayes Shrinkage | Pool: {len(pool):,} {pos} players", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_dir / f"01_{pos.lower()}_age_vs_output_quadrant.png", dpi=220, facecolor=BG)
    plt.close()


def plot_scorecard(pool, bm_idx, shortlist, title, filepath: Path, show_stretch_tag=False):
    if shortlist.empty:
        return
    bm_row = pool.loc[[bm_idx]].copy()
    table_df = pd.concat([bm_row, shortlist], ignore_index=True)

    z_cols = [f"z_{c}" for c in ADJ_FEATURES]
    mat = table_df[z_cols].values

    row_labels = []
    for i, r in table_df.iterrows():
        lg = format_league(r["league"])
        sr_short = r["sub_role"].split(" (")[0]
        if i == 0:
            prefix = "★ BENCHMARK | "
            tag = f" [{sr_short}]"
        else:
            prefix = f"#{i} ({r['recruitment_index']:.0f}) | "
            if show_stretch_tag:
                loan_lbl = "U23 Loan?" if r["age_num"] < 24.0 else "Ambitious"
                tag = f" [{sr_short} · {loan_lbl}]"
            else:
                tag = f" [{sr_short}]"
        row_labels.append(f"{prefix}{r['Player']} ({r['Squad']}, {fmt_age(r['age_int'])} · {lg}){tag}")

    fig, ax = plt.subplots(figsize=(15.0, 6.5), facecolor=BG)
    ax.set_facecolor(BG)

    ax.imshow(mat, cmap="RdYlGn", vmin=-1.5, vmax=2.3, aspect="auto")
    ax.set_xticks(np.arange(len(FEATURE_LABELS)))
    ax.set_xticklabels(FEATURE_LABELS, color=TEXT, fontsize=9, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, color=TEXT, fontsize=8.4)
    ax.tick_params(length=0)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "#0F172A" if -0.4 <= val <= 1.65 else "#FFFFFF"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_col, fontsize=8.3, fontweight="bold")

    ax.axhline(0.5, color=GOLD, linewidth=2.2)
    ax.set_title(title, color=CORAL if show_stretch_tag else GOLD, fontsize=13, fontweight="bold", pad=14)
    fig.text(0.5, 0.01, "Score in parentheses = Recruitment Index (0–100) | Brackets = Data-Driven Sub-Role Archetype | Values = League-Adjusted Z-scores", ha="center", color=MUTED, fontsize=8.2)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(filepath, dpi=220, facecolor=BG)
    plt.close()


def plot_three_tier_comparison(pool, bm_idx, shortlists, pos, out_dir: Path):
    bm = pool.loc[bm_idx]
    candidates = [("LP Benchmark", bm, GOLD)]
    if not shortlists["u23"].empty:
        candidates.append(("Track A (#1 Realistic U23)", shortlists["u23"].iloc[0], BLUE))
    if not shortlists["exp"].empty:
        candidates.append(("Track B (#1 Realistic 24+)", shortlists["exp"].iloc[0], GREEN))
    if not shortlists["stretch_u23"].empty:
        candidates.append(("Track C (#1 Stretch U23 Loan)", shortlists["stretch_u23"].iloc[0], CORAL))
    elif not shortlists["stretch_all"].empty:
        candidates.append(("Track C (#1 Stretch Target)", shortlists["stretch_all"].iloc[0], CORAL))

    n = len(candidates)
    y = np.arange(len(FEATURE_LABELS))
    h = 0.78 / n
    offsets = np.linspace((n - 1) * h / 2, -(n - 1) * h / 2, n)

    fig, ax = plt.subplots(figsize=(12, 7.2), facecolor=BG)
    ax.set_facecolor(CARD)

    for (tag, row, color), off in zip(candidates, offsets):
        pcts = [percentileofscore(pool[c], row[c]) for c in ADJ_FEATURES]
        lbl = f"{tag}: {row['Player']} ({row['Squad']}, {fmt_age(row['age_int'])} · {format_league(row['league'])})"
        ax.barh(y + off, pcts, height=h * 0.92, color=color, alpha=0.92, label=lbl)
        for i, p in enumerate(pcts):
            ax.text(p + 0.9, i + off, f"{p:.0f}", va="center", color=color, fontsize=7.6, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl.replace("\n", " ") for lbl in FEATURE_LABELS], color=TEXT, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 109)
    ax.set_xlabel("Percentile Rank vs. Multi-League Positional Pool (League-Adjusted)", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.35)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.3)
    ax.set_title(f"3-Tier Decision Matrix ({pos}): Benchmark vs. Realistic (U23 & 24+) vs. Stretch Loan", color=TEXT, fontsize=12.3, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(out_dir / f"04_{pos.lower()}_three_tier_head_to_head.png", dpi=220, facecolor=BG)
    plt.close()


def plot_tactical_archetype_map(pool, bm_idx, shortlists, pos, out_dir: Path):
    """GRAFICO 06: Mapa 2D de Sub-Perfis Taticos especifico por setor."""
    fig, ax = plt.subplots(figsize=(12.2, 7.2), facecolor=BG)
    ax.set_facecolor(CARD)

    plot_df = pool.copy()
    if pos == "FW":
        x_col, y_col = "sh_p90_adj", "npg_per_sh_adj"
        x_lbl = "Shot Volume per 90 (League-Adjusted)"
        y_lbl = "Clinical Conversion — Non-Pen Goals / Shot (Shrunk)"
        title = "FW Tactical Profile Map: Shot Volume vs. Finishing Efficiency (Striker vs. Winger)"
        q_note = "Top-Right = Clinical High-Volume Finishers (#9) | High Assists/Crosses = Wide Creators"
    elif pos == "MF":
        plot_df["att_contrib"] = plot_df["npg_p90_adj"] + plot_df["ast_p90_adj"]
        x_col, y_col = "tklw_int_p90_adj", "att_contrib"
        x_lbl = "Defensive Workrate — Tackles Won + Interceptions / 90 (Adjusted)"
        y_lbl = "Direct Attacking Output — Non-Pen Goals + Assists / 90 (Adjusted)"
        title = "MF Tactical Profile Map: Defensive Workrate vs. Attacking Output (#6 vs. #8 vs. #10)"
        q_note = "Bottom-Right = Holding #6 | Top-Right = Elite Box-to-Box #8 | Top-Left = Playmaker #10"
    else:  # DF
        plot_df["wide_create"] = plot_df["crs_p90_adj"] + 2.0 * plot_df["ast_p90_adj"]
        x_col, y_col = "tklw_int_p90_adj", "wide_create"
        x_lbl = "Defensive Actions — Tackles Won + Interceptions / 90 (Adjusted)"
        y_lbl = "Wide & Final-Third Production — Crosses + 2×Assists / 90 (Adjusted)"
        title = "DF Tactical Profile Map: Defensive Actions vs. Wide Creation (Center-Back vs. Full-Back)"
        q_note = "Note: Post-2026 FBref excludes aerial duels & progressive passes — validate Center-Backs via video"

    ax.axvline(plot_df[x_col].median(), color="#475569", linestyle=":", linewidth=1.2)
    ax.axhline(plot_df[y_col].median(), color="#475569", linestyle=":", linewidth=1.2)

    for sr_name in SUBROLE_DEFS[pos].keys():
        sub = plot_df[(plot_df["sub_role"] == sr_name) & plot_df["is_realistic_all_ages"]]
        ax.scatter(sub[x_col], sub[y_col], s=52, color=SUBROLE_COLORS[sr_name], alpha=0.55, label=f"Realistic: {sr_name} (n={len(sub)})")

    bm = plot_df.loc[bm_idx]
    ax.scatter(bm[x_col], bm[y_col], s=230, color=GOLD, edgecolors="white", linewidth=2, zorder=7, label=f"LP Benchmark: {bm['Player']}")
    ax.annotate(f"{bm['Player']} (BM)", (bm[x_col], bm[y_col]), xytext=(7, 6), textcoords="offset points", color=GOLD, fontweight="bold", fontsize=8.8)

    for sr_name in SUBROLE_DEFS[pos].keys():
        top_sr = plot_df[(plot_df["sub_role"] == sr_name) & plot_df["is_realistic_u23"]].sort_values("sub_role_score", ascending=False).head(3)
        for _, row in top_sr.iterrows():
            ax.scatter(row[x_col], row[y_col], s=135, color="white", edgecolors=SUBROLE_COLORS[sr_name], linewidth=2, zorder=6)
            ax.annotate(
                f"{row['Player']} ({fmt_age(row['age_int'])})",
                (row[x_col], row[y_col]),
                xytext=(6, 4), textcoords="offset points", color=TEXT, fontsize=8.1, fontweight="bold"
            )

    ax.set_title(title, color=TEXT, fontsize=12.8, fontweight="bold", pad=14)
    ax.set_xlabel(x_lbl, color=MUTED)
    ax.set_ylabel(y_lbl, color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", alpha=0.30)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="upper right", fontsize=8.3)
    fig.text(0.01, 0.01, f"{q_note} | Highlighted white markers = Top 3 Realistic U23 (<24) per sub-role", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_dir / f"06_{pos.lower()}_tactical_archetype_map.png", dpi=220, facecolor=BG)
    plt.close()


def plot_feeder_league_yield(pool, pos, out_dir: Path):
    """GRAFICO 07: Rentabilidade por liga — onde estao mais alvos realistas no Top 25%."""
    thresh = np.percentile(pool["role_score"], 75)
    top_real = pool[pool["is_realistic_all_ages"] & (pool["role_score"] >= thresh)].copy()

    if top_real.empty:
        return

    counts = top_real.groupby("league").agg(
        u23=("is_realistic_u23", "sum"),
        exp=("is_realistic_experienced", "sum"),
    )
    counts["total"] = counts["u23"] + counts["exp"]
    counts = counts.sort_values(["total", "u23"], ascending=True).tail(15)

    labels = [format_league(k) for k in counts.index]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11.5, 6.8), facecolor=BG)
    ax.set_facecolor(CARD)

    ax.barh(y, counts["u23"], color=BLUE, alpha=0.92, label="Realistic U23 (<24 yrs) in Top 25%")
    ax.barh(y, counts["exp"], left=counts["u23"], color=GREEN, alpha=0.88, label="Realistic Experienced (24+ yrs) in Top 25%")

    for i, (u, e, tot) in enumerate(zip(counts["u23"], counts["exp"], counts["total"])):
        ax.text(tot + 0.4, i, f"{int(tot)}  ({int(u)} U23)", va="center", color=TEXT, fontsize=8.6, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TEXT, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, counts["total"].max() * 1.22)
    ax.set_xlabel(f"Number of Realistic {pos} Players in Top 25% League-Adjusted Role Score", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.35)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.8)

    ax.set_title(
        f"Feeder Market Yield ({pos}): Top Leagues by Density of Realistic Top-Quartile Targets",
        color=GOLD, fontsize=12.8, fontweight="bold", pad=14
    )
    fig.text(0.01, 0.01, "Excludes top-budget clubs (Track C) & low-sample players (<450 min) | Helps prioritize scouting & video bandwidth", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_dir / f"07_{pos.lower()}_feeder_league_market_yield.png", dpi=220, facecolor=BG)
    plt.close()


if __name__ == "__main__":
    df = pd.read_parquet(DATA_DIR / "players_22leagues_2026_27_adjusted.parquet")

    for pos in POSITIONS_TO_RUN:
        out_dir = OUT_ROOT / pos
        out_dir.mkdir(parents=True, exist_ok=True)
        pool, bm_idx, shortlists = run_scouting_engine(
            df, pos=pos, out_dir=out_dir, benchmark_query=BENCHMARKS.get(pos)
        )

        plot_age_vs_output(pool, bm_idx, shortlists, pos, out_dir)
        plot_scorecard(
            pool, bm_idx, shortlists["u23"],
            f"Track A — Estoril Praia Realistic U23 Shortlist ({pos}, <24 yrs)",
            out_dir / f"02_{pos.lower()}_u23_shortlist_scorecard.png"
        )
        plot_scorecard(
            pool, bm_idx, shortlists["all_ages"],
            f"Track B — Estoril Praia Realistic All-Ages Shortlist ({pos})",
            out_dir / f"03_{pos.lower()}_all_ages_shortlist_scorecard.png"
        )
        plot_three_tier_comparison(pool, bm_idx, shortlists, pos, out_dir)
        plot_scorecard(
            pool, bm_idx, shortlists["stretch_all"],
            f"Track C — Less Realistic / Stretch & Top-Club Loan Options ({pos})",
            out_dir / f"05_{pos.lower()}_stretch_shortlist_scorecard.png",
            show_stretch_tag=True
        )
        plot_tactical_archetype_map(pool, bm_idx, shortlists, pos, out_dir)
        plot_feeder_league_yield(pool, pos, out_dir)

    print("\nConcluido! 7 graficos + 6 CSVs gerados para FW, MF e DF em outputs/FW, outputs/MF e outputs/DF.")
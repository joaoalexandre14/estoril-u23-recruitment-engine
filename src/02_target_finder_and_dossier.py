from pathlib import Path
import re
import unicodedata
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
TOP_N_CHART = 10   # Top 10 nos graficos (legivel e limpo no GitHub)
TOP_N_CSV = 25     # Top 25 nos ficheiros CSV (profundidade de scouting interativo)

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

ROLE_WEIGHTS = {
    "FW": np.array([0.25, 0.16, 0.16, 0.10, 0.15, 0.06, 0.08, 0.04]),
    "MF": np.array([0.10, 0.22, 0.10, 0.05, 0.05, 0.14, 0.16, 0.18]),
    "DF": np.array([0.04, 0.14, 0.04, 0.02, 0.02, 0.22, 0.12, 0.40]),
}

# Referencias da Liga Portugal escolhidas (tuplos: regex_nome, filtro_pos_opcional, filtro_clube_opcional)
MACRO_BENCHMARK_SPECS = {
    "FW": {
        "label": "LP #9 Prototype",
        "players": [
            (r"pavlidis", "FW", None),
            (r"suarez", "FW", None),
            (r"\bsamu\b", "FW", "porto"),
        ],
    },
    "MF": {
        "label": "LP Creative MF",
        "players": [
            (r"veiga", "MF", None),
        ],
    },
    "DF": {
        "label": "LP Center-Back Prototype",
        "players": [
            (r"bednarek", "DF", None),
            (r"kiwior", "DF", None),
        ],
    },
}

# Sub-Perfis Taticos (Camada 2) com prototipos dedicados da Liga Portugal
SUBROLE_DEFS = {
    "FW": {
        "Striker / Inside Fwd (#9 / PL)": np.array([0.34, 0.05, 0.24, 0.15, 0.22, -0.18, 0.04, 0.00]),
        "Mobile / Creative Winger":       np.array([0.14, 0.28, 0.08, 0.02, 0.04, 0.32, 0.24, 0.06]),
    },
    "MF": {
        "Holding (#6 / MDC)":             np.array([-0.05, 0.04, -0.15, 0.00, 0.00, -0.05, 0.18, 0.65]),
        "Box-to-Box (#8 / MC)":           np.array([0.14, 0.18, 0.12, 0.04, 0.04, 0.10, 0.22, 0.32]),
        "Creative / Wide (#10)":          np.array([0.24, 0.30, 0.20, 0.06, 0.08, 0.24, 0.14, -0.15]),
    },
    "DF": {
        "Center-Back (DC)":               np.array([0.02, -0.05, -0.05, 0.00, 0.00, -0.35, 0.05, 0.65]),
        "Full-Back / WB (DD/DE)":         np.array([0.04, 0.24, 0.08, 0.02, 0.02, 0.48, 0.20, 0.12]),
    },
}

SUBROLE_BENCHMARK_SPECS = {
    "FW": {
        "Striker / Inside Fwd (#9 / PL)": [
            (r"pavlidis", "FW", None),
            (r"suarez", "FW", None),
            (r"\bsamu\b", "FW", "porto"),
        ],
        "Mobile / Creative Winger": [
            (r"prestianni", None, None),
            (r"schjelderup", None, None),
        ],
    },
    "MF": {
        "Holding (#6 / MDC)": [
            (r"palhinha", "MF", None),
            (r"altimira", "MF", None),
        ],
        "Box-to-Box (#8 / MC)": [
            (r"froholdt|frodholdt", "MF", None),
            (r"altimira", "MF", None),
        ],
        "Creative / Wide (#10)": [
            (r"veiga", "MF", None),
            (r"prestianni", None, None),
            (r"schjelderup", None, None),
        ],
    },
    "DF": {
        "Center-Back (DC)": [
            (r"bednarek", "DF", None),
            (r"kiwior", "DF", None),
        ],
        "Full-Back / WB (DD/DE)": [
            (r"maxi.*araujo|araujo.*maxi", None, None),
            (r"araujo", None, "sporting"),
        ],
    },
}

SUBROLE_COLORS = {
    "Striker / Inside Fwd (#9 / PL)": CORAL,
    "Mobile / Creative Winger": BLUE,
    "Holding (#6 / MDC)": GREEN,
    "Box-to-Box (#8 / MC)": GOLD,
    "Creative / Wide (#10)": PURPLE,
    "Center-Back (DC)": ORANGE,
    "Full-Back / WB (DD/DE)": BLUE,
}


def norm_text(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower().strip()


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


def resolve_lp_prototype(df_all: pd.DataFrame, pool: pd.DataFrame, scaler: StandardScaler,
                         specs: list, weights: np.ndarray, proto_title: str, verbose: bool = True):
    """Constroi o vetor-prototipo medio na Liga Portugal a partir das referencias especificadas."""
    lp_all = df_all[df_all["league"] == "liga_portugal"].copy()
    lp_all["_name_norm"] = lp_all["Player"].apply(norm_text)
    lp_all["_squad_norm"] = lp_all["Squad"].apply(norm_text)

    matched_rows = []
    seen_players = set()

    for pattern, pos_hint, squad_hint in specs:
        sub = lp_all[lp_all["_name_norm"].str.contains(pattern, regex=True, na=False)]
        if pos_hint and not sub.empty:
            sub_pos = sub[sub["Pos"].str.contains(pos_hint, na=False)]
            if not sub_pos.empty:
                sub = sub_pos
        if squad_hint and not sub.empty:
            sub_sq = sub[sub["_squad_norm"].str.contains(squad_hint, regex=True, na=False)]
            if not sub_sq.empty:
                sub = sub_sq
        if not sub.empty:
            best = sub.sort_values("nineties", ascending=False).iloc[0]
            if best["Player"] not in seen_players:
                seen_players.add(best["Player"])
                matched_rows.append(best)
        elif verbose:
            print(f"  [Nota] Referencia '{pattern}' nao encontrada em Liga Portugal (>=225 min) — ignorada.")

    if not matched_rows:
        # Fallback automatico para o melhor jogador da Liga Portugal no setor
        lp_pool = pool[pool["league"] == "liga_portugal"]
        lp_reg = lp_pool[(lp_pool["nineties"] >= 5.0) & lp_pool["age_num"].notna()]
        bm_idx = (lp_reg if not lp_reg.empty else lp_pool)["role_score"].idxmax()
        matched_rows = [pool.loc[bm_idx]]
        if verbose:
            print(f"  [Fallback] A usar {matched_rows[0]['Player']} como benchmark automatico.")

    m_df = pd.DataFrame(matched_rows)
    raw_mean = m_df[ADJ_FEATURES].mean()
    z_vec = scaler.transform(pd.DataFrame([raw_mean], columns=ADJ_FEATURES))[0]
    role_score = float(z_vec @ weights)

    names = m_df["Player"].tolist()
    short_names = [n.split()[-1] if len(n.split()) > 1 else n for n in names]
    if len(names) == 1:
        r0 = m_df.iloc[0]
        display_label = f"{r0['Player']} ({r0['Squad']}, {fmt_age(r0['age_int'])})"
    else:
        display_label = f"{proto_title}: {' · '.join(short_names)}"

    return {
        "display_label": display_label,
        "matched_names": names,
        "raw_series": raw_mean,
        "z_vec": z_vec,
        "role_score": role_score,
        "age_num": float(m_df["age_num"].mean()),
    }


def assign_subroles(pool: pd.DataFrame, Z: np.ndarray, pos: str) -> pd.DataFrame:
    sub_defs = SUBROLE_DEFS[pos]
    raw_scores = {}
    for sr_name, w in sub_defs.items():
        s = Z @ w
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
    return pool


def run_scouting_engine(df_all: pd.DataFrame, pos: str, out_dir: Path):
    pool = df_all[df_all["primary_pos"] == pos].copy().reset_index(drop=True)
    if pool.empty:
        raise ValueError(f"Sem jogadores para a posicao '{pos}'.")

    scaler = StandardScaler()
    Z = scaler.fit_transform(pool[ADJ_FEATURES])
    for i, col in enumerate(ADJ_FEATURES):
        pool[f"z_{col}"] = Z[:, i]

    weights = ROLE_WEIGHTS[pos]
    pool["role_score"] = Z @ weights
    pool = assign_subroles(pool, Z, pos)

    # Resolver Prototipo Macro da Liga Portugal
    spec = MACRO_BENCHMARK_SPECS[pos]
    bm = resolve_lp_prototype(df_all, pool, scaler, spec["players"], weights, spec["label"], verbose=True)

    sim = cosine_similarity(bm["z_vec"].reshape(1, -1), Z)[0]
    pool["similarity"] = np.round(((sim + 1) / 2) * 100, 1)

    score_norm = (pool["role_score"] - pool["role_score"].min()) / (
        pool["role_score"].max() - pool["role_score"].min() + 1e-9
    ) * 100
    pool["recruitment_index"] = np.round(0.45 * pool["similarity"] + 0.55 * score_norm, 1)
    pool["min_pct"] = np.round(pool["playtime_share"] * 100, 0).astype(int)

    cols_show = [
        "Player", "Squad", "league", "sub_role", "age_num", "nineties", "min_pct",
        "G_PK", "Ast", "role_score", "similarity", "recruitment_index"
    ]

    bm_names_set = set(bm["matched_names"])

    def get_top(mask, n=TOP_N_CSV):
        return (
            pool[mask & (~pool["Player"].isin(bm_names_set))]
            .sort_values("recruitment_index", ascending=False)
            .head(n)
            .copy()
        )

    shortlists = {
        "u23": get_top(pool["is_realistic_u23"]),
        "all_ages": get_top(pool["is_realistic_all_ages"]),
        "exp": get_top(pool["is_realistic_experienced"]),
        "loan_u23": get_top(pool["is_loan_u23"]),
        "stretch_all": get_top(pool["is_stretch_all_ages"]),
    }

    print(f"\n{'='*96}")
    print(f"SETOR: {pos} ({len(pool):,} jogadores) | BENCHMARK LP: {bm['display_label']} | Matched: {bm['matched_names']}")
    print(f"{'='*96}")

    for key, label in [
        ("u23", f"TRACK A: TOP {TOP_N_CHART} REALISTAS SUB-23 (<24 ANOS)"),
        ("exp", f"TRACK B: TOP {TOP_N_CHART} REALISTAS EXPERIENTES (24+ ANOS)"),
        ("loan_u23", f"TRACK C1: TOP {TOP_N_CHART} EMPRESTIMOS SUB-23 VIAVEIS (CLUBES TOPO, <=45% MIN)"),
    ]:
        sl = shortlists[key]
        print(f"\n--- {label} ---")
        if not sl.empty:
            print(sl[cols_show].head(TOP_N_CHART).round(2).to_string(index=False))
        else:
            print("(Sem candidatos nesta categoria.)")

    # Exportar CSVs Top 25
    for key, sl in shortlists.items():
        if not sl.empty:
            sl[cols_show].round(2).to_csv(out_dir / f"{pos.lower()}_shortlist_{key}.csv", index=False)

    # Camada 2: Shortlists por Sub-Perfil com Prototipo LP dedicado por Sub-Perfil
    subrole_rows = []
    print(f"\n--- RESUMO TOP 3 REALISTAS SUB-23 POR SUB-PERFIL ({pos}) ---")
    for sr_name, sr_weights in SUBROLE_DEFS[pos].items():
        sr_specs = SUBROLE_BENCHMARK_SPECS[pos].get(sr_name, [])
        sr_bm = resolve_lp_prototype(df_all, pool, scaler, sr_specs, sr_weights, sr_name, verbose=False)

        sr_sim = cosine_similarity(sr_bm["z_vec"].reshape(1, -1), Z)[0]
        sr_sim_pct = np.round(((sr_sim + 1) / 2) * 100, 1)

        sr_pool = pool[(pool["sub_role"] == sr_name) & (~pool["Player"].isin(set(sr_bm["matched_names"])))].copy()
        sr_pool["subrole_sim"] = sr_sim_pct[sr_pool.index]
        sr_sc_norm = (sr_pool["sub_role_score"] - sr_pool["sub_role_score"].min()) / (
            sr_pool["sub_role_score"].max() - sr_pool["sub_role_score"].min() + 1e-9
        ) * 100
        sr_pool["subrole_index"] = np.round(0.50 * sr_pool["subrole_sim"] + 0.50 * sr_sc_norm, 1)
        sr_pool["lp_prototype"] = " · ".join(sr_bm["matched_names"])

        top_u23 = sr_pool[sr_pool["is_realistic_u23"]].sort_values("subrole_index", ascending=False).head(15).copy()
        top_u23["track"] = "Realistic U23 (<24)"
        top_exp = sr_pool[sr_pool["is_realistic_experienced"]].sort_values("subrole_index", ascending=False).head(15).copy()
        top_exp["track"] = "Realistic Exp (24+)"
        top_loan = sr_pool[sr_pool["is_loan_u23"]].sort_values("subrole_index", ascending=False).head(10).copy()
        top_loan["track"] = "Viable U23 Loan (<=45% min)"

        print(f"\n  [{sr_name}] -> Ref LP: {sr_bm['matched_names']}")
        if not top_u23.empty:
            print(
                top_u23[["Player", "Squad", "league", "age_num", "nineties", "min_pct", "subrole_sim", "subrole_index"]]
                .head(3).round(2).to_string(index=False)
            )
        subrole_rows.extend([top_u23, top_exp, top_loan])

    if subrole_rows:
        sr_df = pd.concat(subrole_rows, ignore_index=True)
        sr_cols = [
            "sub_role", "lp_prototype", "track", "Player", "Squad", "league", "age_num",
            "nineties", "min_pct", "G_PK", "Ast", "sub_role_score", "subrole_sim", "subrole_index"
        ]
        sr_df[sr_cols].round(2).to_csv(out_dir / f"{pos.lower()}_shortlist_by_subrole.csv", index=False)

    return pool, bm, shortlists


def plot_age_vs_output(pool, bm, shortlists, pos, out_dir: Path):
    fig, ax = plt.subplots(figsize=(12.6, 7.3), facecolor=BG)
    ax.set_facecolor(CARD)

    real_u23 = pool[pool["is_realistic_u23"]]
    real_exp = pool[pool["is_realistic_experienced"]]
    loans = pool[pool["is_stretch_all_ages"]]
    other = pool[~(pool["is_realistic_all_ages"] | pool["is_stretch_all_ages"])]

    ax.scatter(other["age_num"], other["role_score"], s=24, color=MUTED, alpha=0.18, label="Unattainable Top-Club Starters / Low Sample / Estoril")
    ax.scatter(real_u23["age_num"], real_u23["role_score"], s=50, color=BLUE, alpha=0.58, label="Realistic U23 (<24 yrs, >=450 min)")
    ax.scatter(real_exp["age_num"], real_exp["role_score"], s=50, color=GREEN, alpha=0.50, label="Realistic Experienced (24+ yrs, >=450 min)")
    ax.scatter(loans["age_num"], loans["role_score"], s=65, color=CORAL, marker="D", alpha=0.75, label="Viable Top-Club Loan / Fringe (<=45–50% mins)")

    y_top = max(pool["role_score"].max(), bm["role_score"]) + 0.35
    y_thresh = np.percentile(pool["role_score"], 75)

    ax.add_patch(Rectangle((17.0, y_thresh), 6.9, y_top - y_thresh, facecolor=BLUE, alpha=0.09, edgecolor=BLUE, linestyle="--", linewidth=1.2))
    ax.text(17.2, y_top - 0.08, "U23 HIGH-UPSIDE ZONE (<24)\n(Buy or Viable Loan <=45% min)", color=BLUE, fontsize=8.3, fontweight="bold", va="top")

    ax.add_patch(Rectangle((24.1, y_thresh), 7.5, y_top - y_thresh, facecolor=GREEN, alpha=0.08, edgecolor=GREEN, linestyle="--", linewidth=1.2))
    ax.text(24.3, y_top - 0.08, "IMMEDIATE IMPACT ZONE\n(Proven Prime 24–31)", color=GREEN, fontsize=8.3, fontweight="bold", va="top")

    # Prototipo LP
    ax.scatter(bm["age_num"], bm["role_score"], s=320, color=GOLD, marker="*", edgecolors="white", linewidth=1.6, zorder=8, label=bm["display_label"])
    ax.annotate(bm["display_label"], (bm["age_num"], bm["role_score"]), xytext=(9, 7), textcoords="offset points", color=GOLD, fontweight="bold", fontsize=8.8)

    for _, row in shortlists["u23"].head(3).iterrows():
        ax.scatter(row["age_num"], row["role_score"], s=135, color="white", edgecolors=BLUE, linewidth=2, zorder=6)
        ax.annotate(f"{row['Player']} ({fmt_age(row['age_int'])})", (row["age_num"], row["role_score"]), xytext=(7, -3), textcoords="offset points", color=TEXT, fontsize=8.2)

    for _, row in shortlists["exp"].head(3).iterrows():
        ax.scatter(row["age_num"], row["role_score"], s=135, color="white", edgecolors=GREEN, linewidth=2, zorder=6)
        ax.annotate(f"{row['Player']} ({fmt_age(row['age_int'])})", (row["age_num"], row["role_score"]), xytext=(7, -3), textcoords="offset points", color=TEXT, fontsize=8.2)

    for _, row in shortlists["loan_u23"].head(3).iterrows():
        ax.scatter(row["age_num"], row["role_score"], s=140, color="white", edgecolors=CORAL, marker="D", linewidth=2, zorder=6)
        ax.annotate(f"{row['Player']} ({row['Squad']}, {row['min_pct']}% min)", (row["age_num"], row["role_score"]), xytext=(7, 5), textcoords="offset points", color=CORAL, fontsize=8.0, fontweight="bold")

    ax.set_title(f"3-Tier Recruitment Map ({pos} | {pool['league'].nunique()} Leagues): Age vs. League-Adjusted Role Score", color=TEXT, fontsize=13.5, fontweight="bold", pad=14)
    ax.set_xlabel("Player Age (Years)", color=MUTED)
    ax.set_ylabel("League-Adjusted & Reliability-Weighted Role Score", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", alpha=0.35)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.0)
    fig.text(0.01, 0.01, f"Data: 2026/27 & 2026 Leagues (FBref) | Top-club regular starters (>45–50% mins) excluded from loan track | Pool: {len(pool):,} {pos}", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_dir / f"01_{pos.lower()}_age_vs_output_quadrant.png", dpi=220, facecolor=BG)
    plt.close()


def plot_scorecard(bm, shortlist, title, filepath: Path, show_loan_tag=False):
    top_df = shortlist.head(TOP_N_CHART).copy()
    if top_df.empty:
        return

    z_cols = [f"z_{c}" for c in ADJ_FEATURES]
    mat = np.vstack([bm["z_vec"], top_df[z_cols].values])

    row_labels = [f"★ {bm['display_label']}"]
    for i, (_, r) in enumerate(top_df.iterrows(), start=1):
        lg = format_league(r["league"])
        sr_short = r["sub_role"].split(" (")[0]
        if show_loan_tag:
            tag = f" [{r['min_pct']}% min · {'U23 Loan' if r['age_num'] < 24.0 else 'Fringe'}]"
        else:
            tag = f" [{sr_short}]"
        row_labels.append(f"#{i} ({r['recruitment_index']:.0f}) | {r['Player']} ({r['Squad']}, {fmt_age(r['age_int'])} · {lg}){tag}")

    fig, ax = plt.subplots(figsize=(15.4, 7.3), facecolor=BG)
    ax.set_facecolor(BG)

    ax.imshow(mat, cmap="RdYlGn", vmin=-1.5, vmax=2.3, aspect="auto")
    ax.set_xticks(np.arange(len(FEATURE_LABELS)))
    ax.set_xticklabels(FEATURE_LABELS, color=TEXT, fontsize=9, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, color=TEXT, fontsize=8.3)
    ax.tick_params(length=0)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "#0F172A" if -0.4 <= val <= 1.65 else "#FFFFFF"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")

    ax.axhline(0.5, color=GOLD, linewidth=2.2)
    ax.set_title(title, color=CORAL if show_loan_tag else GOLD, fontsize=12.8, fontweight="bold", pad=14)
    fig.text(0.5, 0.01, "Top 10 shown (Top 25 exported to CSV) | Parentheses = Recruitment Index (0–100) | Cells = League-Adjusted Z-scores", ha="center", color=MUTED, fontsize=8.2)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(filepath, dpi=220, facecolor=BG)
    plt.close()


def plot_three_tier_comparison(pool, bm, shortlists, pos, out_dir: Path):
    candidates = [(bm["display_label"], bm["raw_series"], GOLD)]
    if not shortlists["u23"].empty:
        r = shortlists["u23"].iloc[0]
        candidates.append((f"Track A (#1 Realistic U23): {r['Player']} ({r['Squad']}, {fmt_age(r['age_int'])} · {format_league(r['league'])})", r, BLUE))
    if not shortlists["exp"].empty:
        r = shortlists["exp"].iloc[0]
        candidates.append((f"Track B (#1 Realistic 24+): {r['Player']} ({r['Squad']}, {fmt_age(r['age_int'])} · {format_league(r['league'])})", r, GREEN))
    if not shortlists["loan_u23"].empty:
        r = shortlists["loan_u23"].iloc[0]
        candidates.append((f"Track C (#1 Viable U23 Loan): {r['Player']} ({r['Squad']}, {fmt_age(r['age_int'])} · {r['min_pct']}% min)", r, CORAL))

    n = len(candidates)
    y = np.arange(len(FEATURE_LABELS))
    h = 0.78 / n
    offsets = np.linspace((n - 1) * h / 2, -(n - 1) * h / 2, n)

    fig, ax = plt.subplots(figsize=(12.4, 7.3), facecolor=BG)
    ax.set_facecolor(CARD)

    for (lbl, row, color), off in zip(candidates, offsets):
        pcts = [percentileofscore(pool[c], row[c]) for c in ADJ_FEATURES]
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
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.2)
    ax.set_title(f"3-Tier Decision Matrix ({pos}): LP Prototype vs. Realistic (U23 & 24+) vs. Viable U23 Loan", color=TEXT, fontsize=12.3, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(out_dir / f"04_{pos.lower()}_three_tier_head_to_head.png", dpi=220, facecolor=BG)
    plt.close()


def plot_tactical_archetype_map(pool, bm, pos, out_dir: Path):
    fig, ax = plt.subplots(figsize=(12.2, 7.2), facecolor=BG)
    ax.set_facecolor(CARD)

    plot_df = pool.copy()
    bm_raw = bm["raw_series"]

    if pos == "FW":
        x_col, y_col = "sh_p90_adj", "npg_per_sh_adj"
        bm_x, bm_y = bm_raw[x_col], bm_raw[y_col]
        x_lbl = "Shot Volume per 90 (League-Adjusted)"
        y_lbl = "Clinical Conversion — Non-Pen Goals / Shot (Shrunk)"
        title = "FW Tactical Profile Map: Shot Volume vs. Finishing Efficiency (#9 vs. Mobile Winger)"
        q_note = "Top-Right = Clinical High-Volume Finishers (#9) | High Assists/Crosses = Mobile Creators"
    elif pos == "MF":
        plot_df["att_contrib"] = plot_df["npg_p90_adj"] + plot_df["ast_p90_adj"]
        x_col, y_col = "tklw_int_p90_adj", "att_contrib"
        bm_x, bm_y = bm_raw["tklw_int_p90_adj"], bm_raw["npg_p90_adj"] + bm_raw["ast_p90_adj"]
        x_lbl = "Defensive Workrate — Tackles Won + Interceptions / 90 (Adjusted)"
        y_lbl = "Direct Attacking Output — Non-Pen Goals + Assists / 90 (Adjusted)"
        title = "MF Tactical Profile Map: Defensive Workrate vs. Attacking Output (#6 vs. #8 vs. #10)"
        q_note = "Bottom-Right = Holding #6 | Top-Right = Box-to-Box #8 | Top-Left = Creative #10"
    else:
        plot_df["wide_create"] = plot_df["crs_p90_adj"] + 2.0 * plot_df["ast_p90_adj"]
        x_col, y_col = "tklw_int_p90_adj", "wide_create"
        bm_x, bm_y = bm_raw["tklw_int_p90_adj"], bm_raw["crs_p90_adj"] + 2.0 * bm_raw["ast_p90_adj"]
        x_lbl = "Defensive Actions — Tackles Won + Interceptions / 90 (Adjusted)"
        y_lbl = "Wide & Final-Third Production — Crosses + 2×Assists / 90 (Adjusted)"
        title = "DF Tactical Profile Map: Defensive Actions vs. Wide Creation (Center-Back vs. Full-Back)"
        q_note = "Post-2026 FBref excludes aerial duels & progressive passes — validate Center-Backs via video"

    ax.axvline(plot_df[x_col].median(), color="#475569", linestyle=":", linewidth=1.2)
    ax.axhline(plot_df[y_col].median(), color="#475569", linestyle=":", linewidth=1.2)

    for sr_name in SUBROLE_DEFS[pos].keys():
        sub = plot_df[(plot_df["sub_role"] == sr_name) & plot_df["is_realistic_all_ages"]]
        ax.scatter(sub[x_col], sub[y_col], s=52, color=SUBROLE_COLORS[sr_name], alpha=0.55, label=f"Realistic: {sr_name} (n={len(sub)})")

    ax.scatter(bm_x, bm_y, s=310, color=GOLD, marker="*", edgecolors="white", linewidth=1.6, zorder=8, label=bm["display_label"])
    ax.annotate(bm["display_label"], (bm_x, bm_y), xytext=(8, 6), textcoords="offset points", color=GOLD, fontweight="bold", fontsize=8.5)

    for sr_name in SUBROLE_DEFS[pos].keys():
        top_sr = plot_df[(plot_df["sub_role"] == sr_name) & plot_df["is_realistic_u23"]].sort_values("sub_role_score", ascending=False).head(3)
        for _, row in top_sr.iterrows():
            ax.scatter(row[x_col], row[y_col], s=135, color="white", edgecolors=SUBROLE_COLORS[sr_name], linewidth=2, zorder=6)
            ax.annotate(f"{row['Player']} ({fmt_age(row['age_int'])})", (row[x_col], row[y_col]), xytext=(6, 4), textcoords="offset points", color=TEXT, fontsize=8.1, fontweight="bold")

    ax.set_title(title, color=TEXT, fontsize=12.8, fontweight="bold", pad=14)
    ax.set_xlabel(x_lbl, color=MUTED)
    ax.set_ylabel(y_lbl, color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", alpha=0.30)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="upper right", fontsize=8.2)
    fig.text(0.01, 0.01, f"{q_note} | Highlighted markers = Top 3 Realistic U23 (<24) per sub-role", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_dir / f"06_{pos.lower()}_tactical_archetype_map.png", dpi=220, facecolor=BG)
    plt.close()


def plot_feeder_league_yield(pool, pos, out_dir: Path):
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

    ax.set_title(f"Feeder Market Yield ({pos}): Top Leagues by Density of Realistic Top-Quartile Targets", color=GOLD, fontsize=12.8, fontweight="bold", pad=14)
    fig.text(0.01, 0.01, "Excludes top-budget clubs (Track C) & low-sample players (<450 min) | Helps prioritize scouting & video bandwidth", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_dir / f"07_{pos.lower()}_feeder_league_market_yield.png", dpi=220, facecolor=BG)
    plt.close()


if __name__ == "__main__":
    df_all = pd.read_parquet(DATA_DIR / "players_22leagues_2026_27_adjusted.parquet")

    for pos in POSITIONS_TO_RUN:
        out_dir = OUT_ROOT / pos
        out_dir.mkdir(parents=True, exist_ok=True)
        pool, bm, shortlists = run_scouting_engine(df_all, pos=pos, out_dir=out_dir)

        plot_age_vs_output(pool, bm, shortlists, pos, out_dir)
        plot_scorecard(
            bm, shortlists["u23"],
            f"Track A — Estoril Praia Realistic U23 Shortlist ({pos}, <24 yrs | Top 10)",
            out_dir / f"02_{pos.lower()}_u23_shortlist_scorecard.png"
        )
        plot_scorecard(
            bm, shortlists["all_ages"],
            f"Track B — Estoril Praia Realistic All-Ages Shortlist ({pos} | Top 10)",
            out_dir / f"03_{pos.lower()}_all_ages_shortlist_scorecard.png"
        )
        plot_three_tier_comparison(pool, bm, shortlists, pos, out_dir)
        plot_scorecard(
            bm, shortlists["loan_u23"],
            f"Track C — Viable U23 Loan Candidates from Top Clubs ({pos}, <=45% mins | Top 10)",
            out_dir / f"05_{pos.lower()}_stretch_shortlist_scorecard.png",
            show_loan_tag=True
        )
        plot_tactical_archetype_map(pool, bm, pos, out_dir)
        plot_feeder_league_yield(pool, pos, out_dir)

    print("\nConcluido! 7 graficos (Top 10) + 6 CSVs (Top 25 / sub-perfis) gerados para FW, MF e DF.")
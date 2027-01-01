from pathlib import Path
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import percentileofscore
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")
OUT_DIR = Path("outputs/ESTORIL_AUDIT")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0F172A"
CARD = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GOLD = "#F5C518"
ESTORIL_COL = "#FB923C"
BLUE = "#38BDF8"
GREEN = "#34D399"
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

BLUEPRINT_CONFIGS = [
    {
        "tag": "fw",
        "pos": "FW",
        "title": "FW (#9 Striker Upgrade)",
        "estoril_query": None,  # automatico: titular com mais minutos (Yanis Begraoui)
        "lp_label": "LP #9 Prototype",
        "lp_specs": [(r"pavlidis", "FW", None), (r"suarez", "FW", None), (r"\bsamu\b", "FW", "porto")],
        "subrole_filter": None,
    },
    {
        "tag": "mf",
        "pos": "MF",
        "title": "MF (Creative / Attacking Upgrade)",
        "estoril_query": None,  # automatico: titular com mais minutos (Joao Carvalho)
        "lp_label": "LP Creative MF",
        "lp_specs": [(r"veiga", "MF", None)],
        "subrole_filter": None,
    },
    {
        "tag": "df_cb",
        "pos": "DF",
        "title": "DF — Center-Back (DC) Blueprint",
        "estoril_query": "ferreira",  # Ferro (ou titular DC com mais minutos)
        "lp_label": "LP Center-Back Prototype",
        "lp_specs": [(r"bednarek", "DF", None), (r"kiwior", "DF", None)],
        "subrole_filter": "CB",
    },
    {
        "tag": "df_fb",
        "pos": "DF",
        "title": "DF — Full-Back / Wing-Back (DD/DE) Blueprint",
        "estoril_query": "sanchez",  # Ricard Sanchez (lateral titular com mais minutos)
        "lp_label": "LP Full-Back Benchmark",
        "lp_specs": [(r"maxi.*araujo|araujo.*maxi", None, None), (r"araujo", None, "sporting")],
        "subrole_filter": "FB",
    },
]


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


def resolve_lp_prototype(df_all: pd.DataFrame, pool: pd.DataFrame, scaler: StandardScaler, specs: list, weights: np.ndarray, proto_title: str):
    lp_all = df_all[df_all["league"] == "liga_portugal"].copy()
    lp_all["_name_norm"] = lp_all["Player"].apply(norm_text)
    lp_all["_squad_norm"] = lp_all["Squad"].apply(norm_text)

    matched_rows = []
    seen = set()
    for pattern, pos_hint, squad_hint in specs:
        sub = lp_all[lp_all["_name_norm"].str.contains(pattern, regex=True, na=False)]
        if pos_hint and not sub.empty:
            sp = sub[sub["Pos"].str.contains(pos_hint, na=False)]
            if not sp.empty:
                sub = sp
        if squad_hint and not sub.empty:
            ss = sub[sub["_squad_norm"].str.contains(squad_hint, regex=True, na=False)]
            if not ss.empty:
                sub = ss
        if not sub.empty:
            best = sub.sort_values("nineties", ascending=False).iloc[0]
            if best["Player"] not in seen:
                seen.add(best["Player"])
                matched_rows.append(best)

    if not matched_rows:
        lp_pool = pool[pool["league"] == "liga_portugal"]
        lp_reg = lp_pool[(lp_pool["nineties"] >= 5.0) & lp_pool["age_num"].notna()]
        bm_idx = (lp_reg if not lp_reg.empty else lp_pool)["role_score"].idxmax()
        matched_rows = [pool.loc[bm_idx]]

    m_df = pd.DataFrame(matched_rows)
    raw_mean = m_df[ADJ_FEATURES].mean()
    z_vec = scaler.transform(pd.DataFrame([raw_mean], columns=ADJ_FEATURES))[0]
    role_score = float(z_vec @ weights)

    names = m_df["Player"].tolist()
    short_names = [n.split()[-1] if len(n.split()) > 1 else n for n in names]
    if len(names) == 1:
        r0 = m_df.iloc[0]
        label = f"{r0['Player']} ({r0['Squad']}, {fmt_age(r0['age_int'])})"
    else:
        label = f"{proto_title}: {' · '.join(short_names)}"

    return {"label": label, "names": names, "raw_series": raw_mean, "z_vec": z_vec, "role_score": role_score}


def plot_estoril_squad_audit(all_estoril: pd.DataFrame):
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

    labels = [f"[{r['primary_pos']}] {r['Player']} ({fmt_age(r['age_int'])} · {r['nineties']:.1f} 90s)" for _, r in df_plot.iterrows()]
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

    ax.set_title("Estoril Praia 2026/27 Squad Audit: Current Players (>=225 min) vs. Liga Portugal Benchmarks", color=GOLD, fontsize=13, fontweight="bold", pad=14)
    fig.text(0.01, 0.01, "Colors: Green >=75th | Blue 50–74th | Orange 30–49th | Red <30th (Priority Upgrade Zones)", color=MUTED, fontsize=8.2)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(OUT_DIR / "01_estoril_squad_audit_vs_lp.png", dpi=220, facecolor=BG)
    plt.close()


def plot_upgrade_comparison(pool, cfg, est_row, bm, u23_row, exp_row):
    lp_pool = pool[pool["league"] == "liga_portugal"]
    bm_lp_pct = percentileofscore(lp_pool["role_score"], bm["role_score"])
    delta_u23 = u23_row["lp_pct"] - est_row["lp_pct"]
    delta_exp = exp_row["lp_pct"] - est_row["lp_pct"]

    candidates = [
        (f"Estoril Starter: {est_row['Player']} ({fmt_age(est_row['age_int'])}, {est_row['nineties']:.1f} 90s | {est_row['lp_pct']:.0f}th LP)", est_row, ESTORIL_COL),
        (f"LP Reference — {bm['label']} ({bm_lp_pct:.0f}th LP)", bm["raw_series"], GOLD),
        (f"U23 Upgrade: {u23_row['Player']} ({u23_row['Squad']}, {fmt_age(u23_row['age_int'])} · {format_league(u23_row['league'])} | {delta_u23:+.0f} pct vs Estoril)", u23_row, BLUE),
        (f"24+ Upgrade: {exp_row['Player']} ({exp_row['Squad']}, {fmt_age(exp_row['age_int'])} · {format_league(exp_row['league'])} | {delta_exp:+.0f} pct vs Estoril)", exp_row, GREEN),
    ]

    y = np.arange(len(FEATURE_LABELS))
    h = 0.19
    offsets = [1.5 * h, 0.5 * h, -0.5 * h, -1.5 * h]

    fig, ax = plt.subplots(figsize=(12.8, 7.7), facecolor=BG)
    ax.set_facecolor(CARD)

    for (lbl, row, col), off in zip(candidates, offsets):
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
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.2)
    ax.set_title(f"Squad Upgrade Blueprint — {cfg['title']}", color=TEXT, fontsize=12.8, fontweight="bold", pad=14)
    fig.text(0.01, 0.01, "Targets translated to Liga Portugal equivalent strength & shrunk for sample size before computing LP percentiles", color=MUTED, fontsize=8.1)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(OUT_DIR / f"02_upgrade_comparison_{cfg['tag']}.png", dpi=220, facecolor=BG)
    plt.close()


if __name__ == "__main__":
    df_all = pd.read_parquet(DATA_DIR / "players_22leagues_2026_27_adjusted.parquet")
    pools = {}
    estoril_frames = []

    print("\n================ AUDITORIA AO PLANTEL DO ESTORIL PRAIA (2026/27) ================")
    for pos in ["FW", "MF", "DF"]:
        pool = df_all[df_all["primary_pos"] == pos].copy().reset_index(drop=True)
        scaler = StandardScaler()
        Z = scaler.fit_transform(pool[ADJ_FEATURES])
        pool["role_score"] = Z @ ROLE_WEIGHTS[pos]
        lp = pool[pool["league"] == "liga_portugal"]
        pool["lp_pct"] = pool["role_score"].apply(lambda v: round(percentileofscore(lp["role_score"], v), 1))
        pool["global_pct"] = pool["role_score"].apply(lambda v: round(percentileofscore(pool["role_score"], v), 1))
        pools[pos] = (pool, scaler, Z)

        est_squad = pool[pool["Squad"].str.contains("Estoril", case=False, na=False)].sort_values("nineties", ascending=False)
        estoril_frames.append(est_squad)
        print(f"\n--- SETOR {pos} | Plantel Estoril (>=225 min) ---")
        print(est_squad[["Player", "Pos", "age_num", "nineties", "G_PK", "Ast", "role_score", "lp_pct"]].round(2).to_string(index=False))

    all_est = pd.concat(estoril_frames, ignore_index=True)
    all_est[["primary_pos", "Player", "Pos", "age_num", "nineties", "G_PK", "Ast", "role_score", "lp_pct", "global_pct"]].round(2).to_csv(
        OUT_DIR / "estoril_squad_audit.csv", index=False
    )
    plot_estoril_squad_audit(all_est)

    print("\n================ BLUEPRINTS DE UPGRADE (ESTORIL vs. REF LP vs. ALVOS) ================")
    for cfg in BLUEPRINT_CONFIGS:
        pos = cfg["pos"]
        pool, scaler, Z = pools[pos]
        bm = resolve_lp_prototype(df_all, pool, scaler, cfg["lp_specs"], ROLE_WEIGHTS[pos], cfg["lp_label"])

        sim = cosine_similarity(bm["z_vec"].reshape(1, -1), Z)[0]
        sim_pct = ((sim + 1) / 2) * 100
        score_norm = (pool["role_score"] - pool["role_score"].min()) / (pool["role_score"].max() - pool["role_score"].min() + 1e-9) * 100
        pool["tmp_index"] = 0.45 * sim_pct + 0.55 * score_norm

        # Separacao CB vs FB quando aplicavel no setor DF
        cand_pool = pool[~pool["Player"].isin(set(bm["names"]))].copy()
        if cfg["subrole_filter"] == "FB":
            fb_mask = cand_pool["Pos"].str.contains("MF", na=False) | (cand_pool["crs_p90_adj"] >= cand_pool["crs_p90_adj"].median())
            cand_pool = cand_pool[fb_mask]
        elif cfg["subrole_filter"] == "CB":
            cb_mask = (~cand_pool["Pos"].str.contains("MF", na=False)) & (cand_pool["crs_p90_adj"] < cand_pool["crs_p90_adj"].median())
            cand_pool = cand_pool[cb_mask]

        est_squad = pool[pool["Squad"].str.contains("Estoril", case=False, na=False)].sort_values("nineties", ascending=False)
        if cfg["estoril_query"]:
            m = est_squad[est_squad["Player"].apply(norm_text).str.contains(cfg["estoril_query"], na=False)]
            est_row = m.iloc[0] if not m.empty else est_squad.iloc[0]
        else:
            est_row = est_squad.iloc[0]

        top_u23 = cand_pool[cand_pool["is_realistic_u23"]].sort_values("tmp_index", ascending=False).iloc[0]
        top_exp = cand_pool[cand_pool["is_realistic_experienced"]].sort_values("tmp_index", ascending=False).iloc[0]

        print(f"  [{cfg['tag'].upper()}] Estoril: {est_row['Player']} ({est_row['lp_pct']:.0f}th LP) | "
              f"Ref LP: {bm['names']} | U23: {top_u23['Player']} ({top_u23['Squad']}) | 24+: {top_exp['Player']} ({top_exp['Squad']})")
        plot_upgrade_comparison(pool, cfg, est_row, bm, top_u23, top_exp)

    print(f"\nConcluido! Auditoria + 4 blueprints de upgrade guardados em {OUT_DIR}/")
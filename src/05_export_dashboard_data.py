from pathlib import Path
import json
import unicodedata
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

DATA_DIR = Path("data")
OUT_ROOT = Path("outputs")
DASH_DIR = OUT_ROOT / "DASHBOARD"
DASH_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_PATH = DATA_DIR / "players_22leagues_2026_27_adjusted.parquet"
CACHE_PATH = DATA_DIR / "tm_cache.json"
MV_CSV = OUT_ROOT / "MARKET_VALUE" / "all_shortlists_market_value.csv"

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

PCT_COLS = [
    "pct_npg",
    "pct_ast",
    "pct_sh",
    "pct_sot",
    "pct_conv",
    "pct_crs",
    "pct_fld",
    "pct_def",
]

LP_PROTOTYPES = {
    "FW": [
        ("LP #9 Prototype (Pavlidis · Suárez · Samu)", [(r"pavlidis", "FW", None), (r"suarez", "FW", None), (r"\bsamu\b", "FW", "porto")]),
        ("LP Mobile Winger (Prestianni · Schjelderup)", [(r"prestianni", None, None), (r"schjelderup", None, None)]),
    ],
    "MF": [
        ("LP Creative #10 (Gabriel Veiga)", [(r"veiga", "MF", None)]),
        ("LP Holding #6 (Palhinha · Altimira)", [(r"palhinha", "MF", None), (r"altimira", "MF", None)]),
        ("LP Box-to-Box #8 (Froholdt · Altimira)", [(r"froholdt|frodholdt", "MF", None), (r"altimira", "MF", None)]),
    ],
    "DF": [
        ("LP Center-Back (Bednarek · Kiwior)", [(r"bednarek", "DF", None), (r"kiwior", "DF", None)]),
        ("LP Full-Back / WB (Maxi Araújo)", [(r"maxi.*araujo|araujo.*maxi", None, None), (r"araujo", None, "sporting")]),
    ],
}


def norm_text(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower().strip()


def build_tm_url(player: str, tm_id) -> str:
    if tm_id and str(tm_id).strip() and str(tm_id).strip().lower() != "nan":
        return f"https://www.transfermarkt.com/-/profil/spieler/{str(tm_id).strip()}"
    return f"https://www.transfermarkt.com/schnellsuche/ergebnis/schnellsuche?query={quote_plus(str(player))}"


def build_yt_url(player: str, squad: str) -> str:
    return f"https://www.youtube.com/results?search_query={quote_plus(f'{player} {squad} highlights')}"


def compute_lp_percentiles(row_series: pd.Series, lp_pool: pd.DataFrame) -> dict:
    out = {}
    for adj_col, pct_col in zip(ADJ_FEATURES, PCT_COLS):
        out[pct_col] = round(float(percentileofscore(lp_pool[adj_col], row_series[adj_col])), 1)
    return out


def resolve_prototype_row(df_all: pd.DataFrame, lp_pool: pd.DataFrame, pos: str, label: str, specs: list):
    lp_all = df_all[df_all["league"] == "liga_portugal"].copy()
    lp_all["_name_norm"] = lp_all["Player"].apply(norm_text)
    lp_all["_squad_norm"] = lp_all["Squad"].apply(norm_text)

    matched = []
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
                matched.append(best)

    if not matched:
        return None

    m_df = pd.DataFrame(matched)
    mean_adj = m_df[ADJ_FEATURES].mean()
    pcts = compute_lp_percentiles(mean_adj, lp_pool)

    return {
        "group": "LP Prototype",
        "sector": pos,
        "Player": label,
        "Squad": "Liga Portugal",
        "league": "liga_portugal",
        "sub_role": label,
        "track": "prototype",
        "age_num": round(float(m_df["age_num"].mean()), 1),
        "nineties": round(float(m_df["nineties"].mean()), 1),
        "G_PK": int(round(m_df["G_PK"].mean())),
        "Ast": int(round(m_df["Ast"].mean())),
        "npg_p90": round(float(m_df["npg_p90"].mean()), 2),
        "ast_p90": round(float(m_df["ast_p90"].mean()), 2),
        "sh_p90": round(float(m_df["sh_p90"].mean()), 2),
        "crs_p90": round(float(m_df["crs_p90"].mean()), 2),
        "tklw_int_p90": round(float(m_df["tklw_int_p90"].mean()), 2),
        "recruitment_index": np.nan,
        "market_value_str": "Benchmark",
        "contract_expires": "N/A",
        "foot": "N/A",
        "tm_url": "",
        "youtube_url": "",
        **pcts,
    }


def main():
    df_all = pd.read_parquet(PARQUET_PATH)
    df_mv = pd.read_csv(MV_CSV)
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}

    # 1. Enriquecer shortlist com tm_id + URLs clicaveis (Transfermarkt + YouTube)
    tm_ids = []
    for _, r in df_mv.iterrows():
        c = cache.get(f"{r['Player']}|{r['Squad']}", {})
        tm_ids.append(c.get("tm_id", ""))

    df_mv["tm_id"] = tm_ids
    df_mv["tm_url"] = [build_tm_url(r.Player, r.tm_id) for r in df_mv.itertuples()]
    df_mv["youtube_url"] = [build_yt_url(r.Player, r.Squad) for r in df_mv.itertuples()]
    df_mv.to_csv(DASH_DIR / "shortlist_enriched_with_ids.csv", index=False)

    # 2. Construir tabela de perfis para o Comparador Interativo Cara-a-Cara
    h2h_rows = []
    for pos in ["FW", "MF", "DF"]:
        pool = df_all[df_all["primary_pos"] == pos].copy()
        lp_pool = pool[pool["league"] == "liga_portugal"].copy()

        # 2a. Plantel do Estoril Praia neste setor
        est = pool[pool["Squad"].str.contains("Estoril", case=False, na=False)].sort_values("nineties", ascending=False)
        for _, r in est.iterrows():
            pcts = compute_lp_percentiles(r, lp_pool)
            h2h_rows.append({
                "group": "Estoril Squad",
                "sector": pos,
                "Player": r["Player"],
                "Squad": r["Squad"],
                "league": r["league"],
                "sub_role": r["Pos"],
                "track": "estoril",
                "age_num": round(float(r["age_num"]), 1) if pd.notna(r["age_num"]) else np.nan,
                "nineties": round(float(r["nineties"]), 1),
                "G_PK": int(r["G_PK"]),
                "Ast": int(r["Ast"]),
                "npg_p90": round(float(r["npg_p90"]), 2),
                "ast_p90": round(float(r["ast_p90"]), 2),
                "sh_p90": round(float(r["sh_p90"]), 2),
                "crs_p90": round(float(r["crs_p90"]), 2),
                "tklw_int_p90": round(float(r["tklw_int_p90"]), 2),
                "recruitment_index": np.nan,
                "market_value_str": "Current Squad",
                "contract_expires": "N/A",
                "foot": "N/A",
                "tm_url": build_tm_url(r["Player"], None),
                "youtube_url": build_yt_url(r["Player"], r["Squad"]),
                **pcts,
            })

        # 2b. Prototipos da Liga Portugal
        for proto_lbl, specs in LP_PROTOTYPES[pos]:
            p_row = resolve_prototype_row(df_all, lp_pool, pos, proto_lbl, specs)
            if p_row:
                h2h_rows.append(p_row)

        # 2c. Alvos da Shortlist neste setor
        mv_pos = df_mv[df_mv["sector"] == pos].drop_duplicates(subset=["Player", "Squad", "league"])
        merged = mv_pos.merge(
            pool[["Player", "Squad", "league", "npg_p90", "ast_p90", "sh_p90", "crs_p90", "tklw_int_p90"] + ADJ_FEATURES],
            on=["Player", "Squad", "league"],
            how="inner",
        )
        for _, r in merged.iterrows():
            pcts = compute_lp_percentiles(r, lp_pool)
            h2h_rows.append({
                "group": "Shortlist Target",
                "sector": pos,
                "Player": r["Player"],
                "Squad": r["Squad"],
                "league": r["league"],
                "sub_role": r["sub_role"],
                "track": r["track"],
                "age_num": round(float(r["age_num"]), 1) if pd.notna(r["age_num"]) else np.nan,
                "nineties": round(float(r["nineties"]), 1),
                "G_PK": int(r["G_PK"]),
                "Ast": int(r["Ast"]),
                "npg_p90": round(float(r["npg_p90"]), 2),
                "ast_p90": round(float(r["ast_p90"]), 2),
                "sh_p90": round(float(r["sh_p90"]), 2),
                "crs_p90": round(float(r["crs_p90"]), 2),
                "tklw_int_p90": round(float(r["tklw_int_p90"]), 2),
                "recruitment_index": round(float(r["recruitment_index"]), 1) if pd.notna(r["recruitment_index"]) else np.nan,
                "market_value_str": r["market_value_str"],
                "contract_expires": r["contract_expires"] if pd.notna(r["contract_expires"]) else "N/A",
                "foot": r["foot"] if pd.notna(r["foot"]) else "N/A",
                "tm_url": r["tm_url"],
                "youtube_url": r["youtube_url"],
                **pcts,
            })

    h2h_df = pd.DataFrame(h2h_rows)
    h2h_df.to_csv(DASH_DIR / "head_to_head_profiles.csv", index=False)

    print(f"Exportacao concluida em {DASH_DIR}/:")
    print(f"  - shortlist_enriched_with_ids.csv ({len(df_mv)} registos com links Transfermarkt + YouTube)")
    print(f"  - head_to_head_profiles.csv ({len(h2h_df)} perfis: "
          f"{int((h2h_df['group'] == 'Estoril Squad').sum())} Estoril, "
          f"{int((h2h_df['group'] == 'LP Prototype').sum())} Prototipos LP, "
          f"{int((h2h_df['group'] == 'Shortlist Target').sum())} Alvos)")


if __name__ == "__main__":
    main()
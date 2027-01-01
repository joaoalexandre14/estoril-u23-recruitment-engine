from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Fatores de traducao de forca competitiva relativos a Liga Portugal (1.00)
LEAGUE_MULTIPLIERS = {
    "liga_portugal": 1.00,
    "eredivisie": 1.02,
    "belgian_pro_league": 0.98,
    "brasileirao": 0.97,
    "super_lig_turkey": 0.95,
    "liga_argentina": 0.94,
    "liga_mx": 0.92,
    "austrian_bundesliga": 0.90,
    "danish_superliga": 0.90,
    "swiss_super_league": 0.89,
    "2_bundesliga": 0.88,
    "czech_first_league": 0.88,
    "super_league_greece": 0.88,
    "segunda_division": 0.87,
    "scottish_premiership": 0.87,
    "serie_b": 0.86,
    "croatian_hnl": 0.86,
    "ekstraklasa": 0.85,
    "ligue2": 0.84,
    "eliteserien": 0.84,
    "allsvenskan": 0.82,
    "serbian_superliga": 0.82,
}

# Clubes de patamar financeiro superior -> Track C (Emprestimos Sub-23 & Oportunidades de Rotacao)
TOP_TIER_CLUBS = {
    # Portugal
    "Benfica", "Porto", "Sporting CP", "Braga",
    # Holanda & Belgica
    "Ajax", "PSV", "PSV Eindhoven", "Feyenoord", "AZ", "AZ Alkmaar",
    "Club Brugge", "Anderlecht", "Genk", "Union SG",
    # Austria, Suica, Escocia, Dinamarca, Noruega
    "RB Salzburg", "Red Bull Salzburg", "Sturm Graz",
    "Young Boys", "Basel",
    "Celtic", "Rangers",
    "FC Copenhagen", "Midtjylland", "Bodø/Glimt",
    # Croacia, Chequia, Servia, Grecia, Turquia
    "Dinamo Zagreb", "Hajduk Split",
    "Slavia Prague", "Sparta Prague", "Viktoria Plzeň",
    "Crvena Zvezda", "Partizan",
    "Olympiacos", "PAOK", "Panathinaikos", "AEK Athens",
    "Galatasaray", "Fenerbahçe", "Beşiktaş", "Trabzonspor", "Başakşehir",
    # Brasil
    "Flamengo", "Palmeiras", "Botafogo", "Atlético Mineiro", "São Paulo", "Corinthians",
    "Fluminense", "Internacional", "Grêmio", "Cruzeiro", "Bahia", "Santos",
    "RB Bragantino", "Red Bull Bragantino", "Vasco da Gama",
    # Argentina & Mexico
    "River Plate", "Boca Juniors", "Racing Club",
    "América", "Monterrey", "Tigres UANL", "Cruz Azul", "Guadalajara", "Toluca", "Pachuca",
}

ATTACK_RATE_METRICS = ["npg_p90", "ast_p90", "ga_np_p90", "sh_p90", "sot_p90", "crs_p90"]
DUEL_RATE_METRICS = ["fld_p90", "tklw_int_p90"]
SHOT_RATIO_METRICS = ["sot_pct", "npg_per_sh"]


def parse_fbref_age(age_val):
    if pd.isna(age_val):
        return np.nan
    s = str(age_val).strip()
    if "-" in s:
        parts = s.split("-")
        try:
            return float(parts[0]) + float(parts[1]) / 365.0
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_fbref_csv(filepath: Path) -> pd.DataFrame:
    lines = filepath.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    header_idx = 0
    for i, line in enumerate(lines[:6]):
        if "Player" in line and "Squad" in line:
            header_idx = i
            break

    df = pd.read_csv(filepath, skiprows=header_idx)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[df["Player"].notna() & (df["Player"] != "Player")].copy()
    df["Player"] = df["Player"].astype(str).str.strip()
    df["Squad"] = df["Squad"].astype(str).str.strip()
    return df


def to_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index)


def load_league(league_key: str) -> pd.DataFrame:
    std_path = RAW_DIR / f"{league_key}_standard.csv"
    sht_path = RAW_DIR / f"{league_key}_shooting.csv"
    msc_path = RAW_DIR / f"{league_key}_misc.csv"

    std = read_fbref_csv(std_path)
    for c in ["90s", "Gls", "Ast", "G-PK"]:
        std[c] = to_num(std, c)
    std["age_num"] = std["Age"].apply(parse_fbref_age)
    std["primary_pos"] = std["Pos"].astype(str).str.strip().str[:2]

    std_grp = std.groupby(["Player", "Squad"], as_index=False).agg(
        Pos=("Pos", "last"),
        primary_pos=("primary_pos", "last"),
        age_num=("age_num", "mean"),
        nineties=("90s", "sum"),
        Gls=("Gls", "sum"),
        Ast=("Ast", "sum"),
        G_PK=("G-PK", "sum"),
    )

    if sht_path.exists():
        sht = read_fbref_csv(sht_path)
        for c in ["Sh", "SoT"]:
            sht[c] = to_num(sht, c)
        sht_grp = sht.groupby(["Player", "Squad"], as_index=False)[["Sh", "SoT"]].sum()
        merged = std_grp.merge(sht_grp, on=["Player", "Squad"], how="left")
    else:
        print(f"  [Aviso] {sht_path.name} nao encontrado — Sh/SoT a 0.")
        merged = std_grp.copy()
        merged["Sh"] = 0.0
        merged["SoT"] = 0.0

    if msc_path.exists():
        msc = read_fbref_csv(msc_path)
        for c in ["Crs", "Int", "TklW", "Fld"]:
            msc[c] = to_num(msc, c)
        msc_grp = msc.groupby(["Player", "Squad"], as_index=False)[["Crs", "Int", "TklW", "Fld"]].sum()
        merged = merged.merge(msc_grp, on=["Player", "Squad"], how="left")
    else:
        print(f"  [Aviso] {msc_path.name} nao encontrado — Crs/Int/TklW/Fld a 0.")
        for c in ["Crs", "Int", "TklW", "Fld"]:
            merged[c] = 0.0

    for c in ["Sh", "SoT", "Crs", "Int", "TklW", "Fld"]:
        merged[c] = merged[c].fillna(0.0)

    merged["league"] = league_key
    agg = merged.groupby(["Player", "league"], as_index=False).agg(
        Squad=("Squad", "last"),
        Pos=("Pos", "last"),
        primary_pos=("primary_pos", "last"),
        age_num=("age_num", "mean"),
        nineties=("nineties", "sum"),
        Gls=("Gls", "sum"),
        G_PK=("G_PK", "sum"),
        Ast=("Ast", "sum"),
        Sh=("Sh", "sum"),
        SoT=("SoT", "sum"),
        Crs=("Crs", "sum"),
        Int=("Int", "sum"),
        TklW=("TklW", "sum"),
        Fld=("Fld", "sum"),
    )

    agg["league_mult"] = LEAGUE_MULTIPLIERS.get(league_key, 0.85)
    v90 = agg["nineties"].replace(0, np.nan)
    vsh = agg["Sh"].replace(0, np.nan)

    agg["npg_p90"] = agg["G_PK"] / v90
    agg["ast_p90"] = agg["Ast"] / v90
    agg["ga_np_p90"] = (agg["G_PK"] + agg["Ast"]) / v90
    agg["sh_p90"] = agg["Sh"] / v90
    agg["sot_p90"] = agg["SoT"] / v90
    agg["crs_p90"] = agg["Crs"] / v90
    agg["fld_p90"] = agg["Fld"] / v90
    agg["tklw_int_p90"] = (agg["TklW"] + agg["Int"]) / v90
    agg["sot_pct"] = (agg["SoT"] / vsh).fillna(0.0)
    agg["npg_per_sh"] = (agg["G_PK"] / vsh).fillna(0.0)

    return agg


def apply_adjustments(df: pd.DataFrame, prior_90s: float = 5.0, prior_shots: float = 15.0) -> pd.DataFrame:
    # Calcular maximo de 90s por liga ANTES de remover guarda-redes (ancora real de jornadas jogadas)
    df = df.copy()
    df["league_max_90s"] = df.groupby("league")["nineties"].transform("max").replace(0, np.nan)
    df["playtime_share"] = (df["nineties"] / df["league_max_90s"]).clip(0.0, 1.0).fillna(0.0)

    # Manter jogadores de campo com >= 2.5 90s (~225 min) para apanhar jovens emprestaveis em clubes grandes
    df = df[(df["nineties"] >= 2.5) & (df["primary_pos"].isin(["FW", "MF", "DF"]))].copy()

    # 1. Metricas ofensivas/criacao: ajuste total de liga + shrinkage por 90s
    for col in ATTACK_RATE_METRICS:
        translated = df[col] * df["league_mult"]
        pos_mean = translated.groupby(df["primary_pos"]).transform("mean")
        df[f"{col}_adj"] = (df["nineties"] * translated + prior_90s * pos_mean) / (df["nineties"] + prior_90s)

    # 2. Duelos e acoes defensivas: ajuste moderado de liga + shrinkage por 90s
    duel_mult = 0.5 + 0.5 * df["league_mult"]
    for col in DUEL_RATE_METRICS:
        translated = df[col] * duel_mult
        pos_mean = translated.groupby(df["primary_pos"]).transform("mean")
        df[f"{col}_adj"] = (df["nineties"] * translated + prior_90s * pos_mean) / (df["nineties"] + prior_90s)

    # 3. Eficiencia de remate: shrinkage por volume de remates
    for col in SHOT_RATIO_METRICS:
        translated = df[col] * (0.5 + 0.5 * df["league_mult"])
        pos_mean = translated.groupby(df["primary_pos"]).transform("mean")
        df[f"{col}_adj"] = (df["Sh"] * translated + prior_shots * pos_mean) / (df["Sh"] + prior_shots)

    # Faixas etarias (< 24.0 garante que todos os jogadores de 23 anos ficam no Sub-23)
    df["age_int"] = np.floor(df["age_num"])
    df["age_tier"] = pd.cut(
        df["age_num"],
        bins=[0, 23.9999, 28.9999, 99.0],
        labels=["U23 (<=23)", "Prime (24-28)", "Veteran (29+)"],
    )

    not_estoril = ~df["Squad"].str.contains("Estoril", case=False, na=False)
    is_top_club = df["Squad"].isin(TOP_TIER_CLUBS) | (
        (df["league"] == "serbian_superliga") & (df["Squad"] == "Red Star")
    )
    has_age = df["age_num"].notna()

    # --- TRACKS A & B: REALISTAS (clubes acessiveis, >= 450 min) ---
    base_realistic = (df["nineties"] >= 5.0) & (~is_top_club) & not_estoril & has_age
    df["is_realistic_all_ages"] = base_realistic
    df["is_realistic_u23"] = base_realistic & (df["age_num"] < 24.0)
    df["is_realistic_experienced"] = base_realistic & (df["age_num"] >= 24.0)

    # --- TRACK C: EMPRESTIMOS & OPORTUNIDADES EM CLUBES DE TOPO (exclui titulares nucleares >45-50% min) ---
    df["is_loan_u23"] = (
        is_top_club & not_estoril & has_age
        & (df["age_num"] < 24.0)
        & (df["nineties"] >= 2.5)
        & (df["playtime_share"] <= 0.45)
    )
    df["is_stretch_fringe_exp"] = (
        is_top_club & not_estoril & has_age
        & (df["age_num"] >= 24.0)
        & (df["nineties"] >= 3.5)
        & (df["playtime_share"] <= 0.50)
    )
    df["is_stretch_all_ages"] = df["is_loan_u23"] | df["is_stretch_fringe_exp"]
    df["is_stretch_u23"] = df["is_loan_u23"]  # alias de compatibilidade

    # Titulares/pecas nucleares de clubes grandes (>45% U23 ou >50% 24+) — fora de alcance de emprestimo
    df["is_unattainable_star"] = is_top_club & not_estoril & (~df["is_stretch_all_ages"]) & (df["nineties"] >= 5.0)

    df["market_tier"] = np.select(
        [df["is_realistic_all_ages"], df["is_loan_u23"], df["is_stretch_fringe_exp"], df["is_unattainable_star"]],
        ["Realistic", "U23 Loan Candidate (<=45% min)", "Top-Club Fringe (<=50% min)", "Unattainable Top-Club Starter"],
        default="Low Sample / Estoril",
    )
    return df


def main():
    std_files = sorted(RAW_DIR.glob("*_standard.csv"))
    if not std_files:
        raise FileNotFoundError("Coloca os CSVs '*_standard.csv' em data/raw/ primeiro.")

    frames = []
    for f in std_files:
        league_key = f.stem.replace("_standard", "").lower()
        print(f"A processar {league_key}...")
        frames.append(load_league(league_key))

    full_df = pd.concat(frames, ignore_index=True)
    adj_df = apply_adjustments(full_df)
    out_path = DATA_DIR / "players_22leagues_2026_27_adjusted.parquet"
    adj_df.to_parquet(out_path, index=False)

    print(f"\nGuardado em {out_path}")
    print(f"Total jogadores de campo (>=225 min): {len(adj_df):,}")
    print(f"  - Realistas Todas as Idades (>=450 min):           {int(adj_df['is_realistic_all_ages'].sum()):,}")
    print(f"  - Realistas Sub-23 (<24 anos):                     {int(adj_df['is_realistic_u23'].sum()):,}")
    print(f"  - Realistas Experientes (24+ anos):                {int(adj_df['is_realistic_experienced'].sum()):,}")
    print(f"  - Track C1 — Emprestimos U23 Viaveis (<=45% min):  {int(adj_df['is_loan_u23'].sum()):,}")
    print(f"  - Track C2 — Rotacao/Fringe Clubes Topo (<=50%):   {int(adj_df['is_stretch_all_ages'].sum()):,}")
    print(f"  - Excluidos como Titulares de Topo (Unattainable): {int(adj_df['is_unattainable_star'].sum()):,}")
    print("\nDistribuicao por setor:")
    print(adj_df["primary_pos"].value_counts().to_string())


if __name__ == "__main__":
    main()
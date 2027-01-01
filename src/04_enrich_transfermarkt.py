from pathlib import Path
import json
import random
import re
import time
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup

OUT_ROOT = Path("outputs")
MV_OUT_DIR = OUT_ROOT / "MARKET_VALUE"
MV_OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = Path("data/tm_cache.json")

# === CONFIGURACAO ===
POSITIONS = ["FW", "MF", "DF"]
TRACKS = ["u23", "exp", "loan_u23"]
TOP_N_ENRICH = 25            # Top 10 por track (~90 unicos; sobe para 25 depois se quiseres)
REQUEST_DELAY_SEC = 2.6      # Pausa base entre jogadores (com jitter aleatorio)
MAX_RETRIES_PER_PLAYER = 3   # Retentativas automaticas quando o Transfermarkt aplicar cooldown
COOLDOWN_BASE_SEC = 65       # Pausa automatica ao detetar bloqueio HTTP 429/403
ESTORIL_BUDGET_CAP_EUR = 4_000_000
CURRENT_YEAR = 2027

TM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/132.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

BG = "#0F172A"
CARD = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
GOLD = "#F5C518"
BLUE = "#38BDF8"
GREEN = "#34D399"
CORAL = "#FB7185"


class RateLimitError(Exception):
    pass


def norm_text(s: str) -> str:
    if pd.isna(s):
        return ""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower().strip()


def sim_str(a: str, b: str) -> float:
    return SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()


def parse_market_value_eur(val) -> float:
    if val is None or pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val) if val > 0 else np.nan
    s = str(val).strip().lower().replace("€", "").replace(",", ".").replace(" ", "")
    if not s or s in {"-", "n/a", "none"}:
        return np.nan
    m = re.search(r"(\d+(?:\.\d+)?)\s*(bn|m|mio|k|th\.?)?", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    unit = (m.group(2) or "").replace(".", "")
    if unit == "bn":
        return num * 1e9
    if unit in {"m", "mio"}:
        return num * 1e6
    if unit in {"k", "th"}:
        return num * 1e3
    return num


def fmt_eur(val: float) -> str:
    if pd.isna(val) or val <= 0:
        return "N/A"
    if val >= 1e6:
        return f"€{val / 1e6:.2f}M"
    return f"€{val / 1e3:.0f}k"


def parse_contract_year(date_str: str):
    if not date_str or pd.isna(date_str):
        return np.nan
    m = re.search(r"(20\d{2})", str(date_str))
    return int(m.group(1)) if m else np.nan


def safe_get(session: requests.Session, url: str, timeout: int = 14) -> requests.Response:
    r = session.get(url, headers=TM_HEADERS, timeout=timeout)
    if r.status_code in (403, 429, 500, 502, 503, 504):
        raise RateLimitError(f"HTTP {r.status_code}")
    if r.status_code == 200 and len(r.text) < 4000 and "transfermarkt" not in r.text.lower():
        raise RateLimitError("Blocked / challenge page")
    return r


def pick_best_candidate(candidates: list, player_name: str, squad_name: str, age_num: float):
    best, best_score = None, -1.0
    for c in candidates:
        name_score = sim_str(player_name, c.get("name", ""))
        club_score = sim_str(squad_name, c.get("club", ""))

        c_age = c.get("age")
        age_bonus = 0.0
        if c_age is not None and pd.notna(age_num):
            diff = abs(float(c_age) - float(age_num))
            if diff <= 1.5:
                age_bonus = 0.35
            elif diff <= 2.5:
                age_bonus = 0.15
            else:
                age_bonus = -0.60

        total = name_score * 1.0 + club_score * 0.45 + age_bonus
        if total > best_score:
            best_score = total
            best = c

    if best is not None and best_score >= 0.70:
        return best
    return None


def fetch_player_tm(session: requests.Session, player: str, squad: str, age_num: float):
    # Pesquisa sem acentos problematicos primeiro se a original falhar
    queries = [player]
    ascii_name = norm_text(player)
    if ascii_name != player.lower().strip():
        queries.append(ascii_name)

    match = None
    for q in queries:
        url = f"https://www.transfermarkt.com/schnellsuche/ergebnis/schnellsuche?query={requests.utils.quote(q)}"
        r = safe_get(session, url)
        if r.status_code != 200:
            continue

        soup = BeautifulSoup(r.text, "html.parser")
        cands = []
        for tr in soup.select("table.items tbody tr"):
            link = tr.select_one('a[href*="/profil/spieler/"]')
            if not link:
                continue
            id_m = re.search(r"/spieler/(\d+)", link.get("href", ""))
            if not id_m:
                continue
            tm_id = id_m.group(1)
            name = link.get("title") or link.get_text(strip=True)

            club_link = tr.select_one('a[href*="/verein/"]')
            club = (club_link.get("title") or club_link.get_text(strip=True)) if club_link else ""

            c_age = None
            for td in tr.select("td.zentriert"):
                txt = td.get_text(strip=True)
                if txt.isdigit() and 15 <= int(txt) <= 45:
                    c_age = float(txt)
                    break

            mv_td = tr.select_one("td.rechts.hauptlink")
            mv_eur = parse_market_value_eur(mv_td.get_text(strip=True)) if mv_td else np.nan

            cands.append({
                "tm_id": tm_id,
                "name": name,
                "club": club,
                "age": c_age,
                "market_value_eur": mv_eur,
            })

        match = pick_best_candidate(cands, player, squad, age_num)
        if match:
            break
        time.sleep(0.8)

    if not match:
        return None

    tm_id = match["tm_id"]
    mv_eur = match["market_value_eur"]

    # So chama o endpoint JSON se a pesquisa nao devolveu valor de mercado (poupa 33% dos pedidos!)
    if pd.isna(mv_eur):
        try:
            time.sleep(0.6)
            jr = safe_get(session, f"https://www.transfermarkt.com/ceapi/marketValueDevelopment/graph/{tm_id}")
            if jr.status_code == 200:
                pts = jr.json().get("list", [])
                if pts and pts[-1].get("y"):
                    mv_eur = float(pts[-1]["y"])
        except RateLimitError:
            raise
        except Exception:
            pass

    # Ler data de fim de contrato e pe preferido no perfil
    contract_expires = None
    foot = None
    time.sleep(0.8 + random.uniform(0.1, 0.5))
    pr = safe_get(session, f"https://www.transfermarkt.com/a/profil/spieler/{tm_id}")
    if pr.status_code == 200:
        txt = BeautifulSoup(pr.text, "html.parser").get_text(" ", strip=True)
        cm = re.search(
            r"Contract expires:\s*([A-Za-z]{3}\s+\d{1,2},\s+\d{4}|\d{2}[./]\d{2}[./]\d{4}|\d{4}-\d{2}-\d{2})",
            txt,
        )
        if cm:
            contract_expires = cm.group(1)
        fm = re.search(r"Foot:\s*(right|left|both)", txt, re.IGNORECASE)
        if fm:
            foot = fm.group(1).lower()

    return {
        "tm_id": tm_id,
        "tm_name": match["name"],
        "tm_club": match["club"],
        "market_value_eur": None if pd.isna(mv_eur) else float(mv_eur),
        "contract_expires": contract_expires,
        "foot": foot,
        "source": "transfermarkt-direct",
    }


def load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_value_vs_index(df_pos: pd.DataFrame, pos: str):
    plot_df = df_pos[df_pos["market_value_m"].notna() & (df_pos["market_value_m"] > 0)].copy()
    if len(plot_df) < 3:
        print(f"  [Aviso] Poucos valores de mercado para gerar grafico em {pos} (n={len(plot_df)}).")
        return

    fig, ax = plt.subplots(figsize=(12.6, 7.2), facecolor=BG)
    ax.set_facecolor(CARD)

    track_styles = {
        "u23": (BLUE, "o", "Track A — Realistic U23 (<24 yrs)"),
        "exp": (GREEN, "s", "Track B — Realistic Experienced (24+ yrs)"),
        "loan_u23": (CORAL, "D", "Track C — Viable U23 Loan (<=45% min)"),
    }

    for trk, (col, mk, lbl) in track_styles.items():
        sub = plot_df[plot_df["track"] == trk]
        if sub.empty:
            continue
        ax.scatter(
            sub["market_value_m"], sub["recruitment_index"],
            s=100, color=col, marker=mk, alpha=0.88, edgecolors="white", linewidth=0.9, label=lbl, zorder=4
        )

    exp_2027 = plot_df[plot_df["contract_year"] == CURRENT_YEAR]
    if not exp_2027.empty:
        ax.scatter(
            exp_2027["market_value_m"], exp_2027["recruitment_index"],
            s=230, facecolors="none", edgecolors=GOLD, linewidth=2.2, zorder=6,
            label=f"Contract Expiring {CURRENT_YEAR} (Pre-Contract Opportunity)"
        )

    # Linha vertical de referencia de orcamento realista do Estoril (€4M)
    ax.axvline(ESTORIL_BUDGET_CAP_EUR / 1e6, color=GOLD, linestyle=":", linewidth=1.4, alpha=0.85, label="Estoril Accessible Cap (€4.0M)")
    ax.axhline(plot_df["recruitment_index"].median(), color="#475569", linestyle="--", linewidth=1.1, alpha=0.75)

    ax.text(
        plot_df["market_value_m"].min() * 1.02,
        plot_df["recruitment_index"].max() + 0.8,
        "HIGH VALUE EFFICIENCY ZONE\n(High Index · Accessible Market Value)",
        color=GOLD, fontsize=8.4, fontweight="bold", va="top"
    )

    # Rotular os mais relevantes para manter legibilidade limpa
    to_label = pd.concat([
        plot_df[plot_df["contract_year"] == CURRENT_YEAR],
        plot_df[plot_df["track"] == "u23"].nlargest(7, "recruitment_index"),
        plot_df[plot_df["track"] == "exp"].nlargest(4, "recruitment_index"),
        plot_df[plot_df["track"] == "loan_u23"].nlargest(4, "recruitment_index"),
    ]).drop_duplicates(subset=["Player", "Squad"])

    for _, r in to_label.iterrows():
        c_tag = " ★2027" if r.get("contract_year") == CURRENT_YEAR else ""
        ax.annotate(
            f"{r['Player']} ({fmt_eur(r['market_value_eur'])}{c_tag})",
            (r["market_value_m"], r["recruitment_index"]),
            xytext=(6, 4), textcoords="offset points", color=TEXT, fontsize=8.0
        )

    ax.set_xscale("log")
    ax.set_title(f"Market Value Efficiency ({pos}): Transfermarkt Value (€M, log) vs. Recruitment Index", color=GOLD, fontsize=12.8, fontweight="bold", pad=14)
    ax.set_xlabel("Transfermarkt Market Value (€ Millions — Log Scale)", color=MUTED)
    ax.set_ylabel("Recruitment Index (0–100, League-Adjusted & Prototype-Matched)", color=MUTED)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", alpha=0.32)
    ax.legend(facecolor=BG, edgecolor="#334155", labelcolor=TEXT, loc="lower right", fontsize=8.2)
    fig.text(0.01, 0.01, "Source: Transfermarkt valuations + 22-league FBref recruitment model | Gold ring = Contract expires in 2027", color=MUTED, fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(MV_OUT_DIR / f"0{POSITIONS.index(pos) + 1}_{pos.lower()}_value_vs_recruitment_index.png", dpi=220, facecolor=BG)
    plt.close()


def main():
    frames = []
    for pos in POSITIONS:
        for trk in TRACKS:
            csv_path = OUT_ROOT / pos / f"{pos.lower()}_shortlist_{trk}.csv"
            if not csv_path.exists():
                continue
            tmp = pd.read_csv(csv_path).head(TOP_N_ENRICH).copy()
            tmp["sector"] = pos
            tmp["track"] = trk
            frames.append(tmp)

    if not frames:
        raise FileNotFoundError("Nao foram encontradas shortlists em outputs/. Corre primeiro os scripts 01 e 02.")

    all_df = pd.concat(frames, ignore_index=True)
    unique_targets = all_df[["Player", "Squad", "age_num"]].drop_duplicates(subset=["Player", "Squad"]).reset_index(drop=True)

    cache = load_cache()
    session = requests.Session()

    already_ok = sum(
        (f"{r.Player}|{r.Squad}" in cache and cache[f"{r.Player}|{r.Squad}"].get("status") == "ok")
        for r in unique_targets.itertuples()
    )
    print(f"Top {TOP_N_ENRICH} por track -> {len(unique_targets)} jogadores unicos | Ja em cache (OK): {already_ok} | Por consultar: {len(unique_targets) - already_ok}\n")

    for i, row in unique_targets.iterrows():
        key = f"{row['Player']}|{row['Squad']}"
        if key in cache and cache[key].get("status") == "ok":
            continue

        print(f"[{i + 1:02d}/{len(unique_targets)}] A consultar {row['Player']} ({row['Squad']}, {row['age_num']:.1f}y)...", end=" ", flush=True)
        info = None
        rate_limited_out = False

        for attempt in range(1, MAX_RETRIES_PER_PLAYER + 1):
            try:
                info = fetch_player_tm(session, row["Player"], row["Squad"], row["age_num"])
                break
            except RateLimitError as rl:
                wait_s = COOLDOWN_BASE_SEC + (attempt - 1) * 30
                print(f"\n    [Rate-limit {rl} -> pausa automatica de {wait_s}s (tentativa {attempt}/{MAX_RETRIES_PER_PLAYER})]...", flush=True)
                time.sleep(wait_s)
                session = requests.Session()
                if attempt == MAX_RETRIES_PER_PLAYER:
                    rate_limited_out = True
            except Exception as exc:
                print(f"ERRO ({exc})")
                break

        if info:
            info["status"] = "ok"
            cache[key] = info
            print(f"OK -> {fmt_eur(info['market_value_eur'])} | Contrato: {info.get('contract_expires') or 'N/A'}")
        elif rate_limited_out:
            print("Ignorado por rate-limit (volta a correr mais tarde para retomar)")
        else:
            cache[key] = {"status": "not_found"}
            print("Nao encontrado")

        save_cache(cache)
        time.sleep(REQUEST_DELAY_SEC + random.uniform(0.3, 1.1))

    # Juntar dados do Transfermarkt a tabela completa
    mv_eur_list, contract_list, foot_list, tm_id_list = [], [], [], []
    for _, r in all_df.iterrows():
        c = cache.get(f"{r['Player']}|{r['Squad']}", {})
        mv_eur_list.append(c.get("market_value_eur", np.nan))
        contract_list.append(c.get("contract_expires", None))
        foot_list.append(c.get("foot", None))
        tm_id_list.append(c.get("tm_id", None))

    all_df["market_value_eur"] = pd.to_numeric(mv_eur_list, errors="coerce")
    all_df["market_value_m"] = np.round(all_df["market_value_eur"] / 1e6, 2)
    all_df["market_value_str"] = all_df["market_value_eur"].apply(fmt_eur)
    all_df["contract_expires"] = contract_list
    all_df["contract_year"] = all_df["contract_expires"].apply(parse_contract_year)
    all_df["contract_alert"] = np.where(
        all_df["contract_year"] == CURRENT_YEAR,
        f"Pre-Contract ({CURRENT_YEAR})",
        np.where(all_df["contract_year"] == CURRENT_YEAR + 1, f"1yr Left ({CURRENT_YEAR + 1})", ""),
    )
    all_df["budget_tier"] = np.select(
        [
            all_df["contract_year"] == CURRENT_YEAR,
            all_df["track"] == "loan_u23",
            all_df["market_value_eur"] <= ESTORIL_BUDGET_CAP_EUR,
            all_df["market_value_eur"] > ESTORIL_BUDGET_CAP_EUR,
        ],
        [
            "Pre-Contract 2027 (Free)",
            "Loan Structure",
            "Accessible Buy (<=€4M)",
            "Premium Fee (>€4M)",
        ],
        default="Unvalued",
    )
    all_df["foot"] = foot_list
    all_df["tm_id"] = tm_id_list

    all_df["value_efficiency"] = np.round(
        all_df["recruitment_index"] / np.log10(all_df["market_value_eur"].clip(lower=100_000) / 100_000 + 1.0),
        1,
    )

    cols_out = [
        "sector", "track", "Player", "Squad", "league", "sub_role", "age_num", "nineties",
        "min_pct", "G_PK", "Ast", "recruitment_index", "market_value_str", "market_value_m",
        "contract_expires", "contract_alert", "budget_tier", "foot", "value_efficiency"
    ]
    all_df[cols_out].to_csv(MV_OUT_DIR / "all_shortlists_market_value.csv", index=False)

    exp_2027 = all_df[all_df["contract_year"] == CURRENT_YEAR].sort_values("recruitment_index", ascending=False)
    if not exp_2027.empty:
        exp_2027[cols_out].to_csv(MV_OUT_DIR / "expiring_2027_precontract_targets.csv", index=False)

    for pos in POSITIONS:
        pos_df = all_df[all_df["sector"] == pos].copy()
        pos_df[cols_out].to_csv(MV_OUT_DIR / f"{pos.lower()}_shortlists_market_value.csv", index=False)
        plot_value_vs_index(pos_df, pos)

    found_n = int(all_df["market_value_eur"].notna().sum())
    print(f"\n================ RESUMO ENRIQUECIMENTO TRANSFERMARKT ================")
    print(f"Registos enriquecidos com valor de mercado: {found_n}/{len(all_df)}")
    print(f"Alvos em fim de contrato em {CURRENT_YEAR} (pre-acordo livre): {len(exp_2027)}")

    if not exp_2027.empty:
        print("\n--- TOP ALVOS EM FIM DE CONTRATO 2027 ---")
        print(exp_2027[["sector", "track", "Player", "Squad", "age_num", "recruitment_index", "market_value_str", "contract_expires"]].head(15).to_string(index=False))

    print("\n--- TOP 10 MELHOR EFICIENCIA DE VALOR (SUB-23 REALISTAS <=€4M OU FIM CONTRATO) ---")
    u23_val = all_df[
        (all_df["track"] == "u23")
        & all_df["market_value_eur"].notna()
        & ((all_df["market_value_eur"] <= ESTORIL_BUDGET_CAP_EUR) | (all_df["contract_year"] == CURRENT_YEAR))
    ].sort_values("value_efficiency", ascending=False)
    if not u23_val.empty:
        print(u23_val[["sector", "Player", "Squad", "league", "age_num", "recruitment_index", "market_value_str", "contract_expires", "value_efficiency"]].head(12).to_string(index=False))

    print(f"\nFicheiros e graficos guardados em {MV_OUT_DIR}/")


if __name__ == "__main__":
    main()
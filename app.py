from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Estoril Praia 2026/27 — Scouting Engine",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUT_ROOT = Path("outputs")
DASH_SHORTLIST = OUT_ROOT / "DASHBOARD" / "shortlist_enriched_with_ids.csv"
FALLBACK_SHORTLIST = OUT_ROOT / "MARKET_VALUE" / "all_shortlists_market_value.csv"
H2H_PATH = OUT_ROOT / "DASHBOARD" / "head_to_head_profiles.csv"
AUDIT_PATH = OUT_ROOT / "ESTORIL_AUDIT" / "estoril_squad_audit.csv"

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

LEAGUE_PRETTY = {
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

I18N = {
    "EN": {
        "title": "⚽ Estoril Praia 2026/27 — Multi-League Recruitment Engine",
        "caption": (
            "22 Global Leagues (7,049 players >=225 min, FBref) · Liga Portugal Positional Prototypes · "
            "Empirical Bayes Shrinkage · Transfermarkt Valuation & 2027 Contract Screening"
        ),
        "method_expander": "ℹ️ Methodology, Recruitment Index & Data Caveats",
        "method_body": """
* **League-Strength Translation:** Per-90 attacking and creative rates are scaled to Liga Portugal equivalents (`1.00`) using tier multipliers (`0.82` to `1.02`).
* **Empirical Bayes Shrinkage:** Small samples are regressed toward positional averages ($k = 5$ full 90s for rate metrics; $k = 15$ shots for conversion ratios) to eliminate early-season noise.
* **Recruitment Index (0–100):** Combines **55% League-Adjusted Role Score** (positional quality) + **45% Cosine Similarity** against Liga Portugal 2026/27 positional prototypes.
* **Commercial Caveats:** Transfermarkt contract dates for loaned players often show the **loan end date** (e.g., `30/06/2027`) rather than parent-club expiry; verify free-agent status before outreach. Post-2026 FBref tables exclude aerial duels and progressive passes, so Center-Backs require video validation.
""",
        "missing_file": "Data file not found. Please run scripts `01` to `05` first.",
        "sidebar_header": "Scouting Filters",
        "search_lbl": "Search Player or Club",
        "search_ph": "e.g., Montevago, Sylla, Modena...",
        "sector": "Sector",
        "track": "Recruitment Track",
        "subrole": "Tactical Sub-Role",
        "league_filter": "Leagues (optional)",
        "foot_filter": "Preferred Foot",
        "age_range": "Age Range",
        "max_val": "Max Transfermarkt Value (€M)",
        "max_val_help": "Estoril's realistic direct-buy ceiling sits around €3.5M–€4.0M (loans can exceed this).",
        "include_unvalued": "Include unvalued players (N/A)",
        "only_2027": "Only 2027 Expiring Contracts (Pre-Contract)",
        "min_90s": "Minimum 90s Played",
        "presets_lbl": "Quick Scouting Presets (1-click):",
        "preset_all": "🔄 Reset / All",
        "preset_u23": "💎 U23 Buys (<=€3.5M)",
        "preset_2027": "⏳ 2027 Pre-Contracts",
        "preset_loans": "🤝 Viable U23 Loans",
        "tab1": "🎯 Shortlist & Player Card",
        "tab2": "⚔️ Interactive Head-to-Head",
        "tab3": "📊 Estoril Squad Audit",
        "tab4": "🧭 Sub-Roles & League Yield",
        "kpi_targets": "Matching Targets",
        "kpi_accessible": "Accessible Buys (<=€4M)",
        "kpi_2027": "2027 Pre-Contract Flags",
        "kpi_median": "Median Market Value",
        "chart_mv_title": "Market Value Efficiency: Transfermarkt Value (€M) vs. Recruitment Index (Bubble Size = 90s)",
        "chart_mv_x": "Transfermarkt Value (€M, Log Scale)",
        "chart_mv_y": "Recruitment Index (0–100)",
        "chart_mv_cap": "Estoril €4M Cap",
        "chart_mv_2027": "2027 Contract Expiry",
        "chart_mv_empty": "Adjust the sidebar filters to display the market value efficiency chart.",
        "card_title": "🔎 Quick Player Dossier & Video Scouting Links",
        "card_select": "Select a player from the filtered shortlist to inspect:",
        "card_tm_btn": "📈 Open Transfermarkt Profile",
        "card_yt_btn": "🎥 Search Highlights on YouTube",
        "card_empty": "No players match the current filters.",
        "table_title": "Filtered Shortlist Table",
        "download_btn": "⬇️ Download Filtered Shortlist (CSV)",
        "download_file": "estoril_filtered_shortlist_en.csv",
        "h2h_title": "⚔️ Interactive Head-to-Head Comparator (Liga Portugal Percentiles)",
        "h2h_missing": "Run `src/05_export_dashboard_data.py` to enable the interactive Head-to-Head comparator.",
        "h2h_estoril": "Estoril Praia Player",
        "h2h_targets": "External Shortlist Targets (pick 1–2)",
        "h2h_proto": "Liga Portugal Reference Prototype (optional)",
        "h2h_proto_none": "None",
        "h2h_chart_type": "Chart Style",
        "h2h_bars": "Percentile Bars",
        "h2h_radar": "Tactical Radar",
        "h2h_table": "Side-by-Side Statistical & Commercial Summary",
        "h2h_note": "All 8 metrics are league-translated to Liga Portugal strength and reliability-shrunk before computing Liga Portugal positional percentiles (0–100).",
        "audit_title": "Estoril Praia 2026/27 Squad vs. Liga Portugal Percentiles",
        "audit_x": "Liga Portugal Positional Percentile",
        "audit_med": "LP Median (50th)",
        "audit_top25": "Top 25% (75th)",
        "bp_title": "Static Positional Upgrade Blueprints",
        "bp_select": "Select Blueprint",
        "sr_title": "Liga Portugal Sub-Role Prototypes Explorer",
        "sr_arch": "Sub-Role Archetype",
        "sr_proto_lbl": "Liga Portugal Benchmark Prototype:",
        "cap_tac": "{pos} Tactical Archetype Map",
        "cap_yld": "{pos} Feeder League Market Yield",
        "static_note": "Note: Pre-rendered static scouting visuals remain in English for international portfolio presentation.",
        "metric_labels": [
            "Non-Pen Goals / 90",
            "Assists / 90",
            "Shots / 90",
            "Shot Acc. (SoT%)",
            "Conversion (NPG/Sh)",
            "Crosses / 90",
            "Fouls Drawn / 90",
            "TklW + Int / 90",
        ],
        "sectors_map": {"FW": "FW (Forwards)", "MF": "MF (Midfielders)", "DF": "DF (Defenders)"},
        "tracks_map": {
            "u23": "Track A — Realistic U23 (<24)",
            "exp": "Track B — Realistic 24+",
            "loan_u23": "Track C — Viable U23 Loan (<=45% min)",
        },
        "sr_tracks_map": {
            "Realistic U23 (<24)": "Realistic U23 (<24)",
            "Realistic Exp (24+)": "Realistic Experienced (24+)",
            "Viable U23 Loan (<=45% min)": "Viable U23 Loan (<=45% min)",
        },
        "subroles_map": {
            "Striker / Inside Fwd (#9 / PL)": "Striker / Inside Fwd (#9)",
            "Mobile / Creative Winger": "Mobile / Creative Winger",
            "Holding (#6 / MDC)": "Holding (#6)",
            "Box-to-Box (#8 / MC)": "Box-to-Box (#8)",
            "Creative / Wide (#10)": "Creative / Wide (#10)",
            "Center-Back (DC)": "Center-Back (CB)",
            "Full-Back / WB (DD/DE)": "Full-Back / Wing-Back (FB/WB)",
        },
        "budget_map": {
            "Pre-Contract 2027 (Free)": "Pre-Contract 2027 (Free)",
            "Loan Structure": "Loan Structure",
            "Accessible Buy (<=€4M)": "Accessible Buy (<=€4M)",
            "Premium Fee (>€4M)": "Premium Fee (>€4M)",
            "Unvalued": "Unvalued",
        },
        "foot_map": {"Right": "Right", "Left": "Left", "Both": "Both", "N/A": "N/A"},
        "audit_tiers": {
            "top": "Top Quartile (>=75th)",
            "above": "Above Median (50–74th)",
            "below": "Below Median (30–49th)",
            "prio": "Priority Upgrade (<30th)",
        },
        "bp_labels": {
            "fw": "FW — Striker (#9) Upgrade",
            "mf": "MF — Creative Midfielder Upgrade",
            "df_cb": "DF — Center-Back (CB) Blueprint",
            "df_fb": "DF — Full-Back / WB Blueprint",
        },
        "cols": {
            "sector": "Pos",
            "track_label": "Track",
            "Player": "Player",
            "Squad": "Club",
            "league_clean": "League",
            "sub_role_label": "Sub-Role",
            "age_num": "Age",
            "nineties": "90s",
            "min_pct": "Min %",
            "G_PK": "NPG",
            "Ast": "Ast",
            "recruitment_index": "Rec. Index",
            "market_value_str": "TM Value",
            "contract_expires": "Contract",
            "budget_label": "Commercial Tier",
            "foot_label": "Foot",
            "value_efficiency": "Value Eff.",
            "subrole_sim": "Prototype Sim. (%)",
            "subrole_index": "Sub-Role Index",
        },
    },
    "PT": {
        "title": "⚽ Estoril Praia 2026/27 — Motor de Recrutamento Multi-Liga",
        "caption": (
            "22 Ligas Globais (7.049 jogadores >=225 min, FBref) · Protótipos Posicionais da Liga Portugal · "
            "Shrinkage Bayesiano · Avaliação Transfermarkt e Contratos 2027"
        ),
        "method_expander": "ℹ️ Metodologia, Índice de Recrutamento e Ressalvas",
        "method_body": """
* **Tradução de Força da Liga:** As taxas ofensivas e criativas por 90 minutos são ajustadas ao padrão da Liga Portugal (`1,00`) com coeficientes de competitividade (`0,82` a `1,02`).
* **Shrinkage Bayesiano (*Empirical Bayes*):** Amostras reduzidas são puxadas para a média da posição ($k = 5$ jogos completos nas taxas por 90; $k = 15$ remates na eficácia) para evitar ruído estatístico.
* **Índice de Recrutamento (0–100):** Combina **55% Role Score Ajustado** (rendimento puro no setor) + **45% Similaridade de Cosseno** face aos protótipos posicionais da Liga Portugal 2026/27.
* **Ressalvas Comerciais e de Dados:** No Transfermarkt, jogadores emprestados exibem frequentemente a **data de fim do empréstimo** (`30/06/2027`) em vez do contrato com o clube de origem — confirmar sempre antes de abordagem. Os dados FBref pós-2026 não incluem duelos aéreos nem passes progressivos, pelo que centrais (`DC`) exigem validação em vídeo.
""",
        "missing_file": "Ficheiro de dados não encontrado. Corre primeiro os scripts `01` a `05`.",
        "sidebar_header": "Filtros de Scouting",
        "search_lbl": "Pesquisar Jogador ou Clube",
        "search_ph": "ex: Montevago, Sylla, Modena...",
        "sector": "Setor",
        "track": "Via de Recrutamento",
        "subrole": "Sub-Perfil Tático",
        "league_filter": "Ligas (opcional)",
        "foot_filter": "Pé Preferido",
        "age_range": "Faixa Etária",
        "max_val": "Valor Máximo Transfermarkt (€M)",
        "max_val_help": "O teto realista de compra direta do Estoril ronda €3,5M–€4,0M (empréstimos podem exceder).",
        "include_unvalued": "Incluir jogadores sem avaliação (N/A)",
        "only_2027": "Apenas Contratos a Expirar em 2027 (Pré-Acordo)",
        "min_90s": "Mínimo de Jogos Completos (90s)",
        "presets_lbl": "Cenários Rápidos de Scouting (1 clique):",
        "preset_all": "🔄 Limpar / Todos",
        "preset_u23": "💎 Compras Sub-23 (<=€3,5M)",
        "preset_2027": "⏳ Pré-Acordos 2027",
        "preset_loans": "🤝 Empréstimos Sub-23",
        "tab1": "🎯 Alvos & Ficha de Jogador",
        "tab2": "⚔️ Comparador Cara-a-Cara",
        "tab3": "📊 Auditoria ao Plantel",
        "tab4": "🧭 Sub-Perfis & Ligas Feeder",
        "kpi_targets": "Alvos Filtrados",
        "kpi_accessible": "Compras Acessíveis (<=€4M)",
        "kpi_2027": "Fim de Contrato 2027",
        "kpi_median": "Valor Mediano",
        "chart_mv_title": "Eficiência de Valor: Valor Transfermarkt (€M) vs. Índice de Recrutamento (Tamanho = 90s)",
        "chart_mv_x": "Valor de Mercado Transfermarkt (€M, Escala Log)",
        "chart_mv_y": "Índice de Recrutamento (0–100)",
        "chart_mv_cap": "Teto Estoril (€4M)",
        "chart_mv_2027": "Fim de Contrato 2027",
        "chart_mv_empty": "Ajusta os filtros na barra lateral para apresentar o gráfico de eficiência de valor.",
        "card_title": "🔎 Ficha Rápida de Jogador & Atalhos de Vídeo",
        "card_select": "Seleciona um jogador da lista filtrada para consultar:",
        "card_tm_btn": "📈 Abrir Perfil no Transfermarkt",
        "card_yt_btn": "🎥 Pesquisar Lances no YouTube",
        "card_empty": "Nenhum jogador corresponde aos filtros atuais.",
        "table_title": "Lista de Alvos Filtrada",
        "download_btn": "⬇️ Exportar Lista Filtrada (CSV)",
        "download_file": "estoril_alvos_filtrados_pt.csv",
        "h2h_title": "⚔️ Comparador Interativo Cara-a-Cara (Percentis Liga Portugal)",
        "h2h_missing": "Corre `src/05_export_dashboard_data.py` para ativar o Comparador Interativo Cara-a-Cara.",
        "h2h_estoril": "Jogador do Estoril Praia",
        "h2h_targets": "Alvos da Shortlist (escolhe 1–2)",
        "h2h_proto": "Protótipo de Referência da Liga Portugal (opcional)",
        "h2h_proto_none": "Nenhum",
        "h2h_chart_type": "Tipo de Gráfico",
        "h2h_bars": "Barras de Percentis",
        "h2h_radar": "Radar Tático",
        "h2h_table": "Resumo Estatístico e Comercial Lado a Lado",
        "h2h_note": "Todas as 8 métricas são traduzidas para o nível da Liga Portugal e ajustadas pelo shrinkage bayesiano antes de calcular os percentis posicionais da Liga Portugal (0–100).",
        "audit_title": "Plantel Estoril Praia 2026/27 vs. Percentis da Liga Portugal",
        "audit_x": "Percentil Posicional na Liga Portugal",
        "audit_med": "Mediana LP (50.º)",
        "audit_top25": "Top 25% (75.º)",
        "bp_title": "Blueprints Estáticos de Upgrade",
        "bp_select": "Selecionar Blueprint",
        "sr_title": "Explorador de Sub-Perfis (Protótipos da Liga Portugal)",
        "sr_arch": "Arquétipo Tático",
        "sr_proto_lbl": "Protótipo de Referência na Liga Portugal:",
        "cap_tac": "Mapa de Arquétipos Táticos ({pos})",
        "cap_yld": "Rentabilidade de Ligas Feeder ({pos})",
        "static_note": "Nota: Os gráficos estáticos pré-gerados mantêm-se em inglês para apresentação internacional do portefólio.",
        "metric_labels": [
            "Golos s/ Pen. / 90",
            "Assistências / 90",
            "Remates / 90",
            "Precisão Rem. (SoT%)",
            "Conversão (G-PK/Rem)",
            "Cruzamentos / 90",
            "Faltas Sofridas / 90",
            "Desarmes + Interc. / 90",
        ],
        "sectors_map": {"FW": "FW (Avançados)", "MF": "MF (Médios)", "DF": "DF (Defesas)"},
        "tracks_map": {
            "u23": "Track A — Realistas Sub-23 (<24)",
            "exp": "Track B — Realistas 24+",
            "loan_u23": "Track C — Empréstimo Sub-23 Viável (<=45% min)",
        },
        "sr_tracks_map": {
            "Realistic U23 (<24)": "Realistas Sub-23 (<24)",
            "Realistic Exp (24+)": "Realistas Experientes (24+)",
            "Viable U23 Loan (<=45% min)": "Empréstimo Sub-23 Viável (<=45% min)",
        },
        "subroles_map": {
            "Striker / Inside Fwd (#9 / PL)": "Ponta-de-Lança / Avançado Interior (#9 / PL)",
            "Mobile / Creative Winger": "Extremo Móvel / Criativo (EE/ED)",
            "Holding (#6 / MDC)": "Médio Defensivo (#6 / MDC)",
            "Box-to-Box (#8 / MC)": "Médio Centro / Box-to-Box (#8 / MC)",
            "Creative / Wide (#10)": "Médio Criativo / Ala (#10 / MCO)",
            "Center-Back (DC)": "Defesa Central (DC)",
            "Full-Back / WB (DD/DE)": "Lateral / Ala Defensivo (DD/DE)",
        },
        "budget_map": {
            "Pre-Contract 2027 (Free)": "Pré-Acordo 2027 (Livre)",
            "Loan Structure": "Estrutura de Empréstimo",
            "Accessible Buy (<=€4M)": "Compra Acessível (<=€4M)",
            "Premium Fee (>€4M)": "Investimento Elevado (>€4M)",
            "Unvalued": "Sem Avaliação",
        },
        "foot_map": {"Right": "Direito", "Left": "Esquerdo", "Both": "Ambidestro", "N/A": "N/A"},
        "audit_tiers": {
            "top": "Quartil Superior (>=75.º)",
            "above": "Acima da Mediana (50–74.º)",
            "below": "Abaixo da Mediana (30–49.º)",
            "prio": "Upgrade Prioritário (<30.º)",
        },
        "bp_labels": {
            "fw": "FW — Upgrade Ponta-de-Lança (#9)",
            "mf": "MF — Upgrade Médio Criativo",
            "df_cb": "DF — Blueprint Defesa Central (DC)",
            "df_fb": "DF — Blueprint Lateral / Ala (DD/DE)",
        },
        "cols": {
            "sector": "Setor",
            "track_label": "Via",
            "Player": "Jogador",
            "Squad": "Clube",
            "league_clean": "Liga",
            "sub_role_label": "Sub-Perfil",
            "age_num": "Idade",
            "nineties": "90s",
            "min_pct": "% Min",
            "G_PK": "G-PK",
            "Ast": "Ast",
            "recruitment_index": "Índ. Rec.",
            "market_value_str": "Valor TM",
            "contract_expires": "Contrato",
            "budget_label": "Enquadramento",
            "foot_label": "Pé",
            "value_efficiency": "Ef. Valor",
            "subrole_sim": "Sim. Protótipo (%)",
            "subrole_index": "Índ. Sub-Perfil",
        },
    },
}


@st.cache_data
def load_market_data() -> pd.DataFrame:
    src = DASH_SHORTLIST if DASH_SHORTLIST.exists() else FALLBACK_SHORTLIST
    df = pd.read_csv(src)
    df["league_clean"] = df["league"].map(LEAGUE_PRETTY).fillna(df["league"])
    df["contract_alert"] = df["contract_alert"].fillna("")
    df["contract_expires"] = df["contract_expires"].fillna("N/A")
    df["foot_norm"] = df["foot"].fillna("N/A").astype(str).str.strip().str.capitalize()
    df.loc[~df["foot_norm"].isin(["Right", "Left", "Both"]), "foot_norm"] = "N/A"
    df["is_expiring_2027"] = df["contract_alert"].str.contains("2027", na=False)
    if "tm_url" not in df.columns:
        df["tm_url"] = ""
    if "youtube_url" not in df.columns:
        df["youtube_url"] = ""
    return df


@st.cache_data
def load_h2h_data() -> pd.DataFrame:
    if not H2H_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(H2H_PATH)
    df["league_clean"] = df["league"].map(LEAGUE_PRETTY).fillna(df["league"])
    df["foot_norm"] = df["foot"].fillna("N/A").astype(str).str.strip().str.capitalize()
    df.loc[~df["foot_norm"].isin(["Right", "Left", "Both"]), "foot_norm"] = "N/A"
    return df


@st.cache_data
def load_audit_data() -> pd.DataFrame:
    return pd.read_csv(AUDIT_PATH) if AUDIT_PATH.exists() else pd.DataFrame()


@st.cache_data
def load_subrole_data() -> pd.DataFrame:
    frames = []
    for pos in ["FW", "MF", "DF"]:
        p = OUT_ROOT / pos / f"{pos.lower()}_shortlist_by_subrole.csv"
        if p.exists():
            tmp = pd.read_csv(p)
            tmp["sector"] = pos
            tmp["league_clean"] = tmp["league"].map(LEAGUE_PRETTY).fillna(tmp["league"])
            frames.append(tmp)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# === HEADER + BOTAO EN/PT ===
hdr_left, hdr_right = st.columns([5.5, 1.2])
with hdr_right:
    lang = st.radio("🌐 Language / Idioma", options=["EN", "PT"], horizontal=True, key="ui_lang")

T = I18N[lang]

with hdr_left:
    st.title(T["title"])
    st.caption(T["caption"])

with st.expander(T["method_expander"], expanded=False):
    st.markdown(T["method_body"])

if not (DASH_SHORTLIST.exists() or FALLBACK_SHORTLIST.exists()):
    st.error(T["missing_file"])
    st.stop()

df_mv = load_market_data().copy()
df_mv["track_label"] = df_mv["track"].map(T["tracks_map"]).fillna(df_mv["track"])
df_mv["sub_role_label"] = df_mv["sub_role"].map(T["subroles_map"]).fillna(df_mv["sub_role"])
df_mv["budget_label"] = df_mv["budget_tier"].map(T["budget_map"]).fillna(df_mv["budget_tier"])
df_mv["foot_label"] = df_mv["foot_norm"].map(T["foot_map"]).fillna(df_mv["foot_norm"])

ALL_SUBROLES = sorted(df_mv["sub_role"].dropna().unique().tolist())
ALL_LEAGUES = sorted(df_mv["league_clean"].dropna().unique().tolist())
ALL_FEET = ["Right", "Left", "Both", "N/A"]

# === INICIALIZAR ESTADO DOS FILTROS (PARA SUPORTAR PRESETS DE 1 CLIQUE) ===
defaults = {
    "f_search": "",
    "f_sectors": ["FW", "MF", "DF"],
    "f_tracks": ["u23", "exp", "loan_u23"],
    "f_subroles": ALL_SUBROLES,
    "f_leagues": [],
    "f_feet": ALL_FEET,
    "f_age": (17, 32),
    "f_max_val": 6.0,
    "f_unvalued": True,
    "f_only_2027": False,
    "f_min_90s": 4.5,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(mode: str):
    st.session_state["f_search"] = ""
    st.session_state["f_sectors"] = ["FW", "MF", "DF"]
    st.session_state["f_subroles"] = ALL_SUBROLES
    st.session_state["f_leagues"] = []
    st.session_state["f_feet"] = ALL_FEET
    if mode == "all":
        st.session_state["f_tracks"] = ["u23", "exp", "loan_u23"]
        st.session_state["f_age"] = (17, 38)
        st.session_state["f_max_val"] = 35.0
        st.session_state["f_unvalued"] = True
        st.session_state["f_only_2027"] = False
        st.session_state["f_min_90s"] = 2.5
    elif mode == "u23_buys":
        st.session_state["f_tracks"] = ["u23"]
        st.session_state["f_age"] = (17, 24)
        st.session_state["f_max_val"] = 3.5
        st.session_state["f_unvalued"] = False
        st.session_state["f_only_2027"] = False
        st.session_state["f_min_90s"] = 5.0
    elif mode == "exp_2027":
        st.session_state["f_tracks"] = ["u23", "exp", "loan_u23"]
        st.session_state["f_age"] = (17, 35)
        st.session_state["f_max_val"] = 35.0
        st.session_state["f_unvalued"] = True
        st.session_state["f_only_2027"] = True
        st.session_state["f_min_90s"] = 4.5
    elif mode == "loans":
        st.session_state["f_tracks"] = ["loan_u23"]
        st.session_state["f_age"] = (17, 24)
        st.session_state["f_max_val"] = 35.0
        st.session_state["f_unvalued"] = True
        st.session_state["f_only_2027"] = False
        st.session_state["f_min_90s"] = 2.5


# === SIDEBAR FILTERS ===
st.sidebar.header(T["sidebar_header"])

st.sidebar.text_input(T["search_lbl"], placeholder=T["search_ph"], key="f_search")

st.sidebar.multiselect(
    T["sector"],
    options=["FW", "MF", "DF"],
    format_func=lambda k: T["sectors_map"].get(k, k),
    key="f_sectors",
)

st.sidebar.multiselect(
    T["track"],
    options=["u23", "exp", "loan_u23"],
    format_func=lambda k: T["tracks_map"].get(k, k),
    key="f_tracks",
)

avail_subroles = sorted(
    df_mv[df_mv["sector"].isin(st.session_state["f_sectors"])]["sub_role"].dropna().unique().tolist()
)
valid_sr = [s for s in st.session_state["f_subroles"] if s in avail_subroles]
if not valid_sr and avail_subroles:
    st.session_state["f_subroles"] = avail_subroles
else:
    st.session_state["f_subroles"] = valid_sr

st.sidebar.multiselect(
    T["subrole"],
    options=avail_subroles,
    format_func=lambda k: T["subroles_map"].get(k, k),
    key="f_subroles",
)

st.sidebar.multiselect(T["league_filter"], options=ALL_LEAGUES, key="f_leagues")

st.sidebar.multiselect(
    T["foot_filter"],
    options=ALL_FEET,
    format_func=lambda k: T["foot_map"].get(k, k),
    key="f_feet",
)

st.sidebar.slider(T["age_range"], 17, 38, key="f_age")
st.sidebar.slider(T["max_val"], min_value=0.5, max_value=35.0, step=0.5, help=T["max_val_help"], key="f_max_val")
st.sidebar.checkbox(T["include_unvalued"], key="f_unvalued")
st.sidebar.checkbox(T["only_2027"], key="f_only_2027")
st.sidebar.slider(T["min_90s"], 2.5, 25.0, step=0.5, key="f_min_90s")

# Aplicar filtros
mask = (
    df_mv["sector"].isin(st.session_state["f_sectors"])
    & df_mv["track"].isin(st.session_state["f_tracks"])
    & df_mv["sub_role"].isin(st.session_state["f_subroles"])
    & df_mv["foot_norm"].isin(st.session_state["f_feet"])
    & df_mv["age_num"].between(st.session_state["f_age"][0], st.session_state["f_age"][1])
    & (df_mv["nineties"] >= st.session_state["f_min_90s"])
)
if st.session_state["f_leagues"]:
    mask &= df_mv["league_clean"].isin(st.session_state["f_leagues"])
if st.session_state["f_search"].strip():
    q = st.session_state["f_search"].strip().lower()
    mask &= (
        df_mv["Player"].str.lower().str.contains(q, na=False)
        | df_mv["Squad"].str.lower().str.contains(q, na=False)
    )
if st.session_state["f_unvalued"]:
    mask &= df_mv["market_value_m"].isna() | (df_mv["market_value_m"] <= st.session_state["f_max_val"])
else:
    mask &= df_mv["market_value_m"].notna() & (df_mv["market_value_m"] <= st.session_state["f_max_val"])

if st.session_state["f_only_2027"]:
    mask &= df_mv["is_expiring_2027"]

filtered = df_mv[mask].sort_values("recruitment_index", ascending=False).copy()

TRACK_COLORS = {
    T["tracks_map"]["u23"]: "#38BDF8",
    T["tracks_map"]["exp"]: "#34D399",
    T["tracks_map"]["loan_u23"]: "#FB7185",
}

df_h2h = load_h2h_data()
df_audit = load_audit_data()
df_sub = load_subrole_data()

# === 4 TABS ===
tab1, tab2, tab3, tab4 = st.tabs([T["tab1"], T["tab2"], T["tab3"], T["tab4"]])

# ------------------------------------------------------------------
# TAB 1: SHORTLIST EXPLORER + PRESETS + PLAYER CARD
# ------------------------------------------------------------------
with tab1:
    st.caption(T["presets_lbl"])
    p1, p2, p3, p4 = st.columns(4)
    p1.button(T["preset_all"], use_container_width=True, on_click=apply_preset, args=("all",))
    p2.button(T["preset_u23"], use_container_width=True, on_click=apply_preset, args=("u23_buys",))
    p3.button(T["preset_2027"], use_container_width=True, on_click=apply_preset, args=("exp_2027",))
    p4.button(T["preset_loans"], use_container_width=True, on_click=apply_preset, args=("loans",))

    st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(T["kpi_targets"], f"{len(filtered)}")
    k2.metric(T["kpi_accessible"], f"{int((filtered['market_value_m'] <= 4.0).sum())}")
    k3.metric(T["kpi_2027"], f"{int(filtered['is_expiring_2027'].sum())}")
    med_val = filtered["market_value_m"].median()
    k4.metric(T["kpi_median"], f"€{med_val:.2f}M" if pd.notna(med_val) else "N/A")

    plot_df = filtered[filtered["market_value_m"].notna() & (filtered["market_value_m"] > 0)].copy()

    if len(plot_df) >= 2:
        fig = px.scatter(
            plot_df,
            x="market_value_m",
            y="recruitment_index",
            color="track_label",
            color_discrete_map=TRACK_COLORS,
            size="nineties",
            size_max=18,
            log_x=True,
            hover_name="Player",
            hover_data={
                "Squad": True,
                "league_clean": True,
                "sector": True,
                "sub_role_label": True,
                "age_num": ":.1f",
                "nineties": ":.1f",
                "G_PK": True,
                "Ast": True,
                "foot_label": True,
                "market_value_str": True,
                "contract_expires": True,
                "value_efficiency": ":.1f",
                "market_value_m": False,
                "track_label": False,
            },
            labels={
                "market_value_m": T["chart_mv_x"],
                "recruitment_index": T["chart_mv_y"],
                "track_label": T["track"],
                "Squad": T["cols"]["Squad"],
                "league_clean": T["cols"]["league_clean"],
                "sector": T["cols"]["sector"],
                "sub_role_label": T["cols"]["sub_role_label"],
                "age_num": T["cols"]["age_num"],
                "nineties": T["cols"]["nineties"],
                "G_PK": T["cols"]["G_PK"],
                "Ast": T["cols"]["Ast"],
                "foot_label": T["cols"]["foot_label"],
                "market_value_str": T["cols"]["market_value_str"],
                "contract_expires": T["cols"]["contract_expires"],
                "value_efficiency": T["cols"]["value_efficiency"],
            },
            title=T["chart_mv_title"],
            template="plotly_dark",
            height=480,
        )

        exp27 = plot_df[plot_df["is_expiring_2027"]]
        if not exp27.empty:
            fig.add_trace(
                go.Scatter(
                    x=exp27["market_value_m"],
                    y=exp27["recruitment_index"],
                    mode="markers",
                    name=T["chart_mv_2027"],
                    marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=2.5, color="#F5C518")),
                    hoverinfo="skip",
                )
            )

        fig.add_vline(
            x=4.0,
            line_dash="dot",
            line_color="#F5C518",
            annotation_text=T["chart_mv_cap"],
            annotation_position="top right",
        )
        fig.update_layout(
            paper_bgcolor="#0F172A",
            plot_bgcolor="#1E293B",
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=55, b=80),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(T["chart_mv_empty"])

    # --- PLAYER CARD (FICHA RAPIDA + LINKS TRANSFERMARKT / YOUTUBE) ---
    st.subheader(T["card_title"])
    if not filtered.empty:
        filtered["_card_key"] = filtered.apply(
            lambda r: f"{r['Player']} — {r['Squad']} ({r['sector']} · {r['market_value_str']} · Index {r['recruitment_index']:.1f})",
            axis=1,
        )
        sel_card = st.selectbox(T["card_select"], options=filtered["_card_key"].tolist())
        pr = filtered[filtered["_card_key"] == sel_card].iloc[0]

        with st.container(border=True):
            c_info, c_stats, c_links = st.columns([2.2, 2.2, 1.5])
            with c_info:
                st.markdown(f"### {pr['Player']} (`{pr['sector']}`)")
                st.markdown(f"**{pr['Squad']}** · {pr['league_clean']} · **{pr['sub_role_label']}**")
                st.caption(f"{pr['track_label']} · {pr['budget_label']}")
            with c_stats:
                s1, s2, s3 = st.columns(3)
                s1.metric(T["cols"]["recruitment_index"], f"{pr['recruitment_index']:.1f}")
                s2.metric(T["cols"]["market_value_str"], pr["market_value_str"])
                s3.metric(T["cols"]["age_num"], f"{pr['age_num']:.1f}")
                st.markdown(
                    f"**90s:** {pr['nineties']:.1f} ({int(pr['min_pct'])}%) &nbsp;|&nbsp; "
                    f"**G-PK / Ast:** {int(pr['G_PK'])} / {int(pr['Ast'])} &nbsp;|&nbsp; "
                    f"**{T['cols']['foot_label']}:** {pr['foot_label']} &nbsp;|&nbsp; "
                    f"**{T['cols']['contract_expires']}:** {pr['contract_expires']}"
                )
            with c_links:
                if pr["tm_url"]:
                    st.link_button(T["card_tm_btn"], pr["tm_url"], use_container_width=True)
                if pr["youtube_url"]:
                    st.link_button(T["card_yt_btn"], pr["youtube_url"], use_container_width=True)
    else:
        st.warning(T["card_empty"])

    st.subheader(T["table_title"])
    display_cols = [
        "sector", "track_label", "Player", "Squad", "league_clean", "sub_role_label",
        "age_num", "nineties", "min_pct", "G_PK", "Ast",
        "recruitment_index", "market_value_str", "contract_expires",
        "budget_label", "foot_label", "value_efficiency",
    ]
    out_table = filtered[display_cols].rename(columns=T["cols"])
    st.dataframe(out_table, use_container_width=True, hide_index=True)

    st.download_button(
        label=T["download_btn"],
        data=out_table.to_csv(index=False).encode("utf-8"),
        file_name=T["download_file"],
        mime="text/csv",
    )

# ------------------------------------------------------------------
# TAB 2: INTERACTIVE HEAD-TO-HEAD COMPARATOR
# ------------------------------------------------------------------
with tab2:
    st.subheader(T["h2h_title"])
    if df_h2h.empty:
        st.warning(T["h2h_missing"])
    else:
        h_c1, h_c2 = st.columns([1.2, 1.8])
        h2h_pos = h_c1.selectbox(
            T["sector"],
            options=["FW", "MF", "DF"],
            key="h2h_pos",
            format_func=lambda k: T["sectors_map"].get(k, k),
        )
        chart_style = h_c2.radio(
            T["h2h_chart_type"],
            options=["bars", "radar"],
            horizontal=True,
            format_func=lambda k: T["h2h_bars"] if k == "bars" else T["h2h_radar"],
        )

        sec_h2h = df_h2h[df_h2h["sector"] == h2h_pos].copy()
        est_opts = sec_h2h[sec_h2h["group"] == "Estoril Squad"].sort_values("nineties", ascending=False)
        proto_opts = sec_h2h[sec_h2h["group"] == "LP Prototype"]
        tgt_opts = sec_h2h[sec_h2h["group"] == "Shortlist Target"].sort_values("recruitment_index", ascending=False)

        tgt_opts["_lbl"] = tgt_opts.apply(
            lambda r: f"{r['Player']} ({r['Squad']} · {r['market_value_str']} · {r['recruitment_index']:.1f})",
            axis=1,
        )

        s1, s2, s3 = st.columns([1.3, 1.4, 2.0])
        sel_est_name = s1.selectbox(T["h2h_estoril"], options=est_opts["Player"].tolist())

        proto_names = [T["h2h_proto_none"]] + proto_opts["Player"].tolist()
        sel_proto_name = s2.selectbox(T["h2h_proto"], options=proto_names, index=1 if len(proto_names) > 1 else 0)

        default_tgts = tgt_opts["_lbl"].head(2).tolist()
        sel_tgt_lbls = s3.multiselect(
            T["h2h_targets"],
            options=tgt_opts["_lbl"].tolist(),
            default=default_tgts,
            max_selections=3,
        )

        # Montar serie selecionada
        selected_rows = []
        est_row = est_opts[est_opts["Player"] == sel_est_name].iloc[0]
        selected_rows.append((f"Estoril: {est_row['Player']}", est_row, "#FB923C"))

        if sel_proto_name != T["h2h_proto_none"]:
            p_row = proto_opts[proto_opts["Player"] == sel_proto_name].iloc[0]
            selected_rows.append((p_row["Player"], p_row, "#F5C518"))

        tgt_palette = ["#38BDF8", "#34D399", "#A78BFA"]
        for idx, lbl in enumerate(sel_tgt_lbls):
            t_row = tgt_opts[tgt_opts["_lbl"] == lbl].iloc[0]
            selected_rows.append((f"{t_row['Player']} ({t_row['Squad']})", t_row, tgt_palette[idx % len(tgt_palette)]))

        m_labels = T["metric_labels"]

        if chart_style == "bars":
            fig_h2h = go.Figure()
            for name, row, color in selected_rows:
                vals = [float(row[c]) for c in PCT_COLS]
                fig_h2h.add_trace(
                    go.Bar(
                        y=m_labels[::-1],
                        x=vals[::-1],
                        name=name,
                        orientation="h",
                        marker_color=color,
                        text=[f"{v:.0f}" for v in vals[::-1]],
                        textposition="outside",
                    )
                )
            fig_h2h.add_vline(x=50, line_dash="dash", line_color="#94A3B8", opacity=0.75)
            fig_h2h.update_layout(
                barmode="group",
                template="plotly_dark",
                paper_bgcolor="#0F172A",
                plot_bgcolor="#1E293B",
                xaxis=dict(title=T["audit_x"], range=[0, 112]),
                height=520,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                margin=dict(l=20, r=30, t=55, b=40),
            )
            st.plotly_chart(fig_h2h, use_container_width=True)
        else:
            fig_rad = go.Figure()
            theta_closed = m_labels + [m_labels[0]]
            for name, row, color in selected_rows:
                vals = [float(row[c]) for c in PCT_COLS]
                vals_closed = vals + [vals[0]]
                fig_rad.add_trace(
                    go.Scatterpolar(
                        r=vals_closed,
                        theta=theta_closed,
                        fill="toself",
                        opacity=0.65,
                        name=name,
                        line=dict(color=color, width=2.4),
                    )
                )
            fig_rad.update_layout(
                polar=dict(
                    bgcolor="#1E293B",
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="#334155"),
                    angularaxis=dict(gridcolor="#334155"),
                ),
                template="plotly_dark",
                paper_bgcolor="#0F172A",
                height=540,
                legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
                margin=dict(l=40, r=40, t=40, b=70),
            )
            st.plotly_chart(fig_rad, use_container_width=True)

        st.caption(T["h2h_note"])

        st.subheader(T["h2h_table"])
        comp_df = pd.DataFrame([r for _, r, _ in selected_rows])
        comp_df["foot_label"] = comp_df["foot_norm"].map(T["foot_map"]).fillna(comp_df["foot_norm"])
        comp_cols = [
            "Player", "Squad", "league_clean", "age_num", "nineties",
            "G_PK", "Ast", "npg_p90", "ast_p90", "sh_p90", "crs_p90", "tklw_int_p90",
            "market_value_str", "contract_expires", "foot_label",
        ]
        st.dataframe(
            comp_df[comp_cols].rename(columns={
                **T["cols"],
                "npg_p90": "NPG/90",
                "ast_p90": "Ast/90",
                "sh_p90": "Sh/90",
                "crs_p90": "Crs/90",
                "tklw_int_p90": "TklW+Int/90",
            }),
            use_container_width=True,
            hide_index=True,
        )

# ------------------------------------------------------------------
# TAB 3: ESTORIL SQUAD AUDIT
# ------------------------------------------------------------------
with tab3:
    st.subheader(T["audit_title"])
    if not df_audit.empty:
        aud = df_audit.sort_values(["primary_pos", "lp_pct"], ascending=[False, True]).copy()
        aud["label"] = aud.apply(
            lambda r: f"[{r['primary_pos']}] {r['Player']} ({r['nineties']:.1f} 90s)", axis=1
        )
        at = T["audit_tiers"]
        aud["tier"] = np.select(
            [aud["lp_pct"] >= 75, aud["lp_pct"] >= 50, aud["lp_pct"] >= 30],
            [at["top"], at["above"], at["below"]],
            default=at["prio"],
        )
        fig_aud = px.bar(
            aud,
            x="lp_pct",
            y="label",
            color="tier",
            orientation="h",
            color_discrete_map={
                at["top"]: "#34D399",
                at["above"]: "#38BDF8",
                at["below"]: "#FB923C",
                at["prio"]: "#F87171",
            },
            hover_data={"age_num": ":.1f", "G_PK": True, "Ast": True, "role_score": ":.2f", "lp_pct": ":.1f"},
            labels={
                "lp_pct": T["audit_x"],
                "label": "",
                "age_num": T["cols"]["age_num"],
                "G_PK": T["cols"]["G_PK"],
                "Ast": T["cols"]["Ast"],
            },
            template="plotly_dark",
            height=max(480, len(aud) * 28),
        )
        fig_aud.add_vline(x=50, line_dash="dash", line_color="#F8FAFC", annotation_text=T["audit_med"])
        fig_aud.add_vline(x=75, line_dash="dot", line_color="#F5C518", annotation_text=T["audit_top25"])
        fig_aud.update_layout(
            paper_bgcolor="#0F172A",
            plot_bgcolor="#1E293B",
            xaxis=dict(range=[0, 105]),
            margin=dict(l=20, r=20, t=30, b=30),
        )
        st.plotly_chart(fig_aud, use_container_width=True)

    st.subheader(T["bp_title"])
    bp_paths = {
        "fw": OUT_ROOT / "ESTORIL_AUDIT" / "02_upgrade_comparison_fw.png",
        "mf": OUT_ROOT / "ESTORIL_AUDIT" / "02_upgrade_comparison_mf.png",
        "df_cb": OUT_ROOT / "ESTORIL_AUDIT" / "02_upgrade_comparison_df_cb.png",
        "df_fb": OUT_ROOT / "ESTORIL_AUDIT" / "02_upgrade_comparison_df_fb.png",
    }
    sel_bp = st.selectbox(
        T["bp_select"],
        options=list(bp_paths.keys()),
        format_func=lambda k: T["bp_labels"][k],
    )
    if bp_paths[sel_bp].exists():
        st.image(str(bp_paths[sel_bp]), use_container_width=True)
        if lang == "PT":
            st.caption(T["static_note"])

# ------------------------------------------------------------------
# TAB 4: SUB-ROLE PROTOTYPES & SECTOR VISUALS
# ------------------------------------------------------------------
with tab4:
    st.subheader(T["sr_title"])
    if not df_sub.empty:
        c1, c2, c3 = st.columns(3)
        sr_sector = c1.selectbox(
            T["sector"],
            options=["FW", "MF", "DF"],
            key="sr_sec",
            format_func=lambda k: T["sectors_map"].get(k, k),
        )
        sub_s = df_sub[df_sub["sector"] == sr_sector]
        sr_role = c2.selectbox(
            T["sr_arch"],
            options=sorted(sub_s["sub_role"].unique().tolist()),
            format_func=lambda k: T["subroles_map"].get(k, k),
        )
        sr_track = c3.selectbox(
            T["track"],
            options=sorted(sub_s["track"].unique().tolist()),
            format_func=lambda k: T["sr_tracks_map"].get(k, k),
        )

        sr_filt = sub_s[(sub_s["sub_role"] == sr_role) & (sub_s["track"] == sr_track)].sort_values(
            "subrole_index", ascending=False
        )
        if not sr_filt.empty:
            proto_name = sr_filt["lp_prototype"].iloc[0]
            st.markdown(f"**{T['sr_proto_lbl']}** `{proto_name}`")
            sr_cols = [
                "Player", "Squad", "league_clean", "age_num", "nineties",
                "min_pct", "G_PK", "Ast", "subrole_sim", "subrole_index",
            ]
            st.dataframe(
                sr_filt[sr_cols].rename(columns=T["cols"]),
                use_container_width=True,
                hide_index=True,
            )

        col_a, col_b = st.columns(2)
        tac_img = OUT_ROOT / sr_sector / f"06_{sr_sector.lower()}_tactical_archetype_map.png"
        yld_img = OUT_ROOT / sr_sector / f"07_{sr_sector.lower()}_feeder_league_market_yield.png"
        if tac_img.exists():
            col_a.image(str(tac_img), caption=T["cap_tac"].format(pos=sr_sector), use_container_width=True)
        if yld_img.exists():
            col_b.image(str(yld_img), caption=T["cap_yld"].format(pos=sr_sector), use_container_width=True)
        if lang == "PT":
            st.caption(T["static_note"])
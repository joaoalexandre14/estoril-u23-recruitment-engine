# Multi-League Football Recruitment Engine, Squad Audit & Valuation Screening (2026/27) — Estoril Praia Case Study

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://estoril-scouting-engine.streamlit.app/)

**Live Interactive Scouting App (EN / PT):** [estoril-scouting-engine.streamlit.app](https://estoril-scouting-engine.streamlit.app/)  
**Author:** João Alexandre | MSc Candidate in Green Data Science (ISA–ULisboa) · BSc in Geography (IGOT–ULisboa)  
**Data Coverage:** 7,049 outfield players ($\ge 225$ min) across **22 global leagues** (FBref 2026/27 & full-year 2026) + Transfermarkt valuations & contract expiries (210/225 Top-25 targets enriched)  
**Stack:** Python (`pandas`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `plotly`, `streamlit`, `requests`, `beautifulsoup4`)

### Covered Leagues (22)
* **Benchmark & Western Europe (1st Tier):** Liga Portugal (`1.00`), Eredivisie (`1.02`), Belgian Pro League (`0.98`), Scottish Premiership (`0.87`)
* **Big-4 Second Tiers:** 2. Bundesliga (`0.88`), LaLiga 2 / Segunda División (`0.87`), Serie B (`0.86`), Ligue 2 (`0.84`)
* **Central, Eastern & Southern Europe:** Süper Lig (`0.95`), Austrian Bundesliga (`0.90`), Swiss Super League (`0.89`), Czech First League (`0.88`), Super League Greece (`0.88`), Croatian HNL (`0.86`), Ekstraklasa (`0.85`), Serbian SuperLiga (`0.82`)
* **Nordics:** Danish Superliga (`0.90`), Eliteserien (`0.84`), Allsvenskan (`0.82`)
* **Americas:** Brasileirão (`0.97`), Liga Profesional Argentina (`0.94`), Liga MX (`0.92`)

*(Parentheses indicate the Liga Portugal strength-translation multiplier applied in Stage 1.)*

---

## 1. Executive Context & Estoril Praia Squad Diagnosis

Data-driven recruitment for mid-table and development-driven clubs in Liga Portugal must solve four practical constraints simultaneously: cross-league performance translation, small-sample volatility, playing-time realism for loans, and commercial feasibility. Raw per-90 rankings systematically inflate lower-tier volume and surface targets that are either priced out of reach or indispensable starters at top clubs.

This repository implements an end-to-end recruitment pipeline—deployed as an interactive **[bilingual (EN / PT) Streamlit Scouting Dashboard](https://estoril-scouting-engine.streamlit.app/)**—applied to **Estoril Praia's 2026/27 campaign**. Before screening external markets, `src/03_estoril_squad_audit.py` audits Estoril's current squad ($\ge 225$ min) against Liga Portugal positional distributions:

![Estoril Praia 2026/27 Squad Audit vs. Liga Portugal](outputs/ESTORIL_AUDIT/01_estoril_squad_audit_vs_lp.png)

### Key Squad Audit Findings
* **Core Spine & Internal Upside:** **Jordan Holsgrove** ranks in the **92.2nd percentile** among Liga Portugal midfielders (10.3 90s), alongside an emerging U23 profile in **André Neves** (87.0th pct on 2.6 90s). Centrally, starting center-backs **Ismael Sierra (70.2nd)** and **Ferro / Francisco Reis Ferreira (68.4th)** sit comfortably above the league median.
* **Primary Bottleneck — Secondary Goal Threat & Attacking Midfield Output:** **Yanis Begraoui** (59.5th pct, 5 non-penalty goals in 11.9 90s) is the **only pure `FW`** above the 225-minute threshold. Across all 10 `MF`/`MFFW` players—including regular starters João Carvalho (44.8th, 0 G-PK / 2 Ast), André Lacximicant (42.9th, 0 G-PK / 1 Ast), and Axel Camblan (22.7th, 0 G-PK / 1 Ast)—the unit has produced only **3 non-penalty goals combined**.
* **Secondary Priority — Full-Back / Wing-Back Production:** Starting full-back Ricard Sánchez (43.0th pct), Roko Jurišić (37.7th), and rotation defenders Stelios Andreou (26.3rd), Samuel Amissah (23.7th), and Xavi Sintes (18.4th) sit below the league median.

---

## 2. Pipeline Architecture & Interactive App

1. **`src/01_load_and_adjust.py` — Multi-League Ingestion, Translation & Reliability Shrinkage**
   * Merges three FBref tables (**Standard**, **Shooting**, and **Miscellaneous**) across **22 leagues** (66 CSV exports) into a unified Parquet dataset (`7,049` outfield players $\ge 225$ min: `3,349 MF`, `2,555 DF`, `1,145 FW`).
   * **League-Strength Translation:** Translates offensive/creative rates to Liga Portugal equivalents (`1.00`) using tier multipliers from `1.02` (Eredivisie) and `0.98` (Belgian Pro League) down to `0.84` (Ligue 2 / Eliteserien) and `0.82` (Allsvenskan / Serbian SuperLiga). Duel and conversion ratios apply a moderated factor ($0.5 + 0.5 \times \text{mult}$).
   * **Empirical Bayes Shrinkage:** Stabilizes small-sample variance by shrinking per-90 rates toward positional means ($k = 5$ full 90s) and shot-efficiency ratios (`SoT%`, `NPG/Sh`) toward positional means ($k = 15$ shots):
     $$m_{\text{adj}} = \frac{n \cdot m_{\text{translated}} + k \cdot \mu_{\text{pos}}}{n + k}$$
   * **Playtime-Share Loan Screen:** Computes each player's league playtime share ($\text{90s} / \max\text{90s}_{\text{league}}$) to exclude **410 unattainable top-club starters** ($> 45\text{–}50\%$ minutes) from the loan funnel:
     * **Track A — Realistic U23 (`< 24.0` yrs, $\ge 450$ min):** `1,530` accessible acquisition targets.
     * **Track B — Realistic Experienced (`24+` yrs, $\ge 450$ min):** `3,152` immediate-impact targets.
     * **Track C — Viable U23 Loans (`< 24.0` yrs, $\ge 225$ min, $\le 45\%$ playtime share):** `260` top-club rotation prospects seeking regular minutes.

2. **`src/02_target_finder_and_dossier.py` — Liga Portugal Prototypes, Sub-Role Profiling & Shortlisting**
   * Scores candidates via Cosine Similarity (45%) + League-Adjusted Role Score (55%) into a `0–100` **Recruitment Index** against explicit **Liga Portugal 2026/27 positional prototypes**:
     * `FW`: **#9 Striker** (`Vangelis Pavlidis · Luis Suárez · Samu Omorodion`) | **Mobile / Creative Winger** (`Gianluca Prestianni · Andreas Schjelderup`)
     * `MF`: **Holding #6** (`João Palhinha · Sergi Altimira`) | **Box-to-Box #8** (`Victor Froholdt · Sergi Altimira`) | **Creative #10** (`Gabriel Veiga`)
     * `DF`: **Center-Back** (`Jan Bednarek · Jakub Kiwior`) | **Full-Back / WB** (`Maxi Araújo`)
   * Exports **7 visual dossiers (Top 10)** + **6 searchable CSV shortlists (Top 25 / Top 15 per sub-role)** per sector.

3. **`src/03_estoril_squad_audit.py` — Squad Audit & 4-Way Upgrade Blueprints**
   * Generates direct 4-way percentile comparisons (**Estoril Starter vs. Liga Portugal Prototype vs. #1 Realistic U23 vs. #1 Realistic 24+**) for `FW`, `MF`, `DF Center-Back`, and `DF Full-Back`.

4. **`src/04_enrich_transfermarkt.py` — Commercial Feasibility, Market Value & Contract Screening**
   * Enriches the **225 unique shortlisted players** (Top 25 per track across `FW`, `MF`, `DF`) with **Transfermarkt market values, contract expiry dates, and preferred foot** using fuzzy name/age/club matching, adaptive rate-limit cooldowns, and local JSON caching (**210/225 matched, 93.3% coverage**).
   * Segments targets into actionable commercial tiers (**Accessible Buy $\le$ €4.0M**, **Pre-Contract 2027**, **Loan Structure**, and **Premium Fee $>$ €4.0M**) and computes a log-scaled **Value Efficiency** score.

5. **`src/05_export_dashboard_data.py` & `app.py` — Live Interactive Scouting Dashboard**
   * Deployed at **[estoril-scouting-engine.streamlit.app](https://estoril-scouting-engine.streamlit.app/)** with an **EN / PT language toggle**, 1-click scouting presets (U23 Buys `<= €3.5M`, 2027 Pre-Contracts, Viable U23 Loans), interactive Market Value Efficiency scatter plot, quick Player Dossiers, and a **Head-to-Head Comparator** (Radar & Percentile Bars) pitting any Estoril player against any shortlisted target and Liga Portugal prototype.

---

## 3. Priority Sector Shortlists & Upgrade Blueprints

### 3.1 Forwards (`FW` | Pool: 1,145 | LP #9 Prototype: Pavlidis · Suárez · Samu)

| Track | Player | Club (League) | Age | 90s | NPG / Ast | Rec. Index | TM Value | Contract |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A (U23)** | **Daniele Montevago** | Modena (Serie B) | 23.8 | 5.5 | 7 / 1 | **84.9** | €2.50M | 06/2029 |
| **Track A (U23)** | **Samed Baždar** | Sint-Truiden (Belgium Pro) | 22.9 | 9.2 | 8 / 2 | **84.0** | €4.50M | 06/2030 |
| **Track A (U23)** | **Robbie Ure** | Sirius (Allsvenskan) | 21.0 | 14.9 | 15 / 2 | **79.3** | €7.00M | 06/2031 |
| **Track A (U23)** | **Milan Zonneveld** | Sparta Rotterdam (Eredivisie) | 23.2 | 12.7 | 8 / 2 | **77.0** | €3.00M | 06/2029 |
| **Track A (U23)** | **Marco Hoffmann** | Hartberg (Austria BL) | 23.1 | 14.8 | 12 / 1 | **75.8** | €1.50M | N/A |
| **Track A (U23)** | **Tommaso Rubino** | Carrarese (Serie B) | 20.1 | — | — | **71.9** | €2.50M | **06/2027** |
| **Track B (24+)** | **Brynjólfur Willumsson** | Groningen (Eredivisie) | 26.4 | 15.1 | 12 / 1 | **81.7** | €3.00M | **06/2027** |
| **Track B (24+)** | **Ercan Kara** | Rapid Wien (Austria BL) | 31.0 | 12.2 | 10 / 2 | **79.7** | €1.20M | **06/2027** |
| **Track C (Loan)** | **Aaron Bibout** | Genk (Belgium Pro) | 22.3 | 5.0 | 4 / 0 | **70.8** | €4.50M | 06/2030 |
| **Track C (Loan)** | **Belmin Beganovic** | Sturm Graz (Austria BL) | 22.3 | 2.5 | 2 / 0 | **63.5** | €800k | 06/2028 |

*Mobile / Creative Winger U23 profiles (vs. Prestianni · Schjelderup):* **Samuel Krasniqi** (Grasshopper, 22.0y, 93.9% sim), **Jeremías Lázaro** (Instituto, 21.0y, 94.5% sim), and **Lutfi Dalipi** (Vaduz, 20.6y).  
**Searchable Top 25 CSVs:** [Market Value Master](outputs/MARKET_VALUE/fw_shortlists_market_value.csv) · [Realistic U23](outputs/FW/fw_shortlist_u23.csv) · [Realistic 24+](outputs/FW/fw_shortlist_exp.csv) · [Viable U23 Loans](outputs/FW/fw_shortlist_loan_u23.csv) · [By Sub-Role](outputs/FW/fw_shortlist_by_subrole.csv)

![FW Squad Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_fw.png)
![FW Market Value Efficiency](outputs/MARKET_VALUE/01_fw_value_vs_recruitment_index.png)

---

### 3.2 Midfielders & Wide Attackers (`MF` | Pool: 3,349 | LP Creative Benchmark: Gabriel Veiga)

| Track | Player | Club (League) | Age | 90s | NPG / Ast | Rec. Index | TM Value | Contract |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A (U23)** | **Bo Hegland** | Djurgården (Allsvenskan) | 21.0 | 27.8 | 11 / 17 | **81.7** | €11.00M | 12/2029 |
| **Track A (U23)** | **Irakli Yegoian** | Excelsior (Eredivisie) | 22.8 | 15.5 | 3 / 7 | **79.3** | €3.50M | 06/2028 |
| **Track A (U23)** | **Rafik el Arguioui** | Cambuur (Eredivisie) | 21.4 | 16.3 | — | **73.5** | €3.00M | **06/2027** |
| **Track A (U23)** | **Mads Hansen** | Brommapojkarna (Allsvenskan) | 23.0 | — | — | **73.1** | €1.00M | 12/2028 |
| **Track A (U23)** | **Souleymane Keita** | USL Dunkerque (Ligue 2) | 21.0 | — | — | **72.6** | €800k | 06/2029 |
| **Track A (U23)** | **Víctor Fernández** | Valladolid (LaLiga 2) | 19.1 | — | — | **72.2** | €1.20M | **06/2027** |
| **Track A (U23)** | **David Zalazar** | Banfield (Argentina LPF) | 23.0 | — | — | **71.7** | €550k | **12/2027** |
| **Track B (24+)** | **Zlatko Tripić** | Viking (Eliteserien) | 33.0 | 25.4 | 5 / 24 | **95.2** | €900k | 12/2028 |
| **Track B (24+)** | **Emil Frederiksen** | Istra 1961 (Croatia HNL) | 26.3 | 16.5 | 10 / 6 | **80.2** | €3.50M | 06/2028 |
| **Track C (Loan)** | **Claudio Echeverri** | Benfica (Liga Portugal) | 21.0 | 5.5 | 3 / 4 | **83.6** | €18.00M | Loan Target |
| **Track C (Loan)** | **Adam Huram** | Hajduk Split (Croatia HNL) | 17.8 | 6.0 | 2 / 3 | **72.7** | €1.50M | **12/2027** |
| **Track C (Loan)** | **Daniel Rodriguez** | Dinamo Zagreb (Croatia HNL) | 21.4 | 5.5 | 2 / 3 | **71.4** | €2.50M | 06/2030 |

*Sub-role U23 highlights:* **Holding #6** *(vs. Palhinha · Altimira)*: **César Vega** (Atlético Tucumán, 22.0y), **Fodé Sylla** (Sion, 20.7y, 96.4% sim), **Tiago Cravero** (Central Córdoba, 23.0y) · **Box-to-Box #8** *(vs. Froholdt · Altimira)*: **Tiago Andrade** (Moreirense, 21.2y), **Nelson Ishiwatari** (Sint-Truiden, 21.7y).  
**Searchable Top 25 CSVs:** [Market Value Master](outputs/MARKET_VALUE/mf_shortlists_market_value.csv) · [Realistic U23](outputs/MF/mf_shortlist_u23.csv) · [Realistic 24+](outputs/MF/mf_shortlist_exp.csv) · [Viable U23 Loans](outputs/MF/mf_shortlist_loan_u23.csv) · [By Sub-Role](outputs/MF/mf_shortlist_by_subrole.csv)

![MF Squad Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_mf.png)
![MF Market Value Efficiency](outputs/MARKET_VALUE/02_mf_value_vs_recruitment_index.png)

---

### 3.3 Defenders (`DF` | Pool: 2,555 | LP Prototypes: Bednarek · Kiwior [CB] & Maxi Araújo [FB])

| Track | Player | Club (League) | Age | 90s | Sub-Role | Rec. Index | TM Value | Contract |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Track A (U23)** | **Petar Sukacev** | Vojvodina (Serbia SL) | 21.4 | 16.0 | Full-Back / WB | **71.8** | €2.00M | 06/2029 |
| **Track A (U23)** | **Neil Glossoa** | Artis Brno (Czech 1st) | 22.3 | 13.4 | Full-Back / WB | **71.1** | €1.30M | **06/2027** |
| **Track A (U23)** | **Max Scholze** | Estrela (Liga Portugal) | 21.7 | 9.5 | Center-Back (DC) | **70.1** | €3.00M | 06/2028 |
| **Track A (U23)** | **Ruben Dantas Fernandes** | Luzern (Swiss SL) | 23.6 | 14.3 | Full-Back / WB | **68.5** | €1.00M | 06/2029 |
| **Track A (U23)** | **James Ndjeungoue** | Kortrijk (Belgium Pro) | 23.8 | 10.3 | Center-Back (DC) | **68.2** | €1.00M | 06/2028 |
| **Track A (U23)** | **Adem Arous** | Kasımpaşa (Süper Lig) | 22.5 | 11.0 | Center-Back (DC) | **68.2** | €4.00M | N/A |
| **Track A (U23)** | **Ludvig Svanberg** | Mjällby (Allsvenskan) | 23.0 | 5.4 | Center-Back (DC) | **67.8** | €400k | 12/2029 |
| **Track B (24+)** | **Deyovaisio Zeefuik** | Hertha BSC (2. Bundesliga) | 28.8 | 9.6 | Center-Back (DC) | **76.9** | €1.00M | **06/2027** |
| **Track B (24+)** | **Marco Rente** | Groningen (Eredivisie) | 29.9 | 6.6 | Center-Back (DC) | **72.6** | €1.30M | **06/2027** |
| **Track C (Loan)** | **Leandro Morgalla** | RB Salzburg (Austria BL) | 22.3 | 5.6 | Center-Back (DC) | **64.5** | €3.00M | 06/2028 |

*Full-Back / Wing-Back U23 highlights (vs. Maxi Araújo):* **Mateo Del Blanco** (Unión, 22.0y, €4.0M), **Deni Dashaev** (Start, 21.0y, 89.3% sim), and **Mario García** (Widzew Łódź, 23.3y, 87.8% sim).  
**Searchable Top 25 CSVs:** [Market Value Master](outputs/MARKET_VALUE/df_shortlists_market_value.csv) · [Realistic U23](outputs/DF/df_shortlist_u23.csv) · [Realistic 24+](outputs/DF/df_shortlist_exp.csv) · [Viable U23 Loans](outputs/DF/df_shortlist_loan_u23.csv) · [By Sub-Role](outputs/DF/df_shortlist_by_subrole.csv)

![DF Center-Back Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_df_cb.png)
![DF Market Value Efficiency](outputs/MARKET_VALUE/03_df_value_vs_recruitment_index.png)

---

## 4. Commercial Efficiency & 2027 Pre-Contract Watchlist

Adding Transfermarkt valuations fundamentally reshaped the statistical shortlists: several high-ranking Track A profiles from feeder leagues already carry **€7M–€18M valuations** (e.g., *Bo Hegland* €11M, *Sondre Ørjasæter* €18M, *Kévin Pedro* €12M, *Robbie Ure* €7M), placing them outside Estoril's direct purchase ceiling (`<= €4.0M`).

Conversely, the commercial filter surfaced **42 players across the three sectors with contracts expiring in 2027** alongside high-efficiency U23 buys between **€400k and €3.5M**:
* **[Full Market-Value Enriched Master Table (225 Targets)](outputs/MARKET_VALUE/all_shortlists_market_value.csv)**
* **[42 Expiring-2027 Pre-Contract Watchlist CSV](outputs/MARKET_VALUE/expiring_2027_precontract_targets.csv)**

![FW Feeder League Market Yield](outputs/FW/07_fw_feeder_league_market_yield.png)

---

## 5. Methodological Assumptions & Limitations

1. **Post-January 2026 FBref Feature Scope:** Following the removal of Opta advanced metrics (`xG`, `xAG`, progressive passes/carries, aerial duels) from FBref, this pipeline relies strictly on Standard, Shooting, and Miscellaneous totals. Ball progression and aerial dominance require video validation—particularly for Center-Backs.
2. **Transfermarkt Loan Expiry vs. Parent-Club Contract:** On Transfermarkt, players currently out on loan often display their **loan end date** (e.g., `30/06/2027`) in the contract field rather than their parent-club contract expiry (likely applicable to high-value 2027 flags such as *Gift Orban* €12M, *Artem Stepanov* €10M, or *Isaac Babadi* €3M). Every 2027 flag must be verified as a true free-agent expiry versus a loan return before initiating pre-contract talks.
3. **Playtime-Share Loan Screen & Edge Cases:** Filtering top-club loan candidates to $\le 45\%$ league playtime share eliminates core starters (e.g., Prestianni, Schjelderup, Givairo Read) but cannot automatically separate tactical bench players from **injured starters** returning to fitness. Common single-name homonyms in large South American squads can also inflate raw league-max `90s`; all Track C candidates must be cross-checked against injury logs and club appearances.
4. **Calendar-Year vs. Winter-Season Variance:** Full-year 2026 leagues (Brasileirão, Argentina LPF, Allsvenskan, Eliteserien) offer larger samples than mid-season 2026/27 European leagues. Empirical Bayes shrinkage ($k=5$ 90s) tempers small-sample spikes, but winter targets under ~7 full 90s should be checked against 2025/26 logs.

---

## 6. Repository Structure & Execution

```text
estoril-u23-recruitment-engine/
├── app.py                              # Bilingual (EN/PT) Streamlit interactive scouting dashboard
├── src/
│   ├── 01_load_and_adjust.py           # Ingests 22 leagues, translates rates, shrinks & flags loan viability
│   ├── 02_target_finder_and_dossier.py # LP role prototypes, Top-10 charts & Top-25 / sub-role CSVs
│   ├── 03_estoril_squad_audit.py       # Estoril 2026/27 squad audit & 4 positional upgrade blueprints
│   ├── 04_enrich_transfermarkt.py      # Transfermarkt value/contract enrichment & value-efficiency plots
│   └── 05_export_dashboard_data.py     # Exports lightweight Head-to-Head & player-card datasets for Streamlit
├── outputs/
│   ├── DASHBOARD/                      # Pre-computed CSVs powering the live Streamlit app
│   ├── ESTORIL_AUDIT/                  # Squad audit CSV + 5 comparison visuals (Audit, FW, MF, CB, FB)
│   ├── MARKET_VALUE/                   # 3 Value-vs-Index plots + enriched master & 2027 expiring CSVs
│   ├── FW/                             # 7 Top-10 visuals + 6 Top-25 / sub-role CSVs
│   ├── MF/                             # 7 Top-10 visuals + 6 Top-25 / sub-role CSVs
│   └── DF/                             # 7 Top-10 visuals + 6 Top-25 / sub-role CSVs
├── requirements.txt
├── .gitignore
└── README.md
```

### How to Run Locally
Export the 22 leagues' FBref player tables (`<league>_standard.csv`, `<league>_shooting.csv`, `<league>_misc.csv`) into `data/raw/`, then run:

```bash
pip install -r requirements.txt
python src/01_load_and_adjust.py
python src/02_target_finder_and_dossier.py
python src/03_estoril_squad_audit.py
python src/04_enrich_transfermarkt.py
python src/05_export_dashboard_data.py
streamlit run app.py
```

---

## 7. Related Work
* **[Midfield Recruitment & Spatial Profiling (StatsBomb Open Data)](https://github.com/joaoalexandre14/football-recruitment-spatial-scouting):** Custom 12×8 spatial Markov Expected Threat (xT) model, PCA/K-Means tactical clustering, and open-play spatial progression maps across 187,924 UEFA Euro 2024 events.
# Multi-League Football Recruitment Engine & Squad Audit (2026/27) — Estoril Praia Case Study

**Author:** João Alexandre | MSc Candidate in Green Data Science (ISA–ULisboa) · BSc in Geography (IGOT–ULisboa)  
**Data Coverage:** 7,049 outfield players ($\ge 225$ min) across 22 global leagues (2026/27 winter leagues & full-year 2026 competitions, FBref)  
**Stack:** Python (`pandas`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`)

---

## 1. Executive Context & Estoril Praia Squad Diagnosis

Data-driven recruitment for mid-table and development-focused clubs in Liga Portugal requires solving three practical problems: cross-league performance translation, small-sample volatility, and financial feasibility. Raw per-90 rankings systematically overvalue lower-tier volume and surface players who are either financially unreachable or indispensable starters at top clubs.

This repository implements a reproducible three-stage recruitment pipeline tailored to **Estoril Praia's 2026/27 campaign**. Before screening external targets, `src/03_estoril_squad_audit.py` audits Estoril's current squad ($\ge 225$ min) against Liga Portugal positional distributions:

![Estoril Praia 2026/27 Squad Audit vs. Liga Portugal](outputs/ESTORIL_AUDIT/01_estoril_squad_audit_vs_lp.png)

### Key Squad Audit Findings
* **Core Spine & Internal Upside:** **Jordan Holsgrove** ranks in the **92.2nd percentile** among Liga Portugal midfielders (10.3 90s), supported by an emerging U23 profile in **André Neves** (87.0th pct on a small 2.6 90s sample). Centrally, starting center-backs **Ismael Sierra (70.2nd)** and **Ferro / Francisco Reis Ferreira (68.4th)** sit comfortably above the league median.
* **Primary Bottleneck — Secondary Goal Threat & Attacking Midfield Output:** **Yanis Begraoui** (59.5th pct, 5 non-penalty goals in 11.9 90s) is the **only pure `FW`** above the 225-minute threshold. Across all 10 `MF`/`MFFW` players—including regular starters João Carvalho (44.8th, 0 G-PK / 2 Ast), André Lacximicant (42.9th, 0 G-PK / 1 Ast), and Axel Camblan (22.7th, 0 G-PK / 1 Ast)—the unit has produced only **3 non-penalty goals combined**.
* **Secondary Priority — Full-Back / Wing-Back Production:** Starting full-back Ricard Sánchez (43.0th pct), Roko Jurišić (37.7th), and depth defenders Stelios Andreou (26.3rd), Samuel Amissah (23.7th), and Xavi Sintes (18.4th) fall below the Liga Portugal median.

---

## 2. Pipeline Architecture & Methodology

1. **`src/01_load_and_adjust.py` — Multi-League Ingestion, Translation & Reliability Shrinkage**
   * Consolidates three FBref player tables (**Standard**, **Shooting**, and **Miscellaneous**) across **22 leagues** (66 CSV exports) into a Parquet dataset (`7,049` outfield players $\ge 225$ min: `3,349 MF`, `2,555 DF`, `1,145 FW`).
   * **League-Strength Translation:** Adjusts attacking and creative rates to Liga Portugal equivalents (`1.00`) using tier multipliers from `1.02` (Eredivisie) and `0.98` (Belgian Pro League) down to `0.84` (Ligue 2 / Eliteserien) and `0.82` (Allsvenskan / Serbian SuperLiga). Defensive and shot-efficiency ratios apply a moderated factor ($0.5 + 0.5 \times \text{mult}$).
   * **Empirical Bayes Shrinkage:** Stabilizes small samples by shrinking per-90 rates toward positional means ($k = 5$ full 90s) and conversion ratios (`SoT%`, `NPG/Sh`) toward positional means ($k = 15$ shots):
     $$m_{\text{adj}} = \frac{n \cdot m_{\text{translated}} + k \cdot \mu_{\text{pos}}}{n + k}$$
   * **3-Tier Market & Playtime-Share Segmentation:** Rather than treating every player at a top-budget club as a loan option, the model computes each player's **league playtime share** ($\text{90s} / \max\text{90s}_{\text{league}}$) and excludes **410 unattainable top-club starters** (e.g., regular starters above 45–50% of league minutes):
     * **Track A — Realistic U23 (`< 24.0` yrs, $\ge 450$ min):** `1,530` accessible acquisition targets.
     * **Track B — Realistic Experienced (`24+` yrs, $\ge 450$ min):** `3,152` immediate-impact targets.
     * **Track C — Viable U23 Loans from Top Clubs (`< 24.0` yrs, $\ge 225$ min, $\le 45\%$ playtime share):** `260` rotation prospects seeking first-team minutes (`741` total top-club fringe options $\le 50\%$ minutes).

2. **`src/02_target_finder_and_dossier.py` — Liga Portugal Prototypes, Sub-Role Profiling & Shortlisting**
   * **Role-Specific Liga Portugal Benchmarks:** Instead of matching against a single arbitrary leader, candidates are scored via Cosine Similarity (45%) + League-Adjusted Role Score (55%) against explicit **Liga Portugal 2026/27 positional prototypes**:
     * `FW`: **#9 Striker** (`Vangelis Pavlidis · Luis Suárez · Samu Omorodion`) | **Mobile / Creative Winger** (`Gianluca Prestianni · Andreas Schjelderup`)
     * `MF`: **Holding #6** (`João Palhinha · Sergi Altimira`) | **Box-to-Box #8** (`Victor Froholdt · Sergi Altimira`) | **Creative #10** (`Gabriel Veiga`)
     * `DF`: **Center-Back** (`Jan Bednarek · Jakub Kiwior`) | **Full-Back / WB** (`Maxi Araújo`)
   * Generates **7 visual dossiers (Top 10)** + **6 searchable CSV shortlists (Top 25 / Top 15 per sub-role)** for every sector.

3. **`src/03_estoril_squad_audit.py` — Squad Audit & 4-Way Upgrade Blueprints**
   * Compares Estoril's current starters directly against the Liga Portugal prototype and top realistic targets across four separate blueprints (`FW`, `MF`, `DF Center-Back`, and `DF Full-Back`).

---

## 3. Priority Sector Shortlists & Upgrade Blueprints

### 3.1 Forwards (`FW` | Pool: 1,145 | LP #9 Prototype: Pavlidis · Suárez · Samu)

| Track | Player | Club (League) | Age | 90s | Min % | NPG / Ast | Sim. | Rec. Index |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A (U23)** | **Daniele Montevago** | Modena (Serie B) | 23.8 | 5.5 | 29% | 7 / 1 | 97.8% | **84.9** |
| **Track A (U23)** | **Samed Baždar** | Sint-Truiden (Belgium Pro) | 22.9 | 9.2 | 57% | 8 / 2 | 98.9% | **84.0** |
| **Track A (U23)** | **José Romero** | Tigre (Argentina LPF) | 22.0 | 8.8 | 19% | 7 / 2 | 97.5% | **80.3** |
| **Track A (U23)** | **Robbie Ure** | Sirius (Allsvenskan) | 21.0 | 14.9 | 50% | 15 / 2 | 82.8% | **79.3** |
| **Track A (U23)** | **Milan Zonneveld** | Sparta Rotterdam (Eredivisie) | 23.2 | 12.7 | 75% | 8 / 2 | 98.6% | **77.0** |
| **Track A (U23)** | **Paulos Abraham** | Hammarby (Allsvenskan) | 23.0 | 26.4 | 88% | 18 / 6 | 96.4% | **76.7** |
| **Track A (U23)** | **Marcus Reed** | Aalesund (Eliteserien) | 17.0 | 13.5 | 45% | 11 / 4 | 93.4% | **76.2** |
| **Track B (24+)** | **Gift Orban** | Amedspor (Süper Lig) | 24.5 | 14.2 | 89% | 15 / 4 | 96.8% | **89.2** |
| **Track B (24+)** | **Brynjólfur Willumsson** | Groningen (Eredivisie) | 26.4 | 15.1 | 89% | 12 / 1 | 94.6% | **81.7** |
| **Track C (U23 Loan)** | **Franculino Djú** | Trabzonspor (Süper Lig) | 22.5 | 4.7 | 29% | 4 / 2 | 90.9% | **78.2** |
| **Track C (U23 Loan)** | **Aaron Bibout** | Genk (Belgium Pro) | 22.3 | 5.0 | 31% | 4 / 0 | 89.0% | **70.8** |

*Mobile / Creative Winger U23 profiles (benchmarked vs. Prestianni · Schjelderup):* **Samuel Krasniqi** (Grasshopper, 22.0y, 93.9% sim), **Jeremías Lázaro** (Instituto, 21.0y, 94.5% sim), and **Lutfi Dalipi** (Vaduz, 20.6y).  
**Full searchable Top 25 CSVs:** [Realistic U23](outputs/FW/fw_shortlist_u23.csv) · [Realistic 24+](outputs/FW/fw_shortlist_exp.csv) · [Viable U23 Loans](outputs/FW/fw_shortlist_loan_u23.csv) · [By Sub-Role](outputs/FW/fw_shortlist_by_subrole.csv)

![FW Squad Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_fw.png)
![FW Tactical Archetype Map](outputs/FW/06_fw_tactical_archetype_map.png)

---

### 3.2 Midfielders & Wide Attackers (`MF` | Pool: 3,349 | LP Creative Benchmark: Gabriel Veiga)

| Track | Player | Club (League) | Age | 90s | Min % | NPG / Ast | Sub-Role | Rec. Index |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Track A (U23)** | **Bo Hegland** | Djurgården (Allsvenskan) | 21.0 | 27.8 | 93% | 11 / 17 | Creative / Wide (#10) | **81.7** |
| **Track A (U23)** | **Victor Lind** | Hammarby (Allsvenskan) | 22.0 | 26.3 | 88% | 9 / 13 | Box-to-Box (#8) | **81.0** |
| **Track A (U23)** | **Yusuf Demir** | Rapid Wien (Austria BL) | 23.6 | 15.0 | 94% | 4 / 6 | Box-to-Box (#8) | **80.4** |
| **Track A (U23)** | **Irakli Yegoian** | Excelsior (Eredivisie) | 22.8 | 15.5 | 91% | 3 / 7 | Box-to-Box (#8) | **79.3** |
| **Track A (U23)** | **Thom van Bergen** | Groningen (Eredivisie) | 23.0 | 16.8 | 99% | 12 / 5 | Box-to-Box (#8) | **77.9** |
| **Track A (U23)** | **Sondre Ørjasæter** | Twente (Eredivisie) | 23.1 | 11.7 | 69% | 3 / 9 | Creative / Wide (#10) | **77.1** |
| **Track A (U23)** | **Tiago Andrade** | Moreirense (Liga Portugal) | 21.2 | 9.1 | 57% | 3 / 3 | Box-to-Box (#8) | **75.0** |
| **Track B (24+)** | **Zlatko Tripić** | Viking (Eliteserien) | 33.0 | 25.4 | 85% | 5 / 24 | Creative / Wide (#10) | **95.2** |
| **Track B (24+)** | **Emil Frederiksen** | Istra 1961 (Croatia HNL) | 26.3 | 16.5 | 92% | 10 / 6 | Creative / Wide (#10) | **80.2** |
| **Track C (U23 Loan)** | **Claudio Echeverri** | Benfica (Liga Portugal) | 21.0 | 5.5 | 34% | 3 / 4 | Creative / Wide (#10) | **83.6** |
| **Track C (U23 Loan)** | **Esmir Bajraktarevic** | PSV (Eredivisie) | 21.8 | 7.6 | 45% | 1 / 5 | Creative / Wide (#10) | **75.3** |
| **Track C (U23 Loan)** | **Mamadou Diakhon** | Club Brugge (Belgium Pro) | 21.3 | 4.9 | 31% | 1 / 2 | Box-to-Box (#8) | **72.6** |

*Sub-role U23 highlights:*
* **Holding #6** *(vs. Palhinha · Altimira)*: **César Vega** (Atlético Tucumán, 22.0y, 93.9% sim), **Fodé Sylla** (Sion, 20.7y, 96.4% sim), **Tiago Cravero** (Central Córdoba, 23.0y, 95.1% sim).
* **Box-to-Box #8** *(vs. Froholdt · Altimira)*: **Tiago Andrade** (Moreirense, 21.2y), **Thom van Bergen** (Groningen, 23.0y), **Nelson Ishiwatari** (Sint-Truiden, 21.7y, 82.4% sim).
* **Creative #10** *(vs. Veiga · Prestianni · Schjelderup)*: **Rafik el Arguioui** (Cambuur, 21.4y, 93.4% sim), **Bo Hegland** (Djurgården, 21.0y, 95.3% sim).

**Full searchable Top 25 CSVs:** [Realistic U23](outputs/MF/mf_shortlist_u23.csv) · [Realistic 24+](outputs/MF/mf_shortlist_exp.csv) · [Viable U23 Loans](outputs/MF/mf_shortlist_loan_u23.csv) · [By Sub-Role](outputs/MF/mf_shortlist_by_subrole.csv)

![MF Squad Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_mf.png)
![MF U23 Shortlist Scorecard](outputs/MF/02_mf_u23_shortlist_scorecard.png)

---

### 3.3 Defenders (`DF` | Pool: 2,555 | LP Prototypes: Bednarek · Kiwior [CB] & Maxi Araújo [FB])

| Track | Player | Club (League) | Age | 90s | Min % | Sub-Role | Sim. (CB) | Rec. Index |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **Track A (U23)** | **Max Scholze** | Estrela (Liga Portugal) | 21.7 | 9.5 | 59% | Center-Back (DC) | 66.9% | **70.1** |
| **Track A (U23)** | **Kévin Pedro** | Saint-Étienne (Ligue 2) | 20.9 | 14.5 | 97% | Center-Back (DC) | 74.8% | **70.0** |
| **Track A (U23)** | **Lushendry Martes** | Sparta Rotterdam (Eredivisie) | 18.7 | 13.2 | 78% | Center-Back (DC) | 77.6% | **69.4** |
| **Track A (U23)** | **James Ndjeungoue** | Kortrijk (Belgium Pro) | 23.8 | 10.3 | 64% | Center-Back (DC) | 86.1% | **68.2** |
| **Track A (U23)** | **Adem Arous** | Kasımpaşa (Süper Lig) | 22.5 | 11.0 | 69% | Center-Back (DC) | 93.3% | **68.2** |
| **Track B (24+)** | **Alexander Hack** | Zürich (Swiss SL) | 33.3 | 8.5 | 47% | Center-Back (DC) | 61.1% | **79.6** |
| **Track B (24+)** | **Henrik Heggheim** | Viking (Eliteserien) | 24.0 | 23.9 | 80% | Center-Back (DC) | 83.9% | **78.4** |
| **Track C (U23 Loan)** | **Štěpán Chaloupek** | Slavia Prague (Czech 1st) | 23.8 | 6.9 | 38% | Center-Back (DC) | 82.0% | **81.2** |
| **Track C (U23 Loan)** | **Leandro Morgalla** | RB Salzburg (Austria BL) | 22.3 | 5.6 | 35% | Center-Back (DC) | 92.7% | **64.5** |

*Full-Back / Wing-Back U23 highlights (benchmarked vs. Maxi Araújo):* **Mateo Del Blanco** (Unión, 22.0y, 82.4% sim), **Deni Dashaev** (Start, 21.0y, 89.3% sim), and **Mario García** (Widzew Łódź, 23.3y, 87.8% sim).  
**Full searchable Top 25 CSVs:** [Realistic U23](outputs/DF/df_shortlist_u23.csv) · [Realistic 24+](outputs/DF/df_shortlist_exp.csv) · [Viable U23 Loans](outputs/DF/df_shortlist_loan_u23.csv) · [By Sub-Role](outputs/DF/df_shortlist_by_subrole.csv)

![DF Center-Back Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_df_cb.png)
![DF Full-Back Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_df_fb.png)

---

## 4. Feeder League Market Yield

To prioritize video scouting and live-observation budgets across the 22 tracked competitions, the engine measures the density of realistic top-quartile targets (split by U23 vs. 24+) per league:

![FW Feeder League Market Yield](outputs/FW/07_fw_feeder_league_market_yield.png)

---

## 5. Methodological Assumptions & Limitations

1. **Post-January 2026 FBref Feature Scope:** Following the removal of Opta advanced metrics (`xG`, `xAG`, progressive passes/carries, aerial duels) from FBref, this pipeline relies strictly on Standard, Shooting, and Miscellaneous totals. While non-penalty output, shot volume, conversion efficiency, crosses, fouls drawn, and `TklW+Int` separate attacking and ball-winning profiles well, **ball progression and aerial dominance require video validation**—particularly for Center-Backs.
2. **Playtime-Share Loan Screen & Edge Cases:** Filtering top-club loan candidates to $\le 45\%$ league playtime share eliminates core starters (e.g., Prestianni, Schjelderup, Givairo Read) but cannot automatically distinguish tactical bench players from **injured starters** returning to fitness. Additionally, common single-name homonyms in large South American squads can inflate raw league-max `90s`, slightly understating playtime share for a subset of Brasileirão/Argentine players; all Track C candidates must be checked against injury logs and club minutes before outreach.
3. **Calendar-Year vs. Winter-Season Variance:** Full-year 2026 leagues (Brasileirão, Argentina LPF, Allsvenskan, Eliteserien) offer larger samples than mid-season 2026/27 European leagues. Empirical Bayes shrinkage ($k=5$ 90s) tempers small-sample spikes, but winter targets under ~7 full 90s (e.g., Montevago, Tahiel Jiménez) should be cross-checked against 2025/26 logs.
4. **Commercial Validation:** Club-tier filtering acts as an objective first-pass screen; contract expiry, release clauses, and wage demands must be verified separately prior to shortlisting for negotiations.

---

## 6. Repository Structure & Execution

```text
estoril-u23-recruitment-engine/
├── src/
│   ├── 01_load_and_adjust.py           # Ingests 22 leagues, translates rates, shrinks & flags loan viability
│   ├── 02_target_finder_and_dossier.py # LP role prototypes, 3-tier Top 10 charts & Top 25 CSVs
│   └── 03_estoril_squad_audit.py       # Estoril 2026/27 squad audit & 4 positional upgrade blueprints
├── outputs/
│   ├── ESTORIL_AUDIT/                  # Squad audit CSV + 5 comparison visuals (Audit, FW, MF, CB, FB)
│   ├── FW/                             # 7 Top-10 visuals + 6 Top-25 / sub-role CSVs
│   ├── MF/                             # 7 Top-10 visuals + 6 Top-25 / sub-role CSVs
│   └── DF/                             # 7 Top-10 visuals + 6 Top-25 / sub-role CSVs
├── requirements.txt
├── .gitignore
└── README.md
```

### How to Run
Export the 22 leagues' FBref player tables (`<league>_standard.csv`, `<league>_shooting.csv`, `<league>_misc.csv`) into `data/raw/`, then run:

```bash
pip install -r requirements.txt
python src/01_load_and_adjust.py
python src/02_target_finder_and_dossier.py
python src/03_estoril_squad_audit.py
```

---

## 7. Related Work
* **[Midfield Recruitment & Spatial Profiling (StatsBomb Open Data)](https://github.com/joaoalexandre14/football-recruitment-spatial-scouting):** Custom 12×8 spatial Markov Expected Threat (xT) model, PCA/K-Means tactical clustering, and open-play spatial progression maps across 187,924 UEFA Euro 2024 events.
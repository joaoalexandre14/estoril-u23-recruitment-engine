# Multi-League Football Recruitment Engine & Squad Audit (2026/27) — Estoril Praia Case Study

**Author:** João Alexandre | MSc Candidate in Green Data Science (ISA–ULisboa) · BSc in Geography (IGOT–ULisboa)  
**Data Coverage:** 6,754 outfield players ($\ge 270$ min) across 22 global leagues (2026/27 winter leagues & full-year 2026 competitions, FBref)  
**Stack:** Python (`pandas`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`)

---

## 1. Executive Context & Estoril Praia Squad Diagnosis

Modern recruitment for mid-table and development-driven clubs in Liga Portugal cannot rely on raw per-90 rankings or Big-5 scouting pools. A goal rate in a second-tier or Nordic league does not translate 1:1 to Primeira Liga intensity, small-sample outliers distort leaderboards, and financially out-of-reach clubs clutter actionable shortlists.

This repository implements an end-to-end, reproducible recruitment pipeline applied to **Estoril Praia's 2026/27 campaign**. Before screening external targets, the engine audits Estoril's current squad ($\ge 270$ min) against Liga Portugal positional distributions (`src/03_estoril_squad_audit.py`):

![Estoril Praia 2026/27 Squad Audit vs. Liga Portugal](outputs/ESTORIL_AUDIT/01_estoril_squad_audit_vs_lp.png)

### Key Squad Audit Findings
* **Core Strengths to Build Around:** **Jordan Holsgrove** ranks in the **91.6th percentile** among Liga Portugal midfielders (10.3 90s), while starting center-backs **Ismael Sierra (69.5th)** and **Ferro / Francisco Reis Ferreira (67.6th)** provide an above-median defensive spine.
* **Primary Bottleneck — Secondary Goal Threat & Attacking Midfield Output:** **Yanis Begraoui** (59.5th pct, 5 non-penalty goals in 11.9 90s) is the **only pure `FW`** with at least 270 minutes played. Across all 9 `MF`/`MFFW` players above the threshold—including high-minute contributors João Carvalho (44.8th pct, 0 G-PK / 2 Ast), André Lacximicant (42.7th, 0 G-PK / 1 Ast), and Axel Camblan (23.8th, 0 G-PK / 1 Ast)—the unit has produced only **2 non-penalty goals combined**.
* **Secondary Priority — Full-Back / Wing-Back Depth:** Wide defensive options Ricard Sánchez (44.8th), Roko Jurišić (39.0th), and backup defenders Stelios Andreou (27.6th), Samuel Amissah (25.7th), and Xavi Sintes (21.0th) sit below the league median.

---

## 2. Pipeline Architecture & Methodology

The workflow is structured into three decoupled Python modules:

1. **`src/01_load_and_adjust.py` — Multi-League Ingestion, Translation & Reliability Shrinkage**
   * Merges three FBref player tables (**Standard**, **Shooting**, and **Miscellaneous**) across **22 leagues** (66 raw CSV files) into a unified columnar Parquet dataset (`6,754` outfield players $\ge 270$ min: `3,201 MF`, `2,471 DF`, `1,082 FW`).
   * **League-Strength Translation:** Scales offensive and creative rates to Liga Portugal equivalents (`1.00`) using tier multipliers ranging from `1.02` (Eredivisie) and `0.98` (Belgian Pro League) down to `0.84` (Ligue 2 / Eliteserien) and `0.82` (Allsvenskan / Serbian SuperLiga). Duel and conversion ratios use a moderated adjustment ($0.5 + 0.5 \times \text{mult}$) to avoid over-penalizing physical intensity in lower tiers.
   * **Empirical Bayes Shrinkage:** Stabilizes small-sample variance by shrinking per-90 rates toward positional means ($k = 5$ full 90s) and shot-efficiency ratios (`SoT%`, `NPG/Sh`) toward positional means ($k = 15$ shots):
     $$m_{\text{adj}} = \frac{n \cdot m_{\text{translated}} + k \cdot \mu_{\text{pos}}}{n + k}$$
   * **3-Tier Market Segmentation:** Separates the pool into financially accessible targets vs. top-budget clubs across all 22 leagues (e.g., Portuguese Big 3 + Braga, Ajax/PSV/Feyenoord/AZ, Club Brugge/Union SG, Salzburg, Galatasaray/Fenerbahçe, major Brasileirão/Argentine/Liga MX clubs):
     * **Track A — Realistic U23 (`< 24.0` yrs, $\ge 450$ min):** `1,530` high-upside acquisition targets.
     * **Track B — Realistic Experienced (`24+` yrs, $\ge 450$ min):** `3,152` immediate-impact targets.
     * **Track C — Less Realistic / Stretch & Top-Club Loans:** `1,063` players (`371` U23 loan candidates $\ge 270$ min).

2. **`src/02_target_finder_and_dossier.py` — Two-Layer Profiling & 3-Tier Shortlisting**
   * **Layer 1 (Macro Sector Index):** Standardizes 8 league-adjusted features (`NPG/90`, `Ast/90`, `Sh/90`, `SoT%`, `NPG/Sh`, `Crosses/90`, `Fouls Drawn/90`, `TklW+Int/90`), computes position-weighted Role Scores, and combines Cosine Similarity against a Liga Portugal benchmark (45%) with adjusted output (55%) into a `0–100` Recruitment Index.
   * **Layer 2 (Data-Driven Sub-Role Archetypes):** Infers tactical profiles within FBref's broad position tags (`Striker #9` vs. `Winger/Creator`; `Holding #6` vs. `Box-to-Box #8` vs. `Playmaker/Wide #10`; `Center-Back` vs. `Full-Back/WB`).
   * Generates **7 analytical visuals + 6 CSV shortlists per sector** (`outputs/FW/`, `outputs/MF/`, `outputs/DF/`).

3. **`src/03_estoril_squad_audit.py` — Squad Gap & Upgrade Blueprint**
   * Benchmarks Estoril's current squad against Liga Portugal distributions and produces 4-way head-to-head percentile comparisons (**Estoril Starter vs. Liga Portugal Reference vs. #1 Realistic U23 vs. #1 Realistic 24+**).

---

## 3. Priority Sector Shortlists & Upgrade Blueprints

### 3.1 Forwards (`FW` | Pool: 1,082 | LP Benchmark: Borja Sainz, Porto)

Estoril's most urgent need is clinical finishing support alongside or rotating with Yanis Begraoui.

| Track | Player | Club (League) | Age | 90s | NPG / Ast | Sub-Role | Rec. Index |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Track A (U23)** | **Daniele Montevago** | Modena (Serie B) | 23.8 | 5.5 | 7 / 1 | Striker (#9) | **83.7** |
| **Track A (U23)** | **Samed Baždar** | Sint-Truiden (Belgium Pro) | 22.9 | 9.2 | 8 / 2 | Striker (#9) | **81.4** |
| **Track A (U23)** | **Robbie Ure** | Sirius (Allsvenskan) | 21.0 | 14.9 | 15 / 2 | Striker (#9) | **80.8** |
| **Track A (U23)** | **Adrian Baquerin** | Valladolid (LaLiga 2) | 19.8 | 12.2 | 10 / 1 | Striker (#9) | **76.5** |
| **Track A (U23)** | **Paulos Abraham** | Hammarby (Allsvenskan) | 23.0 | 26.4 | 18 / 6 | Striker (#9) | **74.8** |
| **Track B (24+)** | **Gift Orban** | Amedspor (Süper Lig) | 24.5 | 14.2 | 15 / 4 | Striker (#9) | **87.7** |
| **Track B (24+)** | **Brynjólfur Willumsson** | Groningen (Eredivisie) | 26.4 | 15.1 | 12 / 1 | Striker (#9) | **81.1** |
| **Track C (U23 Loan)** | **Oumar Diakité** | Sturm Graz (Austria BL) | 23.0 | 8.4 | 10 / 0 | Striker (#9) | **82.3** |
| **Track C (U23 Loan)** | **Franculino Djú** | Trabzonspor (Süper Lig) | 22.5 | 4.7 | 4 / 2 | Striker (#9) | **78.7** |
| **Track C (U23 Loan)** | **John Kennedy** | Fluminense (Brasileirão) | 23.0 | 12.5 | 9 / 1 | Striker (#9) | **75.5** |

*Top U23 Winger/Creator (`EE/ED/SA`) sub-role profiles:* **Lutfi Dalipi** (Vaduz, 20.6y, 17.8 90s), **Samuel Krasniqi** (Grasshopper, 22.0y, 18.0 90s), and **Jeremías Lázaro** (Instituto, 21.0y, 12.0 90s).

![FW Squad Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_fw.png)
![FW Tactical Archetype Map](outputs/FW/06_fw_tactical_archetype_map.png)

---

### 3.2 Midfielders & Wide Attackers (`MF` | Pool: 3,201 | LP Benchmark: Gabriel Veiga, Porto)

Adding direct goal/assist output next to Jordan Holsgrove addresses the steepest statistical drop-off in the squad.

| Track | Player | Club (League) | Age | 90s | NPG / Ast | Sub-Role | Rec. Index |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Track A (U23)** | **Bo Hegland** | Djurgården (Allsvenskan) | 21.0 | 27.8 | 11 / 17 | Playmaker / Wide (#10) | **81.8** |
| **Track A (U23)** | **Victor Lind** | Hammarby (Allsvenskan) | 22.0 | 26.3 | 9 / 13 | Box-to-Box (#8) | **81.0** |
| **Track A (U23)** | **Yusuf Demir** | Rapid Wien (Austria BL) | 23.6 | 15.0 | 4 / 6 | Box-to-Box (#8) | **80.4** |
| **Track A (U23)** | **Irakli Yegoian** | Excelsior (Eredivisie) | 22.8 | 15.5 | 3 / 7 | Box-to-Box (#8) | **79.3** |
| **Track A (U23)** | **Thom van Bergen** | Groningen (Eredivisie) | 23.0 | 16.8 | 12 / 5 | Box-to-Box (#8) | **78.0** |
| **Track A (U23)** | **Tiago Andrade** | Moreirense (Liga Portugal) | 21.2 | 9.1 | 3 / 3 | Box-to-Box (#8) | **75.1** |
| **Track B (24+)** | **Zlatko Tripić** | Viking (Eliteserien) | 33.0 | 25.4 | 5 / 24 | Playmaker / Wide (#10) | **95.2** |
| **Track B (24+)** | **Emil Frederiksen** | Istra 1961 (Croatia HNL) | 26.3 | 16.5 | 10 / 6 | Playmaker / Wide (#10) | **80.2** |
| **Track C (U23 Loan)** | **Claudio Echeverri** | Benfica (Liga Portugal) | 21.0 | 5.5 | 3 / 4 | Playmaker / Wide (#10) | **83.7** |
| **Track C (U23 Loan)** | **Gianluca Prestianni** | Benfica (Liga Portugal) | 20.9 | 14.9 | 9 / 4 | Box-to-Box (#8) | **79.9** |
| **Track C (U23 Loan)** | **Esmir Bajraktarevic** | PSV (Eredivisie) | 21.8 | 7.6 | 1 / 5 | Playmaker / Wide (#10) | **75.3** |

*Top U23 Holding (`#6 / MDC`) sub-role profiles:* **César Vega** (Atlético Tucumán, 22.0y, 14.3 90s), **Fodé Sylla** (Sion, 20.7y, 6.6 90s), and **Tiago Cravero** (Central Córdoba, 23.0y, 9.2 90s).

![MF Squad Upgrade Blueprint](outputs/ESTORIL_AUDIT/02_upgrade_comparison_mf.png)
![MF U23 Shortlist Scorecard](outputs/MF/02_mf_u23_shortlist_scorecard.png)

---

### 3.3 Defenders & Full-Backs (`DF` | Pool: 2,471 | LP Benchmark: Zé Carlos, Rio Ave)

| Track | Player | Club (League) | Age | 90s | NPG / Ast | Sub-Role | Rec. Index |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Track A (U23)** | **Demián Domínguez** | Defensa y Justicia (Arg. LPF) | 20.0 | 6.0 | 0 / 0 | Center-Back (DC) | **88.1** |
| **Track A (U23)** | **Alcides Benítez** | Belgrano (Arg. LPF) | 23.0 | 17.8 | 1 / 0 | Center-Back (DC) | **85.5** |
| **Track A (U23)** | **Noah Tolf** | IFK Göteborg (Allsvenskan) | 20.0 | 19.3 | 1 / 2 | Full-Back / WB | **85.1** |
| **Track A (U23)** | **Álex Lizancos** | Burgos (LaLiga 2) | 23.3 | 10.1 | 0 / 0 | Center-Back (DC) | **84.6** |
| **Track A (U23)** | **Jerónimo Russo** | Newell's (Arg. LPF) | 20.0 | 18.2 | 1 / 2 | Full-Back / WB | **83.5** |
| **Track B (24+)** | **Michael Heule** | Heidenheim (2. Bundesliga) | 25.7 | 13.8 | 0 / 1 | Full-Back / WB | **88.4** |
| **Track C (U23 Loan)** | **Massire Sylla** | Union SG (Belgium Pro) | 22.0 | 13.0 | 2 / 0 | Center-Back (DC) | **91.7** |
| **Track C (U23 Loan)** | **Cuiabano** | Vasco da Gama (Brasileirão) | 22.0 | 22.7 | 2 / 3 | Full-Back / WB | **85.8** |
| **Track C (U23 Loan)** | **Givairo Read** | Feyenoord (Eredivisie) | 20.6 | 16.1 | 1 / 6 | Full-Back / WB | **72.5** |

*Top U23 Offensive Full-Back / Wing-Back sub-role profiles:* **Mateo Del Blanco** (Unión, 22.0y, 15.5 90s), **Deni Dashaev** (Start, 21.0y, 11.4 90s), and **Mario García** (Widzew Łódź, 23.3y, 11.7 90s).

![DF Tactical Archetype Map](outputs/DF/06_df_tactical_archetype_map.png)

---

## 4. Feeder League Market Yield

To help scouting departments allocate video and live-observation bandwidth efficiently, the engine quantifies how many realistic top-quartile targets (split by U23 vs. 24+) emerge from each of the 22 leagues:

![FW Feeder League Market Yield](outputs/FW/07_fw_feeder_league_market_yield.png)

---

## 5. Methodological Assumptions & Limitations

Transparency on data constraints is essential before moving any candidate from data screening to video scouting or negotiations:

1. **Post-January 2026 FBref Feature Scope:** Following the end of FBref's Opta advanced-metrics feed (`xG`, `xAG`, progressive passes/carries, aerial duels), this pipeline operates strictly on Standard, Shooting, and Miscellaneous totals. While non-penalty goals, shot volume, conversion efficiency, crosses, fouls drawn, and `TklW+Int` capture attacking and ball-winning profiles reliably, **ball progression and aerial dominance are not directly observed**.
2. **Defensive Sub-Role Granularity:** Because FBref groups center-backs and full-backs under `DF`, defensive-minded full-backs with high tackle/interception volume and low crossing output (such as the automatic Liga Portugal benchmark Zé Carlos) can be assigned to the `Center-Back (DC)` statistical archetype. All `DF` shortlists require video verification for positional role, defensive line height, and aerial play.
3. **Calendar-Year vs. Winter-Season Schedules:** Full-year 2026 competitions (Brasileirão, Argentina LPF, Allsvenskan, Eliteserien) provide larger, lower-variance samples (15–28 90s) than mid-season 2026/27 European leagues (5–16 90s). Empirical Bayes shrinkage mitigates sample-size inflation, but winter-window targets under ~7 full 90s (e.g., Montevago, Tahiel Jiménez, Demián Domínguez) should be cross-checked against prior-season logs.
4. **Market Realism Proxy:** Club-tier filtering serves as a first-pass financial screen rather than a valuation model. Final feasibility requires verifying contract expiry, wage demands, and transfer fees (e.g., via Transfermarkt and agent channels).

---

## 6. Repository Structure & Execution

```text
estoril-u23-recruitment-engine/
├── src/
│   ├── 01_load_and_adjust.py           # Ingests 22 leagues (Standard+Shooting+Misc), translates & shrinks
│   ├── 02_target_finder_and_dossier.py # 3-tier shortlists, sub-role archetypes & 7 charts per sector
│   └── 03_estoril_squad_audit.py       # Estoril 2026/27 squad audit & 4-way upgrade blueprints
├── outputs/
│   ├── ESTORIL_AUDIT/                  # Squad audit CSV + 4 comparison charts
│   ├── FW/                             # 7 visuals + 6 shortlists (U23, 24+, All, Stretch, Sub-role)
│   ├── MF/                             # 7 visuals + 6 shortlists
│   └── DF/                             # 7 visuals + 6 shortlists
├── requirements.txt
├── .gitignore
└── README.md
```

### How to Run
Place the exported FBref CSVs (`<league>_standard.csv`, `<league>_shooting.csv`, `<league>_misc.csv`) inside `data/raw/`, then execute:

```bash
pip install -r requirements.txt
python src/01_load_and_adjust.py
python src/02_target_finder_and_dossier.py
python src/03_estoril_squad_audit.py
```

---

## 7. Related Work
* **[Midfield Recruitment & Spatial Profiling (StatsBomb Open Data)](https://github.com/joaoalexandre14/football-recruitment-spatial-scouting):** Custom 12×8 spatial Markov Expected Threat (xT) model, PCA/K-Means role segmentation, and open-play spatial progression maps on 187,924 UEFA Euro 2024 events.
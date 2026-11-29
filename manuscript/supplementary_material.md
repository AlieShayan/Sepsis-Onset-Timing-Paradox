# Supplementary Material

**Title:** When Does Sepsis Prediction Precede Treatment? Retrospective Onset Mechanics, EHR Timelines, and Bedside Alert Workload in ICU Benchmarks  
**Authors:**  
**Alireza Shayan**, BSc$^1$ (Emails: Ali404@hafez.shirazu.ac.ir, alirshayan@gmail.com)  
**Somayeh Afrasiabi**, PhD$^{1,*}$ (Email: afrasiabi@shirazu.ac.ir)  
$^1$ Department of Computer Science and Engineering & IT, School of Electrical and Computer Engineering, Shiraz University, Shiraz, Iran  
*Corresponding Author:* Somayeh Afrasiabi, PhD  
**Code & Evaluation Repository:** https://github.com/AlieShayan/Sepsis-Onset-Timing-Paradox  
**Target Journal:** *BMC Medical Informatics and Decision Making*  
**Article Type:** Research Article  
**Analytical Release Provenance:** Release Manifest `2.0.0-reproducibility-audit` (`reports/manifest/release_manifest.json`; branch `main`, tag `v2.0.0-reproducibility-audit`).  

---

# Section S1: Supplementary Methods Package — Model Development, Cohort Derivation, and Algorithmic Specifications

### S1.1 Cohort Construction, Eligibility Criteria, and Censoring Rules
The study cohort was derived from the Beth Israel Deaconess Medical Center (BIDMC) critical care repository: MIMIC-III (v1.4) under PhysioNet Credentialed Data Use Agreement. To evaluate transportability across electronic health record software systems and prevent temporal leakage, the cohort was partitioned chronologically across clinical software eras:
- **Development Cohort (Training & Tuning):** CareVue clinical information system era (2001–2008).
- **Evaluation Cohort (Primary Prospective-Replay Benchmark):** Successor MetaVision clinical information system era (2008–2012).
- **Prescription-Proxy Sensitivity Cohort:** Historical broad MIMIC-III cohort (2001–2012) evaluated under calendar-day prescription intervals to quantify interval-censored opportunity bounds.

1. **Eligibility Criteria:** Adult patients ($\ge 18$ years of age at ICU admission) admitted to medical, surgical, trauma, or coronary intensive care units with a total ICU length of stay $\text{LOS} \ge 4\text{ hours}$ (calculated as $T_{\text{out}} - T_{\text{in}} \ge 4\text{h}$) to ensure baseline physiological charting. Patients admitted to the Cardiac Surgery Recovery Unit (CSRU) were explicitly excluded (\texttt{EXCLUDED\_CARE\_UNITS = \{'CSRU'\}}) to eliminate confounding from routine cardiopulmonary bypass and transient post-cardiotomy organ dysfunction.
2. **First Admission Restriction:** To prevent within-patient correlation across multiple hospitalizations, only the chronological first ICU stay per unique patient was included.
3. **Multi-Stage Sepsis Exclusions:**
   - *Stage 1 (Pre-prediction Exclusion of Prevalent Sepsis):* Stays where consensus Sepsis-3 criteria were met at or prior to ICU admission ($T_{\text{S3}} \le 0\text{h}$, prevalent on arrival: $N = 3,384$) or where suspected infection/onset occurred after ICU discharge ($N = 1,324$) were excluded from candidate surveillance sets. Stays with dual EHR documentation (`DBSOURCE == 'both'`, $N = 44$) were excluded for era ambiguity.
   - *Stage 2 (Surveillance-Window Eligibility):* Surveillance was prespecified as a sequential ICU early-warning protocol evaluated across 12 scheduled hourly decision bins $[t-1, t]$ during the second-day ICU surveillance window $t \in \{19, 20, \dots, 30\}$ hours post-admission (targeting early sepsis warning within a 6-hour anticipation horizon, $0 < T_{\text{S3}} - t \le 6\mathrm{h}$). Patients who developed consensus Sepsis-3 prior to the surveillance window ($0 < T_{\text{S3}} \le 19\text{h}$, $N = 1,478$ in the MetaVision test partition) were excluded from active surveillance evaluation because acute organ dysfunction was already established prior to protocol initiation.
4. **Surveillance Protocol Interval:** Predictions were evaluated sequentially across up to 12 scheduled hourly decision bins $[t-1, t]$ indexed to the second-day ICU surveillance window $t \in \{19, 20, \dots, 30\}$ hours post-ICU admission (each observing a causal 20-hour retrospective feature lookback $[t-20\mathrm{h}, t)$ spanning pre-ICU and in-ICU charting), targeting early sepsis warning within a 6-hour anticipation horizon ($0 < T_{\text{S3}} - t \le 6\mathrm{h}$, corresponding to onset hours $T_{\text{S3}} \in [20, 36]\mathrm{h}$).
5. **Surveillance Window Allocation and Censoring Rules:**
   - Base cohort inclusion conditioned on adult first ICU stays with total ICU length of stay $\text{LOS} \ge 4\text{h}$ to ensure baseline charting, excluding prevalent sepsis ($T_{\text{S3}} \le 0\mathrm{h}$) and pre-surveillance sepsis ($0 < T_{\text{S3}} \le 19\mathrm{h}$).
   - The upstream benchmark window generation engine allocated evaluation windows as follows:
     - *Consensus Sepsis-3 Onset ($N=110$ stays, 623 windows right-censored):* In accordance with early-warning principles, surveillance ceased immediately once acute Sepsis-3 organ dysfunction was confirmed ($t \ge T_{\text{S3}}$). Subsequent windows were not evaluated ($408 \times 12 - 623 = 4,273$ sepsis windows).
     - *Benchmark Control Window Allocation ($\min(12, \lfloor\text{LOS}\rfloor)$, $N=180$ stays with $\text{LOS} < 12\mathrm{h}$, 725 windows):* For non-sepsis controls ($N=7,846$), the upstream pipeline allocated evaluation bins up to a maximum of 12 bins according to total ICU stay duration ($\min(12, \lfloor\text{LOS}\rfloor)$). 7,666 stays (97.7\%; median ICU LOS 1.62 days, IQR [1.02--2.73] days, all $\ge 12.06\mathrm{h}$) were allocated all 12 surveillance bins ($91,992$ windows; with charting observations forward-filled when $\text{LOS} < 30\mathrm{h}$). Exactly 180 control stays (2.3\%) had total ICU stay under 12 hours ($\text{LOS} \in [4.0\mathrm{h}, 11.96\mathrm{h}]$) and were allocated $\lfloor\text{LOS}\rfloor$ bins, contributing 4 to 11 evaluated windows ($1,435$ observed windows) and accounting for all 725 unobserved control windows ($30\times 1 + 30\times 2 + 24\times 3 + 22\times 4 + 19\times 5 + 24\times 6 + 12\times 7 + 19\times 8 = 725$ unobserved windows; $1,435$ observed windows). Total control surveillance volume is thus $7,666 \times 12 + 1,435 = 91,992 + 1,435 = 93,427$ windows. Total evaluated volume across all stays is $93,427 + 4,273 = 97,700$ decision windows.
   - *Sensitivity Analysis — Restriction to Extended Length of Stay ($\text{LOS} \ge 30\mathrm{h}$):* To verify that upstream benchmark window allocation and forward-filling do not bias our audit conclusions, we conducted a sensitivity analysis restricting the cohort to stays with total ICU length of stay $\text{LOS} \ge 30.0\mathrm{h}$ ($N=5,231$ stays; $408$ sepsis stays, $4,823$ control stays; $62,149$ evaluated windows; $678$ positive, $61,471$ negative; prevalence $\pi = 1.091\%$). Because all 151 surveillance-covered sepsis stays had $\text{LOS} \ge 32.8\mathrm{h}$ (median 167.7h, IQR [100.0h--237.7h]), 100% of positive windows ($678/678$) are preserved. In this strictly hospitalized cohort, classifier discrimination rankings remain identical (BiMamba SSM: AUROC 0.6039, AUPRC 1.643\%; Multi-Model Stacking Ensemble: AUROC 0.6037, AUPRC 1.665\%; Random Forest: AUROC 0.5923, AUPRC 1.549\%; LightGBM: AUROC 0.5538, AUPRC 1.358\%). The lookback floor artifact ($24\mathrm{h} \le G_i < 25\mathrm{h}$ in 66.2\% of stays), pre-antimicrobial censoring degradation across the restored $\mathcal{R}_0^{\mathrm{Rx}}$ stratum (where 221/408 sepsis stays initiated systemic antimicrobials $\le 19\mathrm{h}$, leaving 68 covered sepsis stays and 279 positive windows), and alert-budget PPV constraints persist unaltered.

### S1.2 Dataset Partitioning, Subject-Level Allocation Ledger, and Cohort Provenance Bridge
To prevent information leakage across operational EHR transitions, partitioning was executed strictly at the unique patient level (`SUBJECT_ID` / `ICUSTAY_ID`):

#### 1. MIMIC-III Developmental Split (CareVue-to-MetaVision Era Partition):
The base developmental cohort comprises 27,448 unique adult first ICU admissions in MIMIC-III (`artifacts/phase5/d3/d3_cohort_summary.csv`). Each subject contributes exactly one stay (`unique_subjects == icu_stays == 27,448`).

| Partition / Progression Stage | Unique Subjects ($N$) | ICU Stays ($N$) | Sepsis Stays ($N$) | Control Stays ($N$) | Sepsis Prevalence | Allocation Policy & Accounting Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CareVue Training Set** | 10,371 | 10,371 | 1,350 | 9,021 | 13.02% | 80.0% of CareVue candidates; patient-disjoint (`seed=42`, stratified by incident sepsis) |
| **CareVue Validation / Tuning Set** | 2,593 | 2,593 | 337 | 2,256 | 13.00% | 20.0% of CareVue candidates; patient-disjoint (`seed=42`, stratified by incident sepsis) |
| *CareVue Candidate Subtotal* | *12,964* | *12,964* | *1,687* | *11,277* | *13.01%* | *100.0% of eligible CareVue prediction candidates (CareVue bedside era, 2001–2008)* |
| **MetaVision Held-Out Era Test Candidates** | 9,732 | 9,732 | 1,886 | 7,846 | 19.38% | 100.0% of MetaVision prediction candidates (successor EHR era, 2008–2012) |
| **Excluded Transition Era** | 44 | 44 | 8 | 36 | 18.18% | Stays with `DBSOURCE == 'both'` during 2008 system transition; excluded for era ambiguity |
| **Prevalent Sepsis on Arrival Excluded** | 3,384 | 3,384 | 3,384 | 0 | 100.0% | Onset at or before admission ($T_{\text{S3}} \le 0\text{h}$); excluded from incident early warning |
| **Post-ICU Onset Excluded** | 1,324 | 1,324 | 0 | 1,324 | 0.0% | Infection/dysfunction onset after ICU discharge; excluded from in-ICU evaluation |
| **Total MIMIC-III Base Cohort** | **27,448** | **27,448** | **6,965** | **20,483** | **25.38%**$^\dagger$ | **All unique first adult ICU admissions meeting base criteria ($\text{LOS} \ge 4\text{h}$)** |

$^\dagger$*Arithmetic note:* Total base cohort sepsis prevalence is $100 \times \frac{6,965}{27,448} = \mathbf{25.38\%}$. The candidate sepsis prevalence prior to transition-source exclusion is $100 \times \frac{3,581}{22,740} = \mathbf{15.75\%}$ ($N=22,740$, comprising 12,964 CareVue candidates, 9,732 MetaVision candidates, and 44 transition-era stays with `DBSOURCE == 'both'`; following exclusion of the 44 transition stays for era ambiguity, the final prediction candidate pool contains 22,696 stays with 3,573 incident sepsis cases: $100 \times \frac{3,573}{22,696} = \mathbf{15.74\%}$).

*Cross-Partition Independence Audit:* Across all partitions, pairwise subject overlap is strictly zero (`train_val_overlap = 0`, `train_test_overlap = 0`, `val_test_overlap = 0`, verified in `artifacts/phase5/d3/` `d3_overlap_audit.csv`). There was zero cross-partition reassignment, subject addition, or data leakage between CareVue development and MetaVision test partitions.

#### 2. Source-Version-Tagged Primary Evaluation Cohort Bridge (MetaVision Test Set, $N=8,254$):
To clarify the precise relationship between the 9,732 MetaVision candidate stays and the 8,254 evaluated prospective-replay stays:

| Stage / Cohort Layer | Database & Version | Source Table / Selection Query | Unique Patients ($N$) | Unique ICU Stays ($N$) | Sepsis Stays ($N$) | Control Stays ($N$) | Sepsis Prevalence | Stage Transition / Exclusion Criterion |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. MetaVision Test Candidate Cohort** | MIMIC-III v1.4 | `icustays`, `admissions`, `patients` (`DBSOURCE == 'metavision'`) | 9,732 | 9,732 | 1,886 | 7,846 | 19.38% | Adult first ICU stay $\text{LOS} \ge 4\text{h}$; prevalent-on-arrival ($T_{\text{S3}} \le 0$) and post-ICU onset excluded |
| **2. Pre-Surveillance Early Onset Exclusion** | MIMIC-III v1.4 | `prediction_candidate_cohort`$^*$ | 1,478 | 1,478 | 1,478 | 0 | 100.0% | Sepsis onset during pre-surveillance interval ($0 < T_{\text{S3}} \le 19\text{h}$); patient already septic before hour 19 |
| **3. Primary Prospective-Replay Test Cohort** | MIMIC-III v1.4 | `canonical_test_predictions`$^*$ | **8,254** | **8,254** | **408** | **7,846** | **4.94%** | **Evaluated at 12 hourly decision bins $t \in [19, 30]$; 97,700 evaluated windows (4,070.8 patient-days)** |
| &emsp;*3a. Surveillance-Covered ($V=1$)* | MIMIC-III v1.4 | Onset in $[20\text{h}, 36\text{h}]$; lookback intersects $[19, 30]$ | 151 | 151 | 151 | 0 | 100.0% | 678 horizon-positive ($Y=1$) and 511 negative ($Y=0$) evaluated windows; 49.5 pt-days |
| &emsp;*3b. Late-Onset Sepsis ($V=0$)* | MIMIC-III v1.4 | Onset $>36\text{h}$ post-admission (median: 49.0h) | 257 | 257 | 257 | 0 | 100.0% | 3,084 negative baseline surveillance windows ($Y=0$); 128.5 pt-days |
| &emsp;*3c. Non-Sepsis Control Stays* | MIMIC-III v1.4 | No consensus Sepsis-3 during hospitalization | 7,846 | 7,846 | 0 | 7,846 | 0.0% | 93,427 negative baseline surveillance windows ($Y=0$); 3,892.8 pt-days |

$^*$*Note on data file references:* `prediction_candidate_cohort` corresponds to repository dataset `artifacts/` `phase5/d2c_v2/` `data/prediction_candidate_cohort.csv`; `canonical_test_predictions` corresponds to `reports/predictions/` `canonical_test_predictions_harmonized.parquet`.

*Cohort Join Audit Result:*
- **Matched Primary Stays:** Exactly 8,254 out of 8,254 primary prediction stays (100.0%) map directly to `ICUSTAY_ID` records in the MetaVision candidate partition (`cand_test`).
- **Unmatched Primary Stays:** 0 stays.
- **Duplicate Mappings:** 0 stays (1:1 subject-to-stay bijection).
- **Database Namespace:** MIMIC-III Clinical Database (v1.4), BIDMC.
- **Source Identifier Key:** 6-digit `ICUSTAY_ID` namespace.
- **Early-Onset Removal Accounting:** The entire numerical difference between the 9,732 MetaVision candidate population and the 8,254 evaluated surveillance population ($9,732 - 8,254 = 1,478$) consists exclusively of sepsis stays developing onset during the first 19 ICU hours ($1,886 - 408 = 1,478$; control count is identical at 7,846).

#### 3. Relation to Broad MIMIC-III Sensitivity Cohort ($N=3,581$):
- The broad MIMIC-III sensitivity cohort comprises all 3,581 incident sepsis cases identified across the full 27,448-stay MIMIC-III cohort (CareVue training: 1,350; CareVue tuning: 337; MetaVision test: 1,886; transition era: 8).
- This broad cohort was evaluated in Section 3.6 and Table S4 under calendar-day prescription intervals (`prescriptions.startdate`) to quantify the impact of date-level coarseness across historical EHR repositories.

### S1.3 Feature Dictionary, Availability Rules, and Preprocessing Protocol
Surveillance features comprise 21 continuous clinical time series grouped into three clinically grounded categories. All laboratory and physiological measurements are reported in conventional hospital units matching native BIDMC EHR charting tables, with standard SI conversions noted (e.g., serum creatinine $1.0\,\text{mg/dL} = 88.4\,\mu\text{mol/L}$; serum glucose $100\,\text{mg/dL} = 5.55\,\text{mmol/L}$; BUN $20\,\text{mg/dL} = 7.14\,\text{mmol/L}$ urea; electrolytes in $\text{mEq/L} = \text{mmol/L}$):
1. **Hemodynamics & Vital Signs (6 variables):** Heart Rate (bpm), Systolic Blood Pressure (mmHg), Diastolic Blood Pressure (mmHg), Mean Arterial Pressure (MAP, mmHg), Respiratory Rate (breaths/min), Temperature (°C).
2. **Oxygenation & Respiratory Support (2 variables):** Peripheral Oxygen Saturation ($\text{SpO}_2$, %), Fraction of Inspired Oxygen ($\text{FiO}_2$, ratio/percent).
3. **Laboratory Biomarkers (13 variables):** White Blood Cell Count (WBC, $\times 10^3/\mu\text{L}$), Platelet Count ($\times 10^3/\mu\text{L}$), Hemoglobin (g/dL), Hematocrit (%), Serum Creatinine (mg/dL), Blood Urea Nitrogen (BUN, mg/dL), Serum Glucose (mg/dL), Serum Potassium (mEq/L), Serum Lactate (mmol/L), Base Excess (mEq/L), Arterial pH, Partial Thromboplastin Time (PTT, sec), Aspartate Aminotransferase (AST, U/L).

#### Feature ItemID Cross-Reference and Physiological Validity Bounds

| Clinical Variable | Category | CareVue ItemIDs | MetaVision ItemIDs | Plausible Range | Hourly Aggregation |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Heart Rate** | Hemodynamics | `211`, `220045` | `220045` | 20–250 bpm | Mean |
| **Systolic BP** | Hemodynamics | `51`, `442`, `455`, `6701`, `220179`, `220050` | `220050`, `220179` | 40–300 mmHg | Mean |
| **Diastolic BP** | Hemodynamics | `8368`, `8440`, `8441`, `8555`, `220180`, `220051` | `220051`, `220180` | 20–200 mmHg | Mean |
| **MAP** | Hemodynamics | `52`, `456`, `443`, `220052`, `220181` | `220052`, `220181` | 20–220 mmHg | Mean |
| **Respiratory Rate** | Hemodynamics | `618`, `615`, `220210`, `224690` | `220210` | 4–60 /min | Mean |
| **Temperature** | Hemodynamics | `676`, `677`, `678`, `679`, `223762`, `223761` | `223761`, `223762` | 25–45 °C | Mean (conv. from °F) |
| **$\text{SpO}_2$** | Oxygenation | `646`, `220277` | `220277` | 50–100 % | Mean |
| **$\text{FiO}_2$** | Oxygenation / Support | `190`, `2981`, `3420`, `223835` | `223835` | 0.21–1.00 | Max |
| **WBC** | Laboratory | `51300`, `51301` | `51301` | 0.1–150 $\times 10^3/\mu\text{L}$ | Last charted |
| **Platelets** | Laboratory | `51265` | `51265` | 1–2000 $\times 10^3/\mu\text{L}$ | Last charted |
| **Hemoglobin** | Laboratory | `51222` | `51222` | 2–25 g/dL | Last charted |
| **Hematocrit** | Laboratory | `50399`, `51221` | `51221` | 10–75 % | Last charted |
| **Creatinine** | Laboratory | `50912` | `50912` | 0.1–30 mg/dL | Last charted |
| **BUN** | Laboratory | `51006` | `51006` | 1–250 mg/dL | Last charted |
| **Glucose** | Laboratory | `50931`, `807`, `811`, `1529`, `225664` | `50931`, `225664` | 10–1000 mg/dL | Mean |
| **Potassium** | Laboratory | `50971`, `50822` | `50971`, `50822` | 1.0–10.0 mEq/L | Last charted |
| **Lactate** | Laboratory | `50813` | `50813` | 0.1–30 mmol/L | Last charted |
| **Base Excess** | Laboratory | `50802` | `50802` | -30 to +30 mEq/L | Last charted |
| **Arterial pH** | Laboratory | `50820` | `50820` | 6.5–8.0 | Last charted |
| **PTT** | Laboratory | `51275` | `51275` | 10–150 sec | Last charted |
| **AST** | Laboratory | `50878` | `50878` | 1–10,000 U/L | Last charted |

**Temporal Latency, Availability, Lookback Boundary, and Pre-ICU Handling:**
- Features were extracted strictly within a causal right-open interval $[t-20\text{h}, t)$ preceding decision time $t$, comprising 20 hourly bins: $t-20, t-19, \dots, t-1$. No data timestamped at or after $t$ were accessible.
- **Handling of First Prediction Bin ($t=19\text{h}$):** For decision bin $t=19$, the lookback interval is $[19-20, 19) = [-1, 19)$. The earliest hourly bin (bin 0, corresponding to $[-1, 0)$ hours relative to ICU admission) represents the immediate pre-admission hour. If emergency department or pre-ICU observations were recorded in this interval, they were incorporated directly into bin 0; if unobserved, bin 0 was imputed using training medians and flagged with binary observation indicator `obs = 0` (and `in_icu_mask_h0 = 0`), ensuring strict causal temporal indexing and consistent tensor dimensions.
- Vital signs and oxygenation variables were carried forward for a maximum duration of 4 hours.
- Laboratory measurements were carried forward for a maximum duration of 24 hours within the 20-hour window. Data prior to the lookback boundary $[t-20\text{h}]$ were not retrieved.
- Unobserved segments prior to the initial measurement were imputed using training-set medians.
- *Measurement vs. Result Availability:* Because laboratory result-availability timestamps were not directly available in the source table used (`LABEVENTS` in MIMIC-III v1.4 contains collection `CHARTTIME` but lacks a distinct verification timestamp), the sequential replay applied a prespecified one-hour lag to recorded laboratory times ($T_{\text{available}} = T_{\text{chart}} + 1.0\text{h}$). This 1.0-hour lag represents an analytical scenario to evaluate decision latency under simulated reporting delay, rather than verified clinical availability for all laboratory analytes.

### S1.4 Model Architectures, Feature Representation Audit, and Training Protocols

#### Prediction-Time Leakage Audit & Input Representation Specification
To ensure strict temporal causality and prevent prediction-time leakage:
1. **Observation Mask Sequence Representation:**
   - Under the canonical observation mask tensor contract (`assemble_d6_tensor` in `src/models/d6_observation_mask.py`), sequence models consume a 3D tensor of shape $(N, 20, 2F)$ where $F=21$ base clinical variables and $2F=42$ channels per hourly timestep over the causal 20-hour lookback $[t-20\text{h}, t)$.
   - At each timestep, channels follow deterministic block order: 21 continuous normalized physiological values ($v_t$) concatenated with 21 explicit binary observation indicators ($m_t \in \{0, 1\}$).
   - Under mode="off", sequence models consume only the 21 continuous values: $(N, 20, 21)$.
2. **Audit of Channel 4 Baseline Offset & Clarification of Drafting Text:**
   - A previous textual draft stated that Channel 4 used a patient-specific baseline computed across the "first 24 hours of ICU stay". That statement was a descriptive error that contradicted both the production pipeline and the codebase utilities.
   - *Production Sequence Models:* The production sequence architectures (BiMamba SSM, Mask-Aware Transformer, Baseline Transformer) consume strictly the D6 tensor ($2F=42$ or $F=21$), which contains **no baseline offset channel**.
   - *Data Loader Historical Baseline Utility:* In development data loading utilities where baseline offsets were computed (`compute_stay_baselines` in `src/models/benchmark_data_loader.py`), the function executed `d.drop_duplicates(subset=["ICUSTAY_ID"], keep="first")`, which extracted baseline values exclusively from the patient's *earliest evaluated historical window* ($t=19$, lookback $[0, 19\text{h})$ prior to surveillance onset). It never accessed observations from hours 20 to 24 or any future decision point.
   - *Time-Truncation Invariance:* All features are strict causal functions of data timestamped prior to decision time $t$ ($t$ right-open excluded). Feature vectors at hour $t$ are invariant to future censoring, treatment, or subsequent length of stay.
   - *Executable Verification Audit:* Formal automated testing across 50 stays, 12 decision hours, 547 unique patient-decision pairs, and 1,641 equality comparisons in `reports/manifest/time_truncation_invariance_audit.json` confirmed that removing future data yields an exact maximum feature discrepancy of `0.000000` for both sequence tensors and tabular summaries (PASS: no feature discrepancies detected in the tested prediction-time truncation comparisons).
3. **Tabular Feature Representation:**
   - Tree-based and linear models (LightGBM, XGBoost, Random Forest, L2-Logistic Regression) were evaluated using a mask-aware 6-summary vector (`compute_tabular_summary` in `src/models/benchmark_data_loader.py`). For each of the 21 variables, 6 summary statistics are computed across observed values within $[t-20\text{h}, t)$: mean, minimum, maximum, last charted value, overall trend (last minus first), and linear trajectory slope. This produces exactly $6 \times 21 = 126$ engineered input features.
   - *Handling of Sparse Observations in Summaries:* When a variable has zero observations within the lookback window ($cnt = 0$), mean, min, max, last, trend, and slope are imputed as 0.0. When exactly one observation is recorded ($cnt = 1$), trend and slope are set to 0.0, while mean, min, max, and last reflect the single observed measurement. Slope calculation uses least-squares regression with denominator check $\Delta t > 0$.

#### Authoritative Per-Model Serialized Input Specification

| Model Architecture | Input Representation Type | Serialized Input Shape / Dimension | Feature Channel Composition | Lookback Window |
| :--- | :--- | :---: | :--- | :---: |
| **BiMamba SSM (Proposed)** | 3D Sequence Tensor | $(N, 20, 42)$ | 21 normalized values + 21 binary observation masks | $[t-20\text{h}, t)$ (20 bins) |
| **Mask-Aware Clinical Transformer** | 3D Sequence Tensor | $(N, 20, 42)$ | 21 normalized values + 21 binary observation masks | $[t-20\text{h}, t)$ (20 bins) |
| **Baseline Unmasked Transformer** | 3D Sequence Tensor | $(N, 20, 21)$ | 21 normalized values only | $[t-20\text{h}, t)$ (20 bins) |
| **Tabular GBDT (LightGBM)** | 2D Summary Vector | $(N, 126)$ | 6 mask-aware summaries $\times$ 21 variables (mean, min, max, last, trend, slope) | $[t-20\text{h}, t)$ (20 bins) |
| **Tabular GBDT (XGBoost)** | 2D Summary Vector | $(N, 126)$ | 6 mask-aware summaries $\times$ 21 variables (mean, min, max, last, trend, slope) | $[t-20\text{h}, t)$ (20 bins) |
| **Random Forest** | 2D Summary Vector | $(N, 126)$ | 6 mask-aware summaries $\times$ 21 variables (mean, min, max, last, trend, slope) | $[t-20\text{h}, t)$ (20 bins) |
| **Logistic Regression (L2)** | 2D Summary Vector | $(N, 126)$ | 6 mask-aware summaries $\times$ 21 variables (mean, min, max, last, trend, slope) | $[t-20\text{h}, t)$ (20 bins) |
| **Multi-Model Stacking Ensemble** | 2D Meta-Feature Vector | $(N, 7)$ | Out-of-fold validation log-odds predictions from all 7 base architectures | Evaluated window $t$ |

#### Calibration Disambiguation: Temperature Scaling vs. Platt Scaling
Post-hoc probability calibration was fitted to improve agreement between predicted probabilities and observed outcomes:
1. **Temperature Scaling (1 Parameter):** A single scalar parameter $T > 0$ divides model logits $z$:
   $$p_{\text{cal}} = \sigma\left(\frac{z}{T}\right) = \frac{1}{1 + e^{-z/T}}$$
   Fitted via bounded scalar optimization on validation expected calibration error (ECE). Because $T > 0$ preserves strict monotonic order, temperature scaling preserves AUROC and AUPRC exactly ($T = 1.15$ for deep sequence models).
2. **Platt Scaling (2 Parameters):** A univariate logistic regression model fitted on uncalibrated logits $z$ (or log-odds):
   $$p_{\text{cal}} = \sigma(a \cdot z + b) = \frac{1}{1 + e^{-(a \cdot z + b)}}$$
   with parameters $(a, b)$ estimated via maximum likelihood on the held-out validation split ($a \approx 0.925\text{--}0.935$ for tabular baselines).
3. **Score Scale in Operational Alert Tables:** Operating thresholds ($\tau$) and IEEE 754 boundary ties in Main Table 3, Table S3A, and Table S3B are reported directly on the calibrated probability scale produced by validation recalibration (Temperature scaling for deep sequence models: $T = 1.15$; Platt scaling / calibrated probabilities for tabular baselines). Because temperature scaling ($T > 0$) and Platt scaling ($a > 0$, fitted $a \approx 0.93$) are strictly monotonic transformations, the set of alerted patient stays ($\mathcal{S}_{\text{alerted}}(K)$) and resulting detection counts are identical under calibrated and uncalibrated rankings. Across all models, post-calibration test Brier scores ranged from $0.006882$ to $0.006893$ (relative to null prevalence baseline $\text{BS}_{\text{null}} = \pi(1-\pi) = 0.006891$), quantile ECE ranged from $0.10\%$ to $0.19\%$, and calibration slopes ranged from $0.925$ to $0.935$ (Table S2).
4. **Developmental CareVue Validation Benchmark:** Prior to prospective-replay evaluation on MetaVision, models were trained and validated on the CareVue era split ($N=2,593$ validation stays, 337 sepsis cases). BiMamba SSM achieved validation AUROC $0.621$ (95\% CI: $0.584\text{--}0.658$), while baseline architectures ranged from $0.56$ to $0.62$, confirming cross-era stability under identical input feature extraction.

#### Evaluated Architectures and Hyperparameters
1. **Bidirectional Mamba State-Space Model (BiMamba SSM):**
   - 4 bidirectional selective SSM layers ($d_{\text{state}} = 16$, $d_{\text{model}} = 64$, convolution width $d_{\text{conv}} = 4$, expansion factor $E = 2$).
   - Forward and backward SSM states combined via concatenation followed by linear projection.
   - Optimizer: Adam ($lr = 5 \times 10^{-4}$, weight decay $1 \times 10^{-5}$), batch size 256, max epochs 40.
   - Loss function: Focal Loss ($\gamma = 2.0, \alpha = 0.25$) combined with Maximum Mean Calibration Error (MMCE) penalty ($\lambda = 0.3, \text{bandwidth} = 0.4$).
   - Early stopping: patience = 8 epochs monitoring validation AUPRC.
2. **Mask-Aware Clinical Transformer:**
   - 4 Transformer encoder layers, 4 attention heads, $d_{\text{model}} = 64$, feedforward dimension 128, dropout 0.1, sinusoidal positional encoding, mean pooling over sequence length. Input: $(N, 20, 42)$.
   - Trained with Adam ($lr = 1 \times 10^{-4}$, weight decay $1 \times 10^{-4}$), batch size 256, binary cross-entropy with focal loss.
3. **Baseline Unmasked Clinical Transformer:**
   - Identical architecture to the Mask-Aware Transformer, but consuming only the 21 continuous normalized value channels: $(N, 20, 21)$.
4. **Gradient-Boosted Decision Trees (LightGBM):**
   - 200 trees, max depth 5, learning rate 0.05, feature fraction 0.8, min child samples 20, random seed 42. Input: $(N, 126)$.
5. **Gradient-Boosted Decision Trees (XGBoost):**
   - 200 trees, max depth 5, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, eval_metric "logloss", random seed 42. Input: $(N, 126)$.
6. **Random Forest:**
   - 300 decision trees, max depth 12, min samples per leaf 10, class_weight "balanced_subsample", random seed 42. Input: $(N, 126)$.
7. **Logistic Regression (L2):**
   - Ridge-regularized logistic regression ($C = 1.0$), solver "lbfgs", max_iter 1,000, class_weight "balanced". Input: $(N, 126)$.
8. **Multi-Model Stacking Ensemble:**
   - L2-regularized logistic regression meta-learner ($C = 1.0$) trained on 5-fold out-of-fold cross-validated validation log-odds predictions from all 7 base architectures. Input: $(N, 7)$.

### S1.5 Executable Sepsis-3 Phenotype Implementation and Multi-Clock Temporal Formalization
The Sepsis-3 clinical consensus phenotype was implemented programmatically as a study-specific operational adaptation of Seymour et al. (JAMA 2016), tailored for retrospective ICU electronic health record surveillance under declared temporal resolution constraints:

1. **Formal Six-Milestone Temporal Tracking (Origin and Five Event Clocks):**
   To resolve temporal precision and event ambiguity without conflating orders, intended start dates, and physical administrations, we explicitly track six operational milestones (with ICU admission as the reference origin $t=0$, followed by five operational event clocks):
   - $T_{\text{admit}, i}$: ICU admission timestamp ($t=0$, reference origin).
   - $T_{\mathrm{Rx,start}, i}$: Earliest documented systemic antimicrobial prescription start date (`prescriptions.startdate`, calendar-date precision, coarsened to midnight 00:00:00).
   - $T_{\mathrm{abx,pair}, i}$: The specific systemic antimicrobial prescription start date participating in the qualifying infection suspicion pair.
   - $T_{\mathrm{culture,pair}, i}$: Blood culture specimen collection timestamp (`microbiologyevents.charttime`, minute-level precision).
   - $T_{\mathrm{susp}, i}$: Operational infection-suspicion anchor, defined per Seymour et al. (2016) as $\min(T_{\mathrm{abx,pair}, i}, T_{\mathrm{culture,pair}, i})$.
   - $T_{\mathrm{S3}, i}$: Assigned consensus Sepsis-3 organ-dysfunction onset timestamp, evaluated at hourly resolution as the earliest integer hour where $\Delta\text{SOFA}(t) = \text{SOFA}(t) - \text{SOFA}_{\text{base}} \ge 2$ within the 36-hour evaluation window $[T_{\mathrm{susp}, i} - 24\text{h}, T_{\mathrm{susp}, i} + 12\text{h}]$.

2. **Decoupling Treatment and Suspicion Clocks & Mathematical Formulation of Search-Window Lead:**
   - When blood culture collection precedes the antimicrobial order ($T_{\mathrm{culture,pair}} < T_{\mathrm{abx,pair}}$), the suspicion anchor is established by culture ($T_{\mathrm{susp}} = T_{\mathrm{culture,pair}} \ne T_{\mathrm{abx,pair}}$). Consequently, the suspicion anchor and the antimicrobial order proxy are not identical ($T_{\mathrm{treatment}} \ne T_{\mathrm{susp}}$).
   - **Mathematical Formulation of the Search-Window Lead ($G = T_{\mathrm{susp}} - T_{\mathrm{S3}} = +24.21\text{h}$ median):**
     In the executable Sepsis-3 algorithm, SOFA scores are discretized to integer hourly bins relative to ICU admission ($t \in \mathbb{Z}$). The retrospective search window for baseline SOFA and acute onset begins at the floored hourly integer:
     $$\text{baseline\_start\_h}_i = \left\lfloor \frac{T_{\mathrm{susp}, i} - 24\text{h} - T_{\text{admit}, i}}{1\text{ hour}} \right\rfloor$$
     When an acute increase $\Delta\text{SOFA} \ge 2$ is first observed at this lookback boundary bin (which occurred in 67.2% of incident sepsis stays; $N=274/408$), $T_{\mathrm{S3}}$ is assigned as the start of that hourly bin relative to admission:
     $$T_{\mathrm{S3}, i} = T_{\text{admit}, i} + \text{baseline\_start\_h}_i \times 1\text{ hour}$$
     Consequently, the operational search-window lead is:
     $$T_{\mathrm{susp}, i} - T_{\mathrm{S3}, i} = 24.0\text{h} + h \cdot \text{frac}(x_i) < 25.0\text{h}$$
     where $h = 1\text{ hour}$ and $x_i = (T_{\mathrm{susp}, i} - 24h - T_{\text{admit}, i})/h$. The search window ends at the floored hourly integer:
     $$\text{window\_end\_h}_i = \left\lfloor \frac{T_{\mathrm{susp}, i} + 12h - T_{\text{admit}, i}}{h} \right\rfloor$$
     Because the upper boundary bin is floored, evaluated hours never exceed $T_{\mathrm{susp}} + 12\mathrm{h}$, strictly guaranteeing $T_{\mathrm{susp}, i} - T_{\text{S3}, i} \ge -12.0\mathrm{h}$ (empirical minimum: $-11.21\mathrm{h}$). Because $0 \le \text{frac}(\cdot) < 1$, this hourly binning yields an exact analytical bound of $-12.0\mathrm{h} \le T_{\mathrm{susp}, i} - T_{\text{S3}, i} < 25.0\text{h}$ (analytical supremum $25.0\text{h}$), explaining why the empirical cohort distribution exhibits a median of $+24.21\text{h}$ (IQR: $22.76\text{h}$ to $24.59\text{h}$; range: $-11.21\text{h}$ to $+24.99\text{h}$). Across all 274 boundary stays, the difference between $T_{\mathrm{susp}} - T_{\text{S3}}$ and $24.0 + h \cdot \text{frac}(x_i)$ is identically zero ($< 10^{-13}\text{h}$). In 274 of 408 episodes, the assigned onset coincided with the first evaluated search bin. Consequently, onset timing and derived warning intervals were sensitive to the search-window boundary and bin-assignment convention and should not be interpreted as directly observed biological onset.

3. **Complete 24-Class Antimicrobial Dictionary and Normalization Rules:**
   Qualifying systemic antimicrobials were identified across 24 pharmacological classes from BIDMC hospital formulary records in `prescriptions`:
   1. *Natural & Aminopenicillins:* Ampicillin, amoxicillin, penicillin G, penicillin V.
   2. *Antipseudomonal & Extended-Spectrum Penicillins:* Piperacillin, ticarcillin, mezlocillin.
   3. *Penicillinase-Resistant Penicillins:* Nafcillin, oxacillin, dicloxacillin.
   4. *Beta-Lactamase Inhibitor Combinations:* Piperacillin-tazobactam, ampicillin-sulbactam, amoxicillin-clavulanate.
   5. *First-Generation Cephalosporins:* Cefazolin, cephalexin, cefadroxil.
   6. *Second-Generation Cephalosporins:* Cefuroxime, cefoxitin, cefotetan, cefaclor, cefprozil.
   7. *Third-Generation Cephalosporins:* Ceftriaxone, ceftazidime, cefotaxime, cefpodoxime, cefdinir.
   8. *Fourth-Generation Cephalosporins:* Cefepime.
   9. *Fifth-Generation / Advanced Cephalosporins:* Ceftaroline fosamil.
   10. *Carbapenems:* Meropenem, imipenem-cilastatin, ertapenem, doripenem.
   11. *Monobactams:* Aztreonam.
   12. *Fluoroquinolones:* Ciprofloxacin, levofloxacin, moxifloxacin.
   13. *Aminoglycosides:* Gentamicin, tobramycin, amikacin, streptomycin.
   14. *Glycopeptides:* Vancomycin.
   15. *Lipopeptides & Lipoglycopeptides:* Daptomycin.
   16. *Oxazolidinones:* Linezolid.
   17. *Macrolides & Ketolides:* Azithromycin, clarithromycin, erythromycin.
   18. *Tetracyclines & Glycylcyclines:* Doxycycline, minocycline, tigecycline.
   19. *Sulfonamides & Trimethoprim:* Sulfamethoxazole-trimethoprim (co-trimoxazole).
   20. *Nitroimidazoles:* Metronidazole.
   21. *Lincosamides:* Clindamycin.
   22. *Polymyxins:* Colistin (colistimethate sodium), polymyxin B.
   23. *Rifamycins:* Rifampin.
   24. *Other Systemic Antibacterials, Antifungals, & Antivirals:* Nitrofurantoin, fosfomycin, fluconazole, voriconazole, posaconazole, amphotericin B, micafungin, caspofungin, anidulafungin, acyclovir, ganciclovir.

   *Route Normalization & Exclusions:* Enforced systemic routes: `IV`, `IVPB`, `IV BOLUS`, `IV DRIP`, `IV INFUSION`, `INTRAVENOUS`, `PO`, `PO/NG`, `NG`, `GT`, `OGT`, `ORAL`, `NASOGASTRIC`, `GASTROSTOMY TUBE`. Strictly excluded: topical formulations (creams, ointments), ophthalmic/otic drops, catheter flushes, bladder irrigations, inhalations, and intravenous additives (`DRUG_TYPE == "ADDITIVE"`).

#### Table S1C: Medication Clock Specification, Qualifying Formulations, and Ascertainment Ledger

| Specification Dimension | Operational Rule / Parameter | Source Table & Column | Population Count / Coverage |
| :--- | :--- | :--- | :---: |
| **Primary Clocks Compared** | Sepsis-3 suspicion anchor ($T_{\mathrm{susp}} = \min(T_{\mathrm{abx,pair}}, T_{\mathrm{culture,pair}})$) contrasted against earliest filtered 24-class systemic antimicrobial order start date ($T_{\mathrm{Rx,antimicrobial}}$, calendar date coarsened to midnight 00:00:00) | `prescriptions.startdate`, `microbiologyevents.charttime` | Evaluated across all 8,254 test stays |
| **Sepsis-3 Suspicion-Paired Stays ($T_{\mathrm{susp}} < \infty$)** | Stays with qualifying culture–antibiotic suspicion pair | `prescriptions` + `microbiologyevents` | **2,778 / 8,254 (33.66%)**: 408/408 (100.0%) sepsis; 2,370/7,846 (30.21%) controls; 5,476/7,846 (69.79%) controls unpaired ($T_{\mathrm{susp}} = \text{NaN}$) |
| **Documented 24-Class Antimicrobial Orders ($[\text{INTIME}-24\mathrm{h}, \dots)$)** | Stays with Section S1.5 filtered systemic antimicrobial prescription in `prescriptions` | `prescriptions` (24 classes, systemic routes, non-additive) | **4,663 / 8,254 (56.49%)**: 383/408 (93.87%) sepsis (25 [6.13%] fallback to $T_{\mathrm{susp}}$); 4,280/7,846 (54.55%) controls |
| **Untreated Controls (Zero 24-Class Antimicrobials)** | Controls with zero filtered Section S1.5 systemic antimicrobial orders | `prescriptions` (24 classes) | **3,566 / 7,846 (45.45%)** in $[\mathrm{INTIME}-24\mathrm{h}, \dots)$; **43.60%** (3,421/7,846) across full `HADM_ID`. Note absence in hospital records does not verify pre-hospital or outpatient status. |
| **Qualifying Antimicrobial Classes** | 24 major antimicrobial agent classes enumerated in Section S1.5 (penicillins through systemic antivirals) | `prescriptions.drug` | 24 enumerated agent classes |
| **Qualifying Administration Routes** | Systemic routes only: IV, IVPB, IV Bolus, IV Drip, IV Infusion, Intravenous, PO, PO/NG, NG, GT, OGT, Oral, Nasogastric, Gastrostomy Tube | `prescriptions.route` | All systemic enteral and parenteral routes |
| **Excluded Routes & Formulations** | Topical creams, ophthalmic/otic solutions, bladder irrigations, inhalations, and additives (`DRUG_TYPE == "ADDITIVE"`) | `prescriptions.route`, `prescriptions.drug_type` | Strictly excluded from proxy clock |
| **Pre-Surveillance Orders ($\le 19\text{h}$)** | Stays censored completely from pre-anchor risk sets before hour 19 | `T_SUSPICION_H_ICU` vs. `T_RX_ANTIMICROBIAL_H_ICU` | Suspicion $\le 19\text{h}$: **2,287** controls, 0 sepsis; 24-class Rx $\le 19\text{h}$: **3,485** controls, **221** sepsis |
| **Retained Risk Sets ($\mathcal{R}_0$ vs. $\mathcal{R}_0^{\mathrm{Rx}}$)** | Stays retaining $\ge 1$ pre-anchor decision window ($w_{\mathrm{end}} \le C_i$) | $t \le C_i$ | Suspicion $\mathcal{R}_0$: **5,967 active stays** (5,559 ctrl + 408 sep; 150 pos stays); Uniform $\mathcal{R}_0^{\mathrm{Rx}}$: **4,548 active stays** (4,361 ctrl + 187 sep; **68 pos stays**) |
| **Ascertainment Boundaries** | Pre-hospital EMS administrations and outpatient prescriptions are unobserved in retrospective EHR tables | Inpatient EHR tables (`HADM_ID`) | Hospitalization observation boundary |
4. **Directional Suspicion Pairing Rules ($T_{\text{susp}}$):**
   - *Antimicrobial precedes Blood Culture:* Blood culture must follow within $\le 24\text{ hours}$ ($0 \le t_{\text{culture}} - t_{\text{abx}} \le 24\text{h}$); $T_{\text{susp}} = t_{\text{abx}}$.
   - *Blood Culture precedes Antimicrobial:* Antimicrobial order must follow within $\le 72\text{ hours}$ ($0 < t_{\text{abx}} - t_{\text{culture}} \le 72\text{h}$); $T_{\text{susp}} = t_{\text{culture}}$.
   - *Multiple Candidate Pairs & Complete Episode Selection:* All candidate culture–antibiotic pairs within the hospital admission (`HADM_ID`) were evaluated. If an earlier suspected-infection pair did not produce acute organ dysfunction ($\Delta\text{SOFA} \ge 2$), subsequent candidate pairs within the admission were evaluated. The earliest qualifying pair that satisfies $\Delta\text{SOFA} \ge 2$ within $[T_{\text{susp}} - 24\text{h}, T_{\text{susp}} + 12\text{h}]$ confirms consensus Sepsis-3, and $T_{\text{S3}}$ is established at the earliest hour of confirmed organ dysfunction.
5. **Baseline SOFA ($\text{SOFA}_{\text{base}}$):**
   - Evaluated strictly over the 24-hour interval preceding suspicion: $[T_{\text{susp}} - 24\text{h}, T_{\text{susp}}]$.
   - $\text{SOFA}_{\text{base}} = \min\{\text{SOFA}(t) : t \in [T_{\text{susp}} - 24\text{h}, T_{\text{susp}}]\}$.
   - If no physiological or laboratory data were recorded in this interval, baseline SOFA was imputed as 0 (normal organ function prior to acute deterioration, adhering to Seymour et al. Table S2).
6. **Organ-Dysfunction Evaluation Window & Sepsis-3 Onset ($T_{\text{S3}}$):**
   - Evaluated across the 36-hour clinical evaluation window $[T_{\text{susp}} - 24\text{h}, T_{\text{susp}} + 12\text{h}]$.
   - Acute organ dysfunction is confirmed at the earliest integer hour $t$ satisfying:
     $$\Delta\text{SOFA}(t) = \text{SOFA}(t) - \text{SOFA}_{\text{base}} \ge 2$$
   - Sepsis-3 onset timestamp:
     $$T_{\text{S3}} = \min\bigl\{ t \in [T_{\text{susp}} - 24\text{h}, T_{\text{susp}} + 12\text{h}] : \text{SOFA}(t) - \text{SOFA}_{\text{base}} \ge 2 \bigr\}$$

### S1.6 Patient-Clustered Paired Bootstrap and Boundary Tie-Breaking
1. **Clustered Bootstrap Resampling:** Resampling was performed at the unique ICU stay level (`ICUSTAY_ID`, $B = 1,000$ iterations) to preserve within-patient temporal dependencies.
2. **Preservation of Multiplicity:** Duplicate selections of the same patient within a resample were indexed via an integer `copy_idx` ($0, 1, \dots$), maintaining identical exposure and alert multiplicity.
3. **Dynamic Exposure Recomputation (Procedure B):** In each resample $b$, surveillance exposure was computed as $E_b = \frac{1}{24}\sum_{i \in b} h_i$, and the alert quota was dynamically recalculated as $K_b = \text{round}(q \cdot E_b / 100)$.
4. **Deterministic Float64 Tie-Breaking Rule:** Patients were prioritized using the lexicographical key:
   $$\mathcal{B} = \bigl( -\max_{t} s_i(t), \;\text{ICUSTAY\_ID}, \;\text{copy\_idx} \bigr)$$
5. **Explicit Hourly 12-Hour Refractory Lockout Simulation & First-Alert Predicate:** For each evaluated patient stay, decision bins $t \in \{19\mathrm{h}, \dots, 30\mathrm{h}\}$ were scanned in strict chronological order (`simulate_stay_refractory_lockout`). An alert episode fires at hour $t$ iff the stay lies in the budget-selected set ($\text{Elig}_i(t; \tau, \mathcal{B}) = 1$) and no prior alert has fired within the preceding 12-hour refractory lockout window ($t - t_{\mathrm{last}} \ge 12.0\mathrm{h}$), suppressing subsequent alerts across $[t, t+12\mathrm{h})$. Because the mid-stay protocol spans 11 elapsed hours, each stay can emit at most one alert episode, establishing exact empirical equivalence between explicit hourly lockout simulation and stay-maximum score ranking under tie-breaking key $\mathcal{B}$:
   $$t_{\mathrm{first}, i} = \min \bigl\{ t \in \mathcal{T}_i : \text{Elig}_i(t; \tau, \mathcal{B}) = 1 \bigr\}$$
   where $\text{Elig}_i(t; \tau, \mathcal{B}) = \mathbf{1}\{i \in \mathcal{S}_{\text{alerted}}(K) \;\land\; s_i(t) \ge \tau\}$.
6. **Exact Reciprocal NNE Intervals:** For each resample, NNE was calculated as $\text{Alerts} / \text{Detections}$. Percentile confidence intervals were computed via exact reciprocal transformation of unrounded PPV percentiles ($\text{NNE}_{\text{low}} = 100 / \text{PPV}_{\text{upper}}$, $\text{NNE}_{\text{high}} = 100 / \text{PPV}_{\text{low}}$), setting $\text{NNE}_{\text{high}} = +\infty$ when $\text{PPV}_{\text{low}} = 0$.

### S1.7 Cross-Database Validation of the Lookback Floor Boundary Artifact in MIMIC-IV
To verify that the discrete lookback flooring artifact ($G_i = T_{\mathrm{susp}} - T_{\mathrm{S3}} \approx 24\mathrm{h}$) is not idiosyncratic to MIMIC-III MetaVision, we evaluated incident sepsis cohorts across both MIMIC-III ($N=3,581$) and MIMIC-IV ($N=1,596$ incident sepsis ICU stays). 

#### MIMIC-IV Incident Sepsis Cohort Derivation Ledger ($N=1,596$):
1. **Source Database:** MIMIC-IV v3.1 (`mimiciv_icu.icustays`, `mimiciv_hosp.admissions`, `mimiciv_hosp.patients`, `mimiciv_hosp.microbiologyevents`, `mimiciv_hosp.prescriptions`, `mimiciv_hosp.emar`, and `mimiciv_hosp.emar_detail`).
2. **Base Population:** Adult first ICU admissions ($\text{age} \ge 18$ years, $N = 50,920$ unique patient stays in `mimiciv_icu.icustays`).
3. **Suspected Infection Identification ($T_{\mathrm{susp}}$):** Microbiology culture specimen collection paired with systemic IV antimicrobial within $[-24\mathrm{h}, +72\mathrm{h}]$, identifying $18,342$ stays with suspected infection (32,578 stays had no suspected infection).
4. **Consensus Sepsis-3 Identification:** Acute organ dysfunction ($\Delta\mathrm{SOFA} \ge 2$) relative to the pre-suspicion baseline window $[-24\mathrm{h}, T_{\mathrm{susp}}]$ within $[-24\mathrm{h}, +12\mathrm{h}]$ of suspicion, identifying $16,414$ stays meeting Sepsis-3 criteria (1,928 stays with suspected infection had $\Delta\mathrm{SOFA} < 2$, representing uncomplicated infections without acute organ failure).
5. **Prevalent & Post-ICU Sepsis Exclusion:** Stays meeting Sepsis-3 consensus criteria at or prior to ICU admission ($T_{\text{S3}} \le 0\mathrm{h}$) or with suspected infection post-ICU discharge were excluded from incident early-warning analysis ($N = 14,818$ excluded).
6. **Incident ICU Sepsis Cohort:** Exactly $16,414 - 14,818 = \mathbf{1,596}$ incident sepsis ICU stays ($T_{\mathrm{S3}} > 0\mathrm{h}$ during ICU hospitalization; all spanning `anchor_year_group == "2014 - 2016"`).
7. **Electronic Medication Administration Record (eMAR) Verification & Fallback Accounting:** Unlike MIMIC-III (which relies exclusively on date-coarsened `prescriptions.startdate`), MIMIC-IV v3.1 incorporates minute-resolved eMAR timestamps (`hosp/emar.csv.gz` joined to deduplicated `hosp/emar_detail.csv.gz`). Streaming all 42,808,593 eMAR rows (52 distinct `event_txt` states in the cohort) and retaining verified administration events (`Administered`, `Delayed Administered`, `Started`, `Administered in Other Location`, `Partial Administered`, `Restarted`; excluding Not Given, Held, Stopped, Flushed; 31,975 filtered 24-class antimicrobial administrations) established verified `emar.charttime` timestamps for **1,111 / 1,596 (69.61%)** stays (with zero interval-indeterminate cases). An additional **350 / 1,596 (21.93%)** stays without eMAR matches fell back to filtered 24-class `hosp/prescriptions.csv.gz` (accounting for 1 indeterminate midnight-boundary case), and **135 / 1,596 (8.46%)** fell back to $T_{\mathrm{susp}}$. Crucially, `emar_detail.route` was missing in **79.5% (25,429 / 31,975)** of antimicrobial eMAR rows (including all 169 `Started` infusions), requiring explicit retention of parenteral/infusion administrations when excluding non-systemic routes.

| Derivation Stage | Description / Query Filter | Cohort Stays ($N$) | Stage Accounting & Population Role |
| :--- | :--- | :---: | :--- |
| **1. Base ICU Admissions** | Adult patients ($\ge 18$ years), chronological first ICU stay (`mimiciv_icu.icustays`) | 50,920 stays | Base adult ICU population with documented clinical records |
| **2. Suspected Infection Pairing** | Microbiology culture specimen collection paired with systemic IV antimicrobial within $[-24\mathrm{h}, +72\mathrm{h}]$ | 18,342 stays | Identification of suspected clinical infection ($T_{\mathrm{susp}}$); 32,578 stays had no suspected infection |
| **3. Consensus Sepsis-3 Cases** | Acute organ dysfunction ($\Delta\mathrm{SOFA} \ge 2$) within $[-24\mathrm{h}, +12\mathrm{h}]$ of suspicion | 16,414 stays | Confirmed consensus Sepsis-3; 1,928 infected stays lacked acute organ dysfunction ($\Delta\mathrm{SOFA} < 2$) |
| **4. Prevalent & Post-ICU Exclusion** | Sepsis onset prior to ICU arrival ($T_{\mathrm{S3}} \le 0\mathrm{h}$) or suspected infection post-discharge | 14,818 excluded | Prevalent sepsis on presentation excluded from early-warning evaluation |
| **5. Incident ICU Sepsis Cohort** | Acute organ dysfunction onset occurring during ICU stay ($T_{\mathrm{S3}} > 0\mathrm{h}$) | **1,596 stays** | 1,111 (69.61%) eMAR-confirmed; 350 (21.93%) `prescriptions` fallback; 135 (8.46%) $T_{\mathrm{susp}}$ fallback |

#### Explaining Boundary Clustering Differences Across Datasets:
A key distinction between the primary MetaVision benchmark and the cross-database cohorts (broad MIMIC-III and MIMIC-IV) is the proportion of cases clustering at the 24-hour lookback floor ($67.16\%$ in MetaVision vs. $27.56\%$ in broad MIMIC-III and $22.24\%$ in MIMIC-IV). This difference directly reflects study eligibility criteria:
1. **MetaVision Test Cohort ($N=408$):** The primary benchmark explicitly conditioned on second-day ICU surveillance (hours 19–30), intentionally excluding early-onset sepsis stays developing within the first 19 ICU hours ($0 < T_{\text{S3}} \le 19\mathrm{h}$, $N=1,478$). As a result, all retained stays had at least 19 hours of continuous ICU observation before onset. Because ICU patients developing sepsis frequently exhibit pre-existing, fluctuating organ dysfunction from acute admission illness, evaluating a retrospective 24-hour lookback window in patients with extensive ICU charting causes $67.16\%$ of cases to satisfy the organ dysfunction threshold at the very first evaluated bin ($\text{baseline\_start\_h}_i$).
2. **Broad MIMIC-III ($N=3,581$) and MIMIC-IV ($N=1,596$):** In contrast, the unconstrained broad cohorts retain ALL incident sepsis cases ($T_{\text{S3}} > 0\mathrm{h}$), including patients developing sepsis during the first 12–18 hours post-admission. For patients developing sepsis shortly after ICU arrival, the pre-suspicion search window $[-24\mathrm{h}, T_{\mathrm{susp}}]$ extends back into emergency department or pre-hospital transport periods where continuous SOFA parameters were not charted. Consequently, acute organ dysfunction is recorded only upon arrival/ICU charting, moderating boundary clustering from $67.16\%$ to $22.24\%$--$27.56\%$.
3. **Universality of the Phenomenon:** Despite this difference in cohort composition, over one in five incident sepsis stays in modern MIMIC-IV v3.1 ($22.24\%$, $N=355$) cluster identically within 1 hour of the 24-hour lookback floor ($G_i \in [23\mathrm{h}, 25\mathrm{h}]$). This confirms that discrete lookback flooring is a fundamental structural feature of the Sepsis-3 consensus search window $[-24\mathrm{h}, +12\mathrm{h}]$, persisting even when treatment timing is governed predominantly by minute-resolved eMAR administration logs.

#### Empirical Cross-Database Replication:
As demonstrated in Table S1D, a substantial clustering at the $-24\mathrm{h}$ boundary persists across both datasets: $27.56\%$ ($987/3,581$) in MIMIC-III Broad and $22.24\%$ ($355/1,596$) in MIMIC-IV incident stays have operational onset assigned within 1 hour of the 24-hour lookback floor ($G_i \in [23\mathrm{h}, 25\mathrm{h}]$; median lead gap in MIMIC-IV: $+24.30\mathrm{h}$, IQR: $23.80\text{--}24.67\mathrm{h}$). Across all 1,596 incident stays in MIMIC-IV, the overall median lead gap was $+1.43\mathrm{h}$ (IQR: $-1.44\text{--}+22.22\mathrm{h}$; range: $-11.97\text{--}+24.99\mathrm{h}$). This cross-database replication confirms that lookback flooring is an intrinsic mathematical consequence of applying the operational Sepsis-3 consensus search window $[-24\mathrm{h}, +12\mathrm{h}]$ (adapted from Seymour et al.'s original $[-48\mathrm{h}, +24\mathrm{h}]$ formulation) to pre-existing organ dysfunction across all clinical EHR platforms, persisting under eMAR-based antimicrobial verification.

#### Table S1D: Cross-Database Sensitivity Analysis of Sepsis-3 Lookback Flooring
| Cohort / Database | Sepsis Admissions ($N$) | Boundary-Floor Assigned Cases ($G_i \in [23\mathrm{h}, 25\mathrm{h}]$) | Floor Share (%) | Median Lead Gap ($T_{\mathrm{susp}} - T_{\mathrm{S3}}$) | Lead Gap IQR [25th, 75th] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-III MetaVision (Primary Test)** | 408 | 274 | 67.16% | +24.21 h | [+22.76 h, +24.59 h] |
| **MIMIC-III Broad Historical (CareVue+MV)** | 3,581 | 987 | 27.56% | +4.14 h | [-4.47 h, +23.47 h] |
| **MIMIC-IV Incident Sepsis (Modern Validation)** | 1,596 | 355 | 22.24% | +1.43 h | [-1.44 h, +22.22 h] |

### S1.8 Theoretical Operating Characteristics Across Discrimination Regimes (What-If AUROC Simulation)
To disentangle whether low bedside PPV ($1.72\%$) and high alarm burden (NNE 58.1) stem primarily from classifier discrimination versus the mathematics of screening at low prevalence ($\pi = 0.694\%$) under bedside alert ceilings, we modeled theoretical alert frontiers using standard binormal signal detection theory across a spectrum of AUROCs ($0.55$ to $0.90$). Under an operational ceiling of $10.0$ alert episodes per 100 surveillance patient-days (emitted alert rate = $0.4167\%$ of evaluated windows), the required operational specificity is strictly $>99.5\%$. 

As shown in Table S5, even a high-performing classifier with $\text{AUROC} = 0.85$ operating under this exact bedside workload ceiling achieves a sensitivity of only $10.81\%$ and a window-level PPV of $18.00\%$ ($\text{NNE} = 5.6$). In other words, even under AUROC 0.85, **over $82\%$ of emitted bedside alerts remain false alarms**, and nearly $90\%$ of sepsis cases go undetected during hourly screening. This demonstrates that alert fatigue and low population yield in continuous ICU early warning are fundamentally driven by low hourly prevalence and strict bedside alert budgets (the base-rate fallacy), rather than machine learning architecture limitations alone.

#### Table S5: Theoretical Operating Characteristics Across Hypothetical AUROCs Under Bedside Budget Ceiling ($q = 10.0$ ep / 100 pt-days, $\pi = 0.694\%$)
| Target AUROC | Operating Sensitivity (%) | Operating Specificity (%) | Emitted Alert Rate (%) | Simulated Window-Level PPV (%) | Number Needed to Evaluate (NNE) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.55** | 0.69% | 99.59% | 0.4167% | 1.15% | 86.9 |
| **0.60** | 1.12% | 99.59% | 0.4167% | 1.86% | 53.7 |
| **0.6326 (Empirical)** | 1.52% | 99.59% | 0.4167% | 2.53% | 39.6 |
| **0.70** | 2.80% | 99.60% | 0.4167% | 4.67% | 21.4 |
| **0.75** | 4.39% | 99.61% | 0.4167% | 7.30% | 13.7 |
| **0.80** | 6.86% | 99.63% | 0.4167% | 11.42% | 8.8 |
| **0.85** | 10.81% | 99.66% | 0.4167% | 18.00% | 5.6 |
| **0.90** | 17.42% | 99.70% | 0.4167% | 29.01% | 3.4 |

### S1.9 Retrospective Baseline SOFA Determination Mechanics and Consensus Lookback Limitations
The consensus Sepsis-3 operationalization (Seymour et al., JAMA 2016) defines baseline SOFA ($\text{SOFA}_{\text{base}}$) as the minimum total SOFA observed within the 24-hour candidate interval $[T_{\mathrm{susp}} - 24\mathrm{h}, T_{\mathrm{susp}}]$ preceding clinical suspicion. In patients who present with established or fluctuating organ failure, this retrospective minimum can temporally succeed the first bin meeting acute organ dysfunction criteria ($\Delta\text{SOFA} \ge 2$) if organ dysfunction subsequently resolves prior to $T_{\mathrm{susp}}$. Consequently, onset assignment relative to a retrospective search-window minimum represents a mathematical boundary property of the consensus phenotyping algorithm, rather than an observed physiological deterioration from an antecedent pre-ICU baseline. This highlights the critical need for prospective benchmarks to utilize antecedent-only physiological baselines.

---

## Table S1A: Complete Cohort Inclusion, Exclusion, and Progression Ledger

| Progression Stage / Cohort Partition | ICU Stays ($N$) | Evaluated Decision Windows | Surveillance Volume | Proportion / Window Prevalence | Clinical Definition & Measurement Convention |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Base Prospective-Replay Test Cohort** | 8,254 | 97,700 (out of 99,048 scheduled) | 4,070.8 evaluation-bin patient-days (97,700 patient-hours) | 100.0% of cohort | Adult first ICU admissions (MetaVision era: 2008–2012) conditioned on total ICU stay $\text{LOS} \ge 4\text{h}$ excluding CSRU. Evaluated across up to 12 scheduled hourly decision bins $[t-1, t]$ indexed to $t \in \{19\dots30\}\text{h}$ post-admission (second-day ICU surveillance window $[19, 30]\text{h}$). 1,348 windows unobserved (623 post-sepsis onset right-censoring, 725 benchmark generator duration capping $\min(12, \lfloor\text{LOS}\rfloor)$ in 180 stays with $\text{LOS} < 12\text{h}$). |
| **2. Non-Sepsis Control ICU Stays** | 7,846 | 93,427 outcome-negative | 3,892.8 patient-days (93,427 patient-hours) | 95.06% of stays | Patients without consensus Sepsis-3 during hospitalization. Evaluated under benchmark generator rule $\min(12, \lfloor\text{LOS}\rfloor)$: 180 stays with $\text{LOS} < 12\text{h}$ allocated $\lfloor\text{LOS}\rfloor$ bins, accounting for 725 unobserved windows; remaining 7,666 stays had $\text{LOS} \ge 12.06\text{h}$ and were allocated all 12 bins ($91,992$ windows; forward-filled if $\text{LOS} < 30\text{h}$). |
| **3. Consensus Sepsis-3 Stays ($S=1$)** | 408 | 4,273 windows (678 positive, 3,595 negative) | 178.0 patient-days (4,273 patient-hours) | 4.94% of stays | Patients meeting Sepsis-3 consensus criteria (blood culture + systemic antibiotic + acute $\Delta\text{SOFA} \ge 2$). Median onset: hour 49.0 (IQR: 30.0h–77.0h; range: 20h–369h). 110 stays right-censored upon onset prior to hour 30 (623 windows). |
| &emsp;**3a. Late-Onset Sepsis (Onset $>36\text{h}$)** | 257 | 3,084 outcome-negative windows | 128.5 patient-days (3,084 patient-hours) | 63.0% of septic stays | Onset occurs after hour 36. 6-hour lookback $[T_{\text{S3}} - 6, T_{\text{S3}}]$ does not intersect surveillance window $[19, 30]$. All windows are outcome-negative baseline surveillance ($V_i = 0$). |
| &emsp;**3b. Surveillance-Covered Sepsis ($V=1$)** | 151 | 1,189 windows (678 positive, 511 negative) | 49.5 patient-days (1,189 patient-hours) | 37.0% of septic stays | Onset occurs between ICU hours 20 and 36, such that $[T_{\text{S3}} - 6\text{h}, T_{\text{S3}}]$ intersects surveillance interval $[19, 30]$ ($V_i = 1$). |
| **4. Canonical Sepsis-3 Risk Set ($H=6\text{h}$)** | 8,254 (151 horizon-pos) | 97,700 (678 pos / 97,022 neg) | 4,070.8 patient-days | 0.694% window prevalence | Full unconstrained risk set. Target windows have end-time within 6 hours before Sepsis-3 onset ($0 < T_{\text{S3}} - t \le 6\text{h}$). |
| **5. Suspicion-Censored Set $\mathcal{R}_0$ ($\delta=0\text{h}$)** | 5,967 (5,967 active; 150 horizon-pos) | 70,192 (674 pos / 69,518 neg) | 2,924.7 patient-days | 0.960% window prevalence | Uniform suspicion-pair censoring ($w_{\text{end}} \le T_{\mathrm{susp}}$) across both cases and controls. Retains 5,559 controls (5,476 non-suspicion + 83 late-suspicion) and all 408 sepsis stays (150/151 covered stays maintain $\ge 1$ horizon-positive window; 1 covered stay with $T_{\mathrm{susp}} = 24.37\mathrm{h}$ retains 6 pre-suspicion negative windows). |
| **6. Buffered Suspicion Set $\mathcal{R}_2$ ($\delta=2\text{h}$)** | 5,967 (5,967 active; 149 horizon-pos) | 70,129 (663 pos / 69,466 neg) | 2,922.0 patient-days | 0.945% window prevalence | Suspicion-pair censoring requiring a 2-hour margin ($w_{\text{end}} + 2\text{h} \le T_{\mathrm{susp}}$). 149 out of 151 covered patients (98.7%) maintain $\ge 1$ actionable target window. |
| **7. Uniform Pre-Antimicrobial Task $\mathcal{R}_0^{\mathrm{Rx}}$ ($\delta=0\text{h}$)** | 4,548 active (68 horizon-pos) | 52,906 (279 pos / 52,627 neg) | 2,204.4 patient-days | 0.527% window prevalence | Uniform pre-antimicrobial eligibility requiring $t \le T_{\mathrm{Rx,antimicrobial}}$ (Section S1.5 24-class systemic prescriptions in $[\mathrm{INTIME}-24\mathrm{h}, \dots)$; stays without matched Rx retained as untreated). Retains 4,361 controls (3,566 untreated + 795 initiating $>19\text{h}$; excludes 3,485 pre-treated controls [$41,696$ windows] and 687 partial windows across 139 stays) alongside 187 sepsis stays (68 covered stays contribute 279 positive windows: 58 with Rx after window [239 pos] + 10 unmatched [40 pos]). |
| **8. Uniform Buffered Pre-Antimicrobial Task $\mathcal{R}_2^{\mathrm{Rx}}$ ($\delta=2\text{h}$)** | 4,531 active (67 horizon-pos) | 52,542 (270 pos / 52,272 neg) | 2,189.2 patient-days | 0.514% window prevalence | Uniform pre-antimicrobial eligibility requiring 2-hour margin ($t + 2\text{h} \le T_{\mathrm{Rx,antimicrobial}}$); retains 4,346 controls and 185 sepsis stays (67 covered horizon-positive stays, 270 positive windows; 334 additional control windows and 30 sepsis windows removed by margin). |

---

## Table S1B: Baseline Demographic and Clinical Characteristics of Study Cohorts (MetaVision Test Set, N=8,254)

*Values are median [interquartile range] or count (percentage) across unique adult ICU stays. Extracted directly from MIMIC-III Clinical Database v1.4.*

| Demographic or Clinical Characteristic | Total Base Test Cohort ($N=8,254$) | Incident Sepsis-3 Cases ($N=408$) | Non-Sepsis Controls ($N=7,846$) |
| :--- | :---: | :---: | :---: |
| **Age at Admission (years)**, median [IQR] | 64.0 [50.0–78.0] | 64.0 [52.0–76.0] | 64.0 [50.0–78.0] |
| **Gender**, $n$ (%) | | | |
| &emsp;Male | 4,415 (53.5%) | 254 (62.3%) | 4,161 (53.0%) |
| &emsp;Female | 3,839 (46.5%) | 154 (37.7%) | 3,685 (47.0%) |
| **Ethnicity**, $n$ (%) | | | |
| &emsp;White | 6,059 (73.4%) | 277 (67.9%) | 5,782 (73.7%) |
| &emsp;Black / African American | 739 (9.0%) | 27 (6.6%) | 712 (9.1%) |
| &emsp;Hispanic / Latino | 321 (3.9%) | 14 (3.4%) | 307 (3.9%) |
| &emsp;Asian | 244 (3.0%) | 11 (2.7%) | 233 (3.0%) |
| &emsp;Other / Unknown | 891 (10.8%) | 79 (19.4%) | 812 (10.3%) |
| **First ICU Care Unit**, $n$ (%) | | | |
| &emsp;Medical Intensive Care Unit (MICU) | 3,131 (37.9%) | 69 (16.9%) | 3,062 (39.0%) |
| &emsp;Surgical Intensive Care Unit (SICU) | 2,129 (25.8%) | 138 (33.8%) | 1,991 (25.4%) |
| &emsp;Trauma / Surgical ICU (TSICU) | 1,624 (19.7%) | 155 (38.0%) | 1,469 (18.7%) |
| &emsp;Coronary Care Unit (CCU) | 1,370 (16.6%) | 46 (11.3%) | 1,324 (16.9%) |
| &emsp;Cardiac Surgery Recovery Unit (CSRU) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Total ICU Length of Stay (days)**, median [IQR] | 1.69 [1.04–2.95] | 8.74 [5.66–13.03] | 1.62 [1.02–2.73] |
| **In-Hospital Mortality**, $n$ (%) | 736 (8.9%) | 86 (21.1%) | 650 (8.3%) |
| **Elixhauser-van Walraven Comorbidity Score**, median [IQR] | 7.0 [0.0–15.0] | 9.0 [4.0–17.0] | 7.0 [0.0–15.0] |
| **Sepsis-3 Suspicion-Paired Stays ($T_{\mathrm{susp}} < \infty$)**, $n$ (%) | 2,778 (33.7%) | 408 (100.0%) | 2,370 (30.2%) |
| &emsp;Non-Suspicion Stays ($T_{\mathrm{susp}} = \text{NaN}$) | 5,476 (66.3%) | 0 (0.0%) | 5,476 (69.8%) |
| **Documented 24-Class Antimicrobials ($[\text{INTIME}-24\mathrm{h}, \dots)$)**, $n$ (%) | 4,663 (56.5%) | 383 (93.9%) | 4,280 (54.6%) |
| &emsp;Zero 24-Class Antimicrobials | 3,591 (43.5%) | 25 (6.1%) | 3,566 (45.4%; 43.6% full HADM) |

*Note: Demographics are 100% complete across all 8,254 unique adult ICU stays (0% missing across age, sex, ethnicity, care unit, LOS, and mortality). Admissions to the Cardiac Surgery Recovery Unit (CSRU) were explicitly excluded during cohort construction (\texttt{EXCLUDED\_CARE\_UNITS = \{'CSRU'\}}) to prevent confounding from routine postoperative cardiopulmonary bypass and transient non-infectious systemic inflammation. Surveillance was evaluated across up to 12 scheduled hourly decision bins $[t-1, t]$ indexed to the second-day ICU surveillance window $t \in \{19, \dots, 30\}\mathrm{h}$ post-admission. Under the upstream benchmark window generator, eligible stays ($\text{LOS} \ge 4\mathrm{h}$) were allocated $\min(12, \lfloor\text{LOS}\rfloor)$ evaluation bins: 7,666 non-sepsis controls (97.7%; median ICU LOS 1.62 days, IQR [1.02--2.73] days, all $\ge 12.06\mathrm{h}$) were allocated all 12 surveillance bins ($91,992$ windows; with observations forward-filled when $\text{LOS} < 30\mathrm{h}$), while 180 controls with $\text{LOS} < 12\mathrm{h}$ were allocated $\lfloor\text{LOS}\rfloor$ bins, contributing 4 to 11 observed windows ($1,435$ windows) and accounting for all 725 unobserved control windows. In sensitivity analysis restricting to $\text{LOS} \ge 30\mathrm{h}$ ($N=5,231$ stays, $62,149$ windows), all model discrimination rankings and audit findings remained fully invariant (Supplementary Section S1.1).*

---

## Table S2: Complete Model Discrimination across Risk Sets and Post-Calibration Metrics

*Held-out point estimates ($B=0$) and $B=1,000$ patient-clustered bootstrap percentile 95% confidence intervals on the MetaVision test cohort ($N=8,254$ stays, 97,700 decision windows, 678 positives).*

| Model Architecture | Canonical ($\mathcal{R}$)<br>AUROC [95% CI] | Canonical ($\mathcal{R}$)<br>AUPRC % [95% CI] | Suspicion-Cens. ($\mathcal{R}_0$)<br>AUROC [95% CI] | Suspicion-Cens. ($\mathcal{R}_0$)<br>AUPRC % [95% CI] | Buffered Susp. ($\mathcal{R}_2$)<br>AUROC [95% CI] | Buffered Susp. ($\mathcal{R}_2$)<br>AUPRC % [95% CI] | Paired $\Delta\text{AUROC}$<br>($\mathcal{R}_0 - \mathcal{R}$) [95% CI] | Test Brier Score<br>($\text{BS}_{\text{null}} = 0.006891$) | Test Quantile ECE %<br>(Uncal $\to$ Cal) | Calibration<br>Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiMamba SSM (Proposed)** | 0.6326 (0.5872–0.6733) | 1.209% (0.892%–1.769%) | 0.6433 (0.5998–0.6835) | 1.656% (1.235%–2.329%) | 0.6447 (0.6002–0.6860) | 1.647% (1.220%–2.331%) | +0.0107 (+0.0060 to +0.0175) | 0.006882 | 1.15% $\to$ 0.155% | 0.925 |
| **Multi-Model Stacking Ensemble** | 0.6284 (0.5829–0.6699) | 1.206% (0.882%–1.748%) | 0.6351 (0.5897–0.6771) | 1.621% (1.207%–2.263%) | 0.6370 (0.5913–0.6799) | 1.613% (1.198%–2.255%) | +0.0067 (+0.0021 to +0.0137) | 0.006883 | 1.24% $\to$ 0.132% | 0.930 |
| **Random Forest** | 0.6108 (0.5643–0.6535) | 1.080% (0.821%–1.434%) | 0.6143 (0.5684–0.6575) | 1.470% (1.138%–1.920%) | 0.6173 (0.5712–0.6612) | 1.461% (1.120%–1.916%) | +0.0034 (-0.0008 to +0.0101) | 0.006885 | 1.42% $\to$ 0.125% | 0.925 |
| **Mask-Aware Clinical Transformer** | 0.5942 (0.5467–0.6410) | 1.013% (0.766%–1.303%) | 0.5961 (0.5490–0.6422) | 1.382% (1.048%–1.760%) | 0.5954 (0.5480–0.6426) | 1.365% (1.032%–1.752%) | +0.0020 (-0.0024 to +0.0083) | 0.006888 | 1.38% $\to$ 0.136% | 0.928 |
| **Tabular GBDT (XGBoost)** | 0.5670 (0.5208–0.6102) | 0.977% (0.739%–1.357%) | 0.5643 (0.5186–0.6082) | 1.320% (1.008%–1.817%) | 0.5652 (0.5192–0.6099) | 1.313% (0.998%–1.811%) | -0.0027 (-0.0070 to +0.0038) | 0.006889 | 1.65% $\to$ 0.100% | 0.935 |
| **Tabular GBDT (LightGBM)** | 0.5613 (0.5161–0.6026) | 0.893% (0.694%–1.195%) | 0.5587 (0.5139–0.6010) | 1.222% (0.957%–1.629%) | 0.5598 (0.5145–0.6033) | 1.214% (0.949%–1.630%) | -0.0026 (-0.0070 to +0.0038) | 0.006890 | 1.71% $\to$ 0.123% | 0.933 |
| **Logistic Regression (L2)** | 0.5593 (0.5097–0.6048) | 0.939% (0.716%–1.218%) | 0.5654 (0.5157–0.6107) | 1.337% (1.012%–1.740%) | 0.5657 (0.5150–0.6127) | 1.325% (1.002%–1.731%) | +0.0061 (+0.0023 to +0.0116) | 0.006891 | 1.50% $\to$ 0.187% | 0.933 |
| **Clinical Transformer (Baseline)** | 0.5239 (0.4808–0.5653) | 0.808% (0.609%–1.381%) | 0.5296 (0.4851–0.5712) | 1.147% (0.857%–1.904%) | 0.5286 (0.4834–0.5705) | 1.131% (0.845%–1.894%) | +0.0057 (+0.0019 to +0.0110) | 0.006893 | 1.82% $\to$ 0.165% | 0.926 |

*Note: Evaluated across the held-out MetaVision test cohort ($N=8,254$ stays, 97,700 decision windows, 678 positives, positive window prevalence $\pi = 0.694\%$). At prevalence $\pi = 0.00694$, the uninformative null Brier score is $\text{BS}_{\text{null}} = \pi(1-\pi) = 0.006891$. Test calibration metrics reflect post-calibration Brier scores, quantile Expected Calibration Error (ECE) before and after calibration ($T=1.15$ for deep sequence models, Platt scaling for tabular models), and post-calibration logistic calibration slopes evaluated on the MetaVision test set ($0.925\text{--}0.935$, where 1.0 indicates perfect calibration across predictions). In Table S2, both cases and controls in $\mathcal{R}_0$ and $\mathcal{R}_2$ were uniformly censored at the clinical suspicion pair clock ($T_{\mathrm{susp}}$, populated on 408 sepsis stays and 2,370 paired controls; 5,476 unpaired controls retained as un-censored), preserving rank order relative to the canonical stream. Table S2B directly evaluates uniform pre-antimicrobial censoring using the Section S1.5 24-class antimicrobial dictionary ($\mathcal{R}_0^{\mathrm{Rx}}$), exposing the loss of deep sequential models' global discrimination advantage when genuinely pre-treated observations are removed. Upstream developmental validation in the CareVue split ($N=2,593$ stays, 337 sepsis cases) demonstrated consistent discrimination (BiMamba SSM validation AUROC $0.621$ [95% CI: $0.584\text{--}0.658$], baseline architectures range $0.56\text{--}0.62$; Section S1.4).*

---

## Table S2B: Uniform Pre-Antimicrobial Risk Set ($\mathcal{R}_0^{\mathrm{Rx}}$) Discrimination Benchmark

*Evaluated across the restored uniform pre-antimicrobial risk set ($\mathcal{R}_0^{\mathrm{Rx}}$: 4,548 active stays, 68 horizon-positive sepsis stays, 52,906 decision windows, 279 positive windows, prevalence $\pi = 0.527\%$; generated from `Table2B_PreAntimicrobial_R0_Rx_Benchmark_CI.csv`, $B=1,000$ patient-clustered bootstrap resamples, seed 42).*

| Model Architecture | $\mathcal{R}_0^{\mathrm{Rx}}$ AUROC [95% CI] | $\mathcal{R}_0^{\mathrm{Rx}}$ AUPRC % [95% CI] | Paired $\Delta\text{AUROC}$ ($\mathcal{R}_0^{\mathrm{Rx}} - \mathcal{R}$) [95% CI] | Canonical $\to \mathcal{R}_0^{\mathrm{Rx}}$ Rank |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.6308 (0.5620–0.6989) | 1.060% (0.635%–2.030%) | +0.0200 (-0.0308 to +0.0721) | #3 $\to$ #1 |
| **Multi-Model Stacking Ensemble** | 0.6222 (0.5529–0.6903) | 1.073% (0.628%–2.208%) | -0.0061 (-0.0585 to +0.0470) | #2 $\to$ #2 |
| **BiMamba SSM (Proposed)** | 0.6158 (0.5447–0.6828) | 1.039% (0.597%–2.388%) | -0.0168 (-0.0675 to +0.0365) | #1 $\to$ #3 |
| **Logistic Regression (L2)** | 0.5962 (0.5258–0.6601) | 0.861% (0.556%–1.297%) | +0.0369 (-0.0189 to +0.0880) | #7 $\to$ #4 |
| **Tabular GBDT (XGBoost)** | 0.5699 (0.5039–0.6356) | 0.852% (0.529%–1.600%) | +0.0029 (-0.0477 to +0.0574) | #5 $\to$ #5 |
| **Tabular GBDT (LightGBM)** | 0.5656 (0.5024–0.6257) | 0.712% (0.474%–1.122%) | +0.0043 (-0.0442 to +0.0575) | #6 $\to$ #6 |
| **Mask-Aware Clinical Transformer** | 0.5574 (0.4842–0.6232) | 0.732% (0.466%–1.161%) | -0.0368 (-0.0888 to +0.0164) | #4 $\to$ #7 |
| **Clinical Transformer (Baseline)** | 0.5161 (0.4502–0.5798) | 0.617% (0.414%–0.977%) | -0.0079 (-0.0568 to +0.0387) | #8 $\to$ #8 |

---

## Table S3A: Authoritative Operational Alert-Budget Workload Under 12h Refractory Policy

*Directly serialized from canonical `reports/tables/Table3_Alert_Budget_Refractory_Workload.csv` under Procedure B (Empirical Burden-Matched Bootstrap, $B=1,000$). At each resample, exposure $E_b = \frac{1}{24}\sum h_i$ is dynamically recomputed to adjust the target alert count $K_b = \text{round}(q \cdot E_b / 100)$. Secondary key sorting `[-max_score, ICUSTAY_ID, copy_idx]` preserves bootstrap multiplicity. Detections evaluated at first eligible alert $t_{\mathrm{first}, i} = \min \{ t \in \mathcal{T}_i : \text{Elig}_i(t; \tau, \mathcal{B}) = 1 \}$ where $\text{Elig}_i(t; \tau, \mathcal{B}) = \mathbf{1}\{i \in \mathcal{S}_{\text{alerted}}(K) \;\land\; s_i(t) \ge \tau\}$.*

| Prespecified Alert Budget | Model Architecture | Operating Threshold ($\tau$) | Emitted Alert Episodes | Emitted Rate (/100 pt-days) | Episode PPV % [95% CI] | True Positive Sepsis Detections | Pretreatment Detections ($\delta=0\text{h}$) | Pretreatment Detections ($\delta=2\text{h}$) | Detection Sensitivity in Covered % [95% CI] | Overall Sepsis Detection Yield % [95% CI] | NNE per Detected Patient [95% CI] | Zero-Detection Fraction ($f_0$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5.0 episodes / 100 pt-days** | **Multi-Model Stacking Ensemble** | 0.0145 | 204 | 5.01 | 2.94 (0.98–5.88)% | 6 | 6 | 6 | 3.97 (1.31–7.65)% | 1.47 (0.49–2.86)% | 34.0 (17.0–102.0) | 0.002 |
| | **Tabular GBDT (LightGBM)** | 0.0117 | 204 | 5.01 | 2.94 (0.98–5.39)% | 6 | 6 | 6 | 3.97 (1.26–7.10)% | 1.47 (0.47–2.61)% | 34.0 (18.5–102.0) | 0.001 |
| | **BiMamba SSM (Proposed)** | 0.0187 | 204 | 5.01 | 1.96 (0.49–4.45)% | 4 | 4 | 4 | 2.65 (0.65–6.20)% | 0.98 (0.24–2.31)% | 51.0 (22.5–204.0) | 0.015 |
| | **Tabular GBDT (XGBoost)** | 0.0122 | 204 | 5.01 | 1.96 (0.49–3.94)% | 4 | 4 | 4 | 2.65 (0.63–5.63)% | 0.98 (0.23–2.09)% | 51.0 (25.4–204.0) | 0.015 |
| | **Random Forest** | 0.0177 | 204 | 5.01 | 1.47 (0.00–3.45)% | 3 | 3 | 3 | 1.99 (0.00–4.49)% | 0.74 (0.00–1.70)% | 68.0 (29.0–+inf) | 0.041 |
| | **Clinical Transformer (Baseline)** | 0.0101 | 204 | 5.01 | 0.98 (0.00–2.46)% | 2 | 2 | 2 | 1.32 (0.00–3.50)% | 0.49 (0.00–1.27)% | 102.0 (40.6–+inf) | 0.130 |
| | **Logistic Regression (L2)** | 0.0103 | 204 | 5.01 | 0.98 (0.00–2.94)% | 2 | 2 | 2 | 1.32 (0.00–3.85)% | 0.49 (0.00–1.45)% | 102.0 (34.0–+inf) | 0.138 |
| | **Mask-Aware Transformer** | 0.0120 | 204 | 5.01 | 0.00 (0.00–0.00)%* | 0 | 0 | 0 | 0.00 (0.00–0.00)%* | 0.00 (0.00–0.00)%* | Undefined (+inf) | 0.989 |
| **10.0 episodes / 100 pt-days** | **BiMamba SSM (Proposed)** | 0.0165 | 407 | 10.00 | 1.72 (0.49–2.95)% | 7 | 7 | 7 | 4.64 (1.33–8.16)% | 1.72 (0.49–2.93)% | 58.1 (33.9–203.5) | 0.001 |
| | **Tabular GBDT (LightGBM)** | 0.0110 | 407 | 10.00 | 1.72 (0.49–2.95)% | 7 | 7 | 7 | 4.64 (1.38–7.74)% | 1.72 (0.49–2.89)% | 58.1 (33.9–203.5) | 0.000 |
| | **Multi-Model Stacking Ensemble** | 0.0131 | 407 | 10.00 | 1.47 (0.25–2.46)% | 6 | 6 | 6 | 3.97 (0.70–6.98)% | 1.47 (0.26–2.54)% | 67.8 (40.7–407.0) | 0.004 |
| | **Tabular GBDT (XGBoost)** | 0.0114 | 407 | 10.00 | 1.47 (0.49–2.94)% | 6 | 6 | 6 | 3.97 (1.32–7.65)% | 1.47 (0.49–2.85)% | 67.8 (34.0–203.5) | 0.001 |
| | **Random Forest** | 0.0158 | 407 | 10.00 | 1.47 (0.49–2.70)% | 6 | 6 | 6 | 3.97 (1.26–7.29)% | 1.47 (0.47–2.70)% | 67.8 (37.0–204.0) | 0.004 |
| | **Mask-Aware Transformer** | 0.0110 | 407 | 10.00 | 1.23 (0.25–2.46)% | 5 | 5 | 5 | 3.31 (0.74–6.67)% | 1.23 (0.26–2.48)% | 81.4 (40.7–407.0) | 0.004 |
| | **Clinical Transformer (Baseline)** | 0.0094 | 407 | 10.00 | 1.23 (0.25–2.46)% | 5 | 5 | 5 | 3.31 (0.68–6.38)% | 1.23 (0.25–2.37)% | 81.4 (40.7–407.0) | 0.007 |
| | **Logistic Regression (L2)** | 0.0095 | 407 | 10.00 | 0.98 (0.25–1.97)% | 4 | 4 | 4 | 2.65 (0.59–5.51)% | 0.98 (0.23–2.07)% | 101.8 (50.8–408.0) | 0.021 |
| **20.0 episodes / 100 pt-days** | **Tabular GBDT (XGBoost)** | 0.0105 | 814 | 20.00 | 1.84 (0.98–2.70)% | 15 | 15 | 15 | 9.93 (5.26–14.47)% | 3.68 (1.87–5.29)% | 54.3 (37.0–101.9) | 0.000 |
| | **Mask-Aware Transformer** | 0.0099 | 814 | 20.00 | 1.72 (0.74–2.58)% | 14 | 14 | 14 | 9.27 (4.54–13.77)% | 3.43 (1.59–5.19)% | 58.1 (38.8–135.7) | 0.000 |
| | **Logistic Regression (L2)** | 0.0088 | 814 | 20.00 | 1.35 (0.49–2.09)% | 11 | 11 | 11 | 7.28 (2.74–11.11)% | 2.70 (0.99–4.18)% | 74.0 (47.8–203.7) | 0.000 |
| | **BiMamba SSM (Proposed)** | 0.0142 | 814 | 20.00 | 1.23 (0.49–2.09)% | 10 | 10 | 10 | 6.62 (3.07–10.89)% | 2.45 (1.05–4.10)% | 81.4 (47.9–203.2) | 0.000 |
| | **Tabular GBDT (LightGBM)** | 0.0105 | 814 | 20.00 | 1.23 (0.61–2.09)% | 10 | 10 | 10 | 6.62 (3.11–11.04)% | 2.45 (1.15–4.10)% | 81.4 (47.9–163.0) | 0.000 |
| | **Random Forest** | 0.0131 | 814 | 20.00 | 1.11 (0.49–1.85)% | 9 | 9 | 9 | 5.96 (2.70–9.68)% | 2.21 (0.96–3.69)% | 90.4 (54.2–203.7) | 0.001 |
| | **Multi-Model Stacking Ensemble** | 0.0115 | 814 | 20.00 | 0.98 (0.37–1.72)% | 8 | 8 | 8 | 5.30 (2.04–9.15)% | 1.96 (0.74–3.43)% | 101.8 (58.1–271.3) | 0.000 |
| | **Clinical Transformer (Baseline)** | 0.0088 | 814 | 20.00 | 0.86 (0.25–1.48)% | 7 | 7 | 7 | 4.64 (1.51–8.18)% | 1.72 (0.52–3.04)% | 116.3 (67.8–407.0) | 0.001 |

*Note: In this observed sample, horizon-correct detections and detections satisfying the two-hour pre-suspicion timing buffer ($t_{\mathrm{first}, i} + 2\text{h} \le T_{\mathrm{susp}, i}$) were identical across all models and operating points. Column pretreatment detections report precedence relative to clinical suspicion ($T_{\mathrm{susp}}$); against filtered 24-class antimicrobial ordering ($T_{\mathrm{Rx,antimicrobial}}$) at the 10-episode budget, 2 of 7 timely BiMamba detections preceded systemic antimicrobials while pre-treated controls ($T_{\mathrm{Rx,antimicrobial}} \le 19\mathrm{h}$) consumed 52.3%--59.7% of all emitted alerts across architectures. Alert episodes were evaluated across the full canonical surveillance stream (4,070.8 patient-days, 97,700 windows); reference anchors $C_i$ were used retrospectively to adjudicate advance-warning timeliness, not to filter observation volume prior to alert generation.*

---

## Table S3B: Full-Precision IEEE 754 Boundary Score Tie Audit

*Evaluated on full-precision 64-bit floating point scores in held-out test data ($N=8,254$ stays).*

| Prespecified Budget | Model Architecture | Exact Cutoff Score (Float64) | Stays Strictly Above | Stays Tied at Boundary | Stays Selected from Tied | Selection Policy |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **5.0 episodes / 100 pt-days** | Multi-Model Stacking Ensemble | `0.014490108370127998` | 203 | 2 | 1 | Ascending `ICUSTAY_ID` priority |
| | Random Forest | `0.017658340327200716` | 202 | 2 | 2 | Both selected into quota |
| **20.0 episodes / 100 pt-days** | Tabular GBDT (LightGBM) | `0.010536972856183402` | 623 | 2636 | 191 | Ascending `ICUSTAY_ID` priority |
| | Tabular GBDT (XGBoost) | `0.010525625922113648` | 812 | 5 | 2 | Ascending `ICUSTAY_ID` priority |

*Note: For all other model and budget combinations, scores are strictly continuous with zero boundary ties (`strictly_above = K - 1`, `tied_exact = 1`, `selected_from_tied = 1`).*

---

## Table S4: Two-Axis Subgroup & Timestamp Uncertainty Matrix

*Opportunity Bounds Conditional on Fixed Reference Sepsis-3 Timestamps and Surveillance Coverage.*

| Cohort & Timestamp Source | Sepsis Onset Category | Subgroup Denominator ($N$) | Surveillance Covered Stays ($V=1$) | Definitely Eligible ($O^{\mathrm{def}}=1$) | Point-Assigned ($O^{\mathrm{point}}=1$) | Indeterminate ($O^{\mathrm{indet}}$) | Possibly Eligible ($O^{\mathrm{poss}}$) | Within-Subgroup Opportunity Bounds | Within-Covered Opportunity Bounds | Contribution to Overall Cohort Bound |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MetaVision Prospective-Replay** | Early Incident (<=24h) | 47 | 47 (100.0%) | 47 | 47 | 0 | 47 | [100.0%, 100.0%] | [100.0%, 100.0%] | [47, 47]/408 (11.5%) |
| *(Primary Benchmark: Suspicion Anchor $T_{\mathrm{susp}}$)* | Intermediate Incident (24–48h) | 156 | 104 (66.7%) | 103 | 103 | 1 | 104 | [66.0%, 66.7%] | [99.0%, 100.0%] | [103, 104]/408 (25.2–25.5%) |
| | Late Incident (>48h) | 205 | 0 (0.0%) | 0 | 0 | 0 | 0 | [0.0%, 0.0%] | N/A (No covered stays) | 0/408 (0.0%) |
| | **All Incident Sepsis-3 Cases** | **408** | **151 (37.0%)** | **150** | **150** | **1** | **151** | **[36.8%, 37.0%]** | **[99.3%, 100.0%]** | **[150, 151]/408 (36.8–37.0%)** |
| **MetaVision Sensitivity: Earliest Rx** | Early Incident (<=24h) | 47 | 47 (100.0%) | 27 | 27 | 16 | 43 | [57.4%, 91.5%] | [57.4%, 91.5%] | [27, 43]/408 (6.6–10.5%) |
| *(Pre-Exposure Sensitivity: 24-Class $T_{\mathrm{Rx,start}}$)* | Intermediate Incident (24–48h) | 156 | 104 (66.7%) | 41 | 41 | 27 | 68 | [26.3%, 43.6%] | [39.4%, 65.4%] | [41, 68]/408 (10.0–16.7%) |
| | Late Incident (>48h) | 205 | 0 (0.0%) | 0 | 0 | 0 | 0 | [0.0%, 0.0%] | N/A (No covered stays) | [0, 0]/408 (0.0%) |
| | **All Incident Sepsis-3 Cases** | **408** | **151 (37.0%)** | **68** | **68** | **43** | **111** | **[16.7%, 27.2%]** | **[45.0%, 73.5%]** | **[68, 111]/408 (16.7–27.2%)** |
| **MIMIC-III Broad Incident Sepsis** | Early Incident (<=24h) | 2,641 | 102 (3.9%) | 50 | 50 | 42 | 92 | [1.89%, 3.48%] | [49.02%, 90.20%] | [50, 92]/3,581 (1.40–2.57%) |
| *(Date-Level 24-Class Proxy: $T_{\mathrm{Rx,start}}$)* | Intermediate Incident (24–48h) | 361 | 235 (65.1%) | 103 | 103 | 57 | 160 | [28.53%, 44.32%] | [43.83%, 68.09%] | [103, 160]/3,581 (2.88–4.47%) |
| | Late Incident (>48h) | 579 | 0 (0.0%) | 0 | 0 | 0 | 0 | [0.00%, 0.00%] | N/A (No covered stays) | [0, 0]/3,581 (0.00–0.00%) |
| | **All Incident Sepsis-3 Cases** | **3,581** | **337 (9.4%)** | **153** | **153** | **99** | **252** | **[4.27%, 7.04%]** | **[45.40%, 74.78%]** | **[153, 252]/3,581 (4.27–7.04%)** |
| **MIMIC-IV v3.1 Incident Sepsis** | Early Incident (<=24h) | 1,236 | 34 (2.8%) | 20 | 20 | 0 | 20 | [1.62%, 1.62%] | [58.82%, 58.82%] | [20, 20]/1,596 (1.25–1.25%) |
| *(eMAR Confirmed: 1,111/1,596 = 69.6% + Fallback)* | Intermediate Incident (24–48h) | 164 | 86 (52.4%) | 44 | 44 | 1 | 45 | [26.83%, 27.44%] | [51.16%, 52.33%] | [44, 45]/1,596 (2.76–2.82%) |
| | Late Incident (>48h) | 196 | 0 (0.0%) | 0 | 0 | 0 | 0 | [0.00%, 0.00%] | N/A (No covered stays) | [0, 0]/1,596 (0.00–0.00%) |
| | **All Incident Sepsis-3 Cases** | **1,596** | **120 (7.5%)** | **64** | **64** | **1** | **65** | **[4.01%, 4.07%]** | **[53.33%, 54.17%]** | **[64, 65]/1,596 (4.01–4.07%)** |

---

## Appendix 1: Complete TRIPOD+AI Reporting Checklist Crosswalk

*Structured according to the official 27-item TRIPOD+AI Statement (Collins et al., BMJ 2024;385:e078378), with specific operational sepsis surveillance extensions detailed in the final column.*

| Item # | Official TRIPOD+AI Topic | Standard Recommendation | Manuscript & Supplement Section | Operational Sepsis Early-Warning Extension |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Title** | Identify the study as developing, validating, or evaluating a prediction model, target population, and outcome. | Title Page (Main text & Supplement) | Explicitly specifies operational constraints: *Surveillance Coverage, Treatment Precedence, and Workload Constraints*. |
| **2** | **Abstract** | Provide a structured summary of objectives, study design, setting, participants, sample size, predictors, outcome, statistical analysis, results, and conclusions. | Abstract (Main text, 322 words, 4 headings: Background, Methods, Results, Conclusions) | Reports episode PPV, reciprocal NNE workload, and population opportunity cascade ($S \to V \to O \to D$). |
| **3a** | **Background** | Explain clinical context, rationale for early-warning evaluation, and existing model limitations. | Section 1 (Background) | Identifies the gap between retrospective AUROC and deployable bedside alert burden / treatment precedence. |
| **3b** | **Objectives** | Specify primary research questions, hypotheses, and intended clinical application. | Section 1.4 (Background) | Fourfold operational evaluation objectives formally itemized. |
| **4a** | **Source of data** | Describe study design, healthcare setting, electronic health record databases, and data collection dates. | Section 2.1 & Section S1.1 | Retrospective replay across versioned BIDMC repository: MIMIC-III v1.4 (CareVue development and MetaVision evaluation). |
| **4b** | **Key dates** | Specify dates of cohort entry, surveillance intervals, and follow-up duration. | Section 2.1, Section 2.2, Section S1.1, S1.2 | Evaluates second-day ICU surveillance (hours 19–30); development in CareVue era (2001–2008), testing in MetaVision (2008–2012). |
| **5a** | **Eligibility criteria** | Detail inclusion and exclusion criteria for study participants. | Section 2.1, Section S1.1, Table S1A | Adult first ICU admissions ($\ge 18$ years), total ICU $\text{LOS} \ge 4\text{h}$, excluding CSRU admissions (\texttt{EXCLUDED\_CARE\_UNITS = \{'CSRU'\}}); evaluated across 12 hourly surveillance decision bins; prevalent sepsis on arrival ($T_{\text{S3}} \le 19\text{h}$) excluded. |
| **5b** | **Treatment received** | Describe clinical treatments administered and their relation to prediction windows. | Section 2.5, Section S1.5, Table S4 | Systemic 24-class antimicrobials tracked via prescription orders (`prescriptions`) and MIMIC-IV eMAR (`hosp/emar`); $\mathcal{R}_0/\mathcal{R}_2$ censor on $T_{\mathrm{susp}}$, while restored $\mathcal{R}_0^{\mathrm{Rx}}$ censors uniformly on $T_{\mathrm{Rx,antimicrobial}}$. |
| **6a** | **Outcome definition** | Unambiguously define target outcome, diagnostic criteria, and reference standards. | Section 2.3, Section S1.5 | Consensus Sepsis-3 operational adaptation: acute $\Delta\text{SOFA} \ge 2$ over $[T_{\text{susp}}-24\text{h}, T_{\text{susp}}+12\text{h}]$ relative to suspected infection. |
| **6b** | **Outcome timing** | Specify exact timing and operational clock assigned to outcome onset. | Section 2.3, Section S1.5, Figure 1 | Earliest hour of SOFA increase $T_{\text{S3}}$; contrasted with infection suspicion anchor $T_{\mathrm{susp}}$ (operational search-window lead $G = T_{\mathrm{susp}} - T_{\text{S3}} = +24.2\text{h}$ median; $T_{\text{S3}} - T_{\mathrm{susp}} = -24.2\text{h}$). |
| **7a** | **Predictors** | Define all candidate predictors, clinical categories, units, and physiological validity filters. | Section 2.8, Section S1.3 (Feature Dictionary Table) | 21 variables (6 vital signs, 2 oxygenation, 13 laboratory biomarkers) mapped across CareVue and MetaVision itemids. |
| **7b** | **Predictor timing** | Define observation lookback windows, measurement latency, and blinding to outcome. | Section 2.2, Section 2.8, Section S1.3, S1.4 | Causal right-open $[t-20\text{h}, t)$ window; 1.0-hour laboratory turnaround buffer; maximum forward-fills: 4h vitals, 24h labs. |
| **8** | **Sample size** | Report sample size, number of events, and effective degrees of freedom. | Section 2.1, Table 1, Table S1A, Table S1B | 8,254 test stays, 97,700 windows, 408 consensus Sepsis-3 stays, 678 horizon-positive observations ($\pi = 0.694\%$). |
| **9** | **Missing data** | Detail missing data proportions, forward-filling rules, and explicit missingness indicators. | Section S1.3, Section S1.4 | Dynamic forward-fill limits; 21 explicit observation mask channels incorporated into 42-channel tensor and 126-summary vector. |
| **10a** | **Model development** | Describe model architectures, mathematical loss formulations, and optimization algorithms. | Section 2.8, Section S1.4 | BiMamba SSM (selective state space), Mask-Aware Transformers, GBDTs (XGBoost, LightGBM), Random Forest, L2-Logistic Regression, Stacking Ensemble. |
| **10b** | **Model specification** | Specify detailed model architectures, layer dimensions, and serialized input formats. | Section S1.4 (Per-Model Table) | BiMamba SSM: $(N, 20, 42)$; Transformers: $(N, 20, 42)$ and $(N, 20, 21)$; Tabular: $(N, 126)$; Stacking: $(N, 7)$. |
| **10c** | **Validation method** | Specify validation design, resampling protocols, and performance metrics. | Section 2.8, Section S1.6, Table S2 | Patient-clustered paired bootstrap ($B=1,000$); AUROC, AUPRC, episode PPV, NNE, and timely detection yield. |
| **10d** | **Calibration** | Describe post-processing probability calibration procedures and distinguish methods. | Section 2.8, Section S1.4, Table S2 | Disambiguates 1-parameter temperature scaling $\sigma(z/T)$ vs. 2-parameter Platt scaling $\sigma(az+b)$ fitted on validation split. |
| **11** | **Decision thresholds** | Specify operational threshold selection policies and alert budgets. | Section 2.6, Section 2.7, Section S1.6, Table 3, Table S3A | Prespecified alert budgets (5, 10, 20 episodes / 100 pt-days) under 12-hour refractory suppression rule. |
| **12** | **Cohort differences** | Compare development and evaluation data distributions and EHR source system eras. | Section S1.2, Table 4, Table S4 | CareVue (2001–2008) development vs. MetaVision (2008–2012) test within BIDMC. |
| **13a** | **Participant flow** | Provide detailed cohort derivation flow diagram and stage-wise accounting. | Figure 1, Figure 3, Table 1, Table S1A | Stage-wise population cascade: $S=408 \to V=151 \to O^{\mathrm{susp}}=150$ ($O^{\mathrm{Rx}}=68$ definite) $\to D=0\text{--}15$ detected patients across budgets (4–7 at 10 episodes/100 pt-days). |
| **13b** | **Demographics** | Summarize patient baseline characteristics and surveillance volume. | Section 2.1, Table 1, Table S1B | 4,070.8 surveillance patient-days across 8,254 unique adult ICU stays; complete baseline patient demographics, care unit distributions, and comorbidity scores detailed in Table S1B. |
| **14** | **Model parameters** | Report final hyperparameters, state dimensions, and ensemble weights. | Section S1.4 | BiMamba: $d_{\text{state}}=16, d_{\text{model}}=64, E=2, lr=5\times 10^{-4}$; Stacking: L2 logistic meta-learner. |
| **15** | **Discrimination** | Report discrimination metrics with 95% confidence intervals across risk sets. | Section 3.3, Table 2, Table S2, Table S2B | BiMamba SSM AUROC: 0.6326 (canonical), 0.6433 ($\mathcal{R}_0$), 0.6158 ($\mathcal{R}_0^{\mathrm{Rx}}$, vs. RF 0.6308). |
| **16** | **Clinical utility** | Evaluate operational trade-offs, alert burden, and Number Needed to Evaluate (NNE). | Section 3.4, Table 3, Table S3A | NNE ranges from 34.0 to 116.3 across architectures; episode PPV ranges from 0.86% to 2.94%. |
| **17** | **Limitations** | Discuss study limitations, EHR proxy constraints, and retrospective boundaries. | Section 4.5 (Discussion) | Single-center origin, lack of clinician diagnostic rationale, and retrospective alert simulation under fixed surveillance hours. |
| **18** | **Interpretation** | Provide non-causal operational interpretation grounded in empirical findings. | Section 4.1, 4.2 (Discussion) | Emphasizes that high pre-suspicion opportunity ($99.3\%$ under $T_{\mathrm{susp}}$) contrasts with 45.0% definite pre-antimicrobial eligibility ($68/151$) under $T_{\mathrm{Rx,start}}$, and alert budgets bound bedside sensitivity. |
| **19** | **Generalizability** | Discuss model transportability across EHR eras and clinical settings. | Section 4.3 (Discussion) | Cross-system stability from CareVue to MetaVision under standardized feature harmonization; validation in MIMIC-IV. |
| **20** | **Information accessibility** | Provide full access to detailed protocols, data schemas, and supplementary tables. | Supplementary Material (Sections S1.1–S1.9, Tables S1A–S5, Appendices 1–2) | Complete 9-subsection supplementary package with executable code references, calibration metrics, and boundary tie audits. |
| **21** | **Funding** | Disclose all sources of funding and institutional support. | Declarations | No external grant or commercial funding received. |
| **22** | **Conflicts of interest** | Disclose financial and non-financial competing interests. | Declarations | Authors declare no competing interests. |
| **23** | **Ethics approval** | Document Institutional Review Board approval and data use agreements. | Declarations | Approved by BIDMC and MIT IRBs under PhysioNet Credentialed Data Use Agreement; informed consent waived. |
| **24** | **Data sharing** | Detail public repository access, credentialing, and database versioning. | Section 2.1, Declarations | PhysioNet credentialed access: MIMIC-III (v1.4) and MIMIC-IV (v3.1). |
| **25** | **Code availability** | Provide repository links, frozen release manifests, and container environments. | Declarations, Appendix 2 | GitHub: `https://github.com/AlieShayan/Sepsis-Onset-Timing-Paradox`, Release Manifest `2.0.0-reproducibility-audit`. |
| **26** | **AI disclosure** | Disclose the use of artificial intelligence and large language models. | Declarations | English language editing, stylistic refinement, and typesetting assistance via Perplexity AI, Anthropic Claude, and Google Gemini interfaces. |
| **27** | **Author contributions** | Detail individual author roles, responsibilities, and guarantor status. | Title Page & Declarations | AS: study design, pipeline execution, statistical evaluation; SA: conceptualization, methodology supervision, critical review. |

---

## Appendix 2: Computing Environment & Reproducibility Statement

- **Operating System:** Linux (x86_64 architecture, Ubuntu/Debian compatible kernel)
- **Python Version:** `3.10.19` (Conda environment)
- **Deep Learning Frameworks:** PyTorch `2.1.2+cu121`, Mamba-ssm `1.2.0`, TensorFlow `2.14.0`
- **Machine Learning & Statistical Libraries:** LightGBM `3.3.5`, XGBoost `1.7.6`, Scikit-learn `1.2.2`, SciPy `1.10.1`, Pandas `1.5.3`, NumPy `1.26.4`
- **Visualization:** Matplotlib `3.7.1` / `3.10.1`, Seaborn `0.12.2`
- **Current Release Manifest:** `2.0.0-reproducibility-audit` archived at `reports/manifest/release_manifest.json` (prior baseline tag `v1.0.1-freeze`)
- **Automated Invariance Verification Artifacts:** `reports/manifest/time_truncation_invariance_audit.json` and `time_truncation_invariance_audit.md` (PASS: no feature discrepancies detected across 50 stays, 12 decision hours, 547 unique patient-decision pairs, and 1,641 equality comparisons).
- **Code & Model Availability:** Complete analysis scripts, preprocessing pipelines, and evaluation harnesses are archived at GitHub: `https://github.com/AlieShayan/Sepsis-Onset-Timing-Paradox`.

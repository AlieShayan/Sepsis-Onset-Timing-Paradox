Dr Piero Lo Monaco
Editor-in-Chief
BMC Medical Informatics and Decision Making
BioMed Central, Springer Nature

28 November 2026

Dear Dr Lo Monaco and Editorial Board Members,

We are delighted to submit our original research manuscript entitled “When Does Sepsis Prediction Precede Treatment? Retrospective Onset Mechanics, EHR Timelines, and Bedside Alert Workload in ICU Benchmarks” as a Research Article to *BMC Medical Informatics and Decision Making*.

Despite extensive literature reporting retrospective sepsis prediction models with AUROCs exceeding 0.80–0.88, real-world clinical implementation remains severely hindered by alert fatigue, low provider trust, and persistent uncertainty regarding whether machine-learning models provide timely warnings before clinical intervention occurs. Recent landmark investigations have reached contradictory conclusions: while Kamran et al. (*NEJM AI*) reported catastrophic performance collapses when excluding post-treatment decision periods, Dutta et al. (*JAMA Network Open*) demonstrated stable discriminative ranking across alternative intervention definitions, yet observed low prospective alert utility under realistic bedside workflows. To date, clinical informatics lacks an auditable, transparent benchmark framework that disentangles retrospective onset definitions, EHR timestamp granularity, and operational alert workload constraints.

This study resolves these methodological controversies by conducting an end-to-end operational prospective-replay audit. We evaluate models across historical EHR eras in MIMIC-III (CareVue development, N = 12,964 stays; MetaVision prospective replay, N = 8,254 stays, 97,700 hourly surveillance windows) and replicate the 24-hour lookback floor boundary clustering analysis in modern MIMIC-IV v3.1 (N = 1,596 incident sepsis cases; 69.61% verified via barcode electronic medication administration records [eMAR] with explicitly tracked fallbacks to prescriptions [21.93%] and suspicion anchors [8.46%]). We benchmark eight heterogeneous architectures spanning state-space models (BiMamba SSM), Mask-Aware Clinical Transformers, Gradient-Boosted Decision Trees (LightGBM, XGBoost), Random Forests, Logistic Regression, and Multi-Model Stacking Ensembles.

Formalizing an operational evaluation cascade (S -> V -> O -> D: sepsis, coverage, opportunity, and detection), our primary findings include:

1. **Retrospective Lookback Flooring Creates Artificial Lead Time:** We demonstrate analytically and verify empirically that in MIMIC-III, the apparent 99.3% pre-suspicion opportunity window is largely driven by a 24-hour retrospective lookback boundary applied to first-bin assigned cases (66.2% of surveillance-covered stays; 67.2% of all incident cases). We confirm that this boundary artifact persists in modern MIMIC-IV v3.1, where 22.24% (355/1,596) of incident sepsis episodes similarly cluster within one hour of the 24-hour lookback floor ([23, 25]h).

2. **Coarse-Grained EHR Timestamps and Care-Process Confounding Expose Hidden Vulnerability:** When early-warning opportunity is evaluated against filtered 24-class systemic antimicrobial prescriptions binned at calendar-day resolution (midnight truncation), definite pre-treatment eligibility drops from 150/151 under suspicion anchors to 68/151 (45.0%; cohort bounds [68, 111]/408 = [16.7%, 27.2%], 43 indeterminate) in MetaVision and [64, 65]/1,596 ([4.01%, 4.07%]) in MIMIC-IV. Moreover, evaluating uniform pre-antimicrobial discrimination across the restored risk set ($\mathcal{R}_0^{\mathrm{Rx}}$: 4,548 active stays, 68 covered sepsis stays, 279 positive windows) eliminates the discriminative advantage of deep sequential models over Random Forest (BiMamba SSM AUROC 0.6158, Mask-Aware Transformer 0.5574 vs. Random Forest 0.6308).

3. **Realistic Bedside Workload Caps Severely Bound Detection Sensitivity:** Under an operational alert workload ceiling of 10 alert episodes per 100 patient-days with explicit chronological hourly 12-hour refractory alert suppression, bedside detection sensitivity across the full population is capped at only 1.72% (7/408 detected patients for BiMamba SSM and LightGBM, covered sensitivity 4.64% [7/151], episode PPV 1.72% [7/407], NNE: 58.1), while pre-treated controls consume 52.3% to 59.7% of all alerts across architectures. Furthermore, theoretical simulation of the alert frontier demonstrates that even an idealized classifier with AUROC 0.85 under ICU hourly prevalence (0.694%) achieves at most 10.81% sensitivity and 18.00% PPV under bedside workload constraints (82.00% false alerts), proving that high AUROC cannot overcome extreme class imbalance under realistic clinician workload limits.

*BMC Medical Informatics and Decision Making* is the ideal venue for this work, given its leading international focus on clinical decision support, evaluation of alarm fatigue, and translational informatics in critical care. This study provides a reproducible, TRIPOD+AI-compliant framework that equips intensivists, informaticians, and healthcare AI developers to assess whether retrospective benchmark performance translates into safe, actionable bedside utility.

**Declarations and Statements:**
- **Originality:** This manuscript represents original work that has not been published previously and is not under consideration for publication elsewhere.
- **Authorship:** All listed authors have substantially contributed to the work, reviewed and approved the manuscript, and agreed to its submission.
- **Competing Interests:** The authors declare that they have no financial or non-financial competing interests.
- **Ethics Approval and Data Access:** Human data were obtained from the PhysioNet repository (MIMIC-III v1.4 and MIMIC-IV v3.1) under Credentialed Data Use Agreements. Both databases were approved by the Institutional Review Boards of Beth Israel Deaconess Medical Center and MIT; informed consent was waived as all data are de-identified in compliance with HIPAA.
- **Reproducibility and Code Availability:** The entire codebase, feature extraction queries, statistical bootstrap routines, and figure/table serialization scripts are publicly available under the MIT license at: https://github.com/AlieShayan/Sepsis-Onset-Timing-Paradox (Release manifest `2.0.0-reproducibility-audit`, tag `v2.0.0-reproducibility-audit`).
- **AI and Language Model Disclosure:** Pre-submission language polishing and formatting checks were assisted by large language model interfaces strictly for English language editing and stylistic refinement, with all scientific analyses, data integrity, and written content fully reviewed, verified, and guaranteed by the authors.
- **Article Processing Charge (APC) Waiver Request:** Both authors are affiliated with Shiraz University, an academic institution located in Iran. Due to international banking sanctions, researchers in Iran have no access to international financial payment systems (e.g., SWIFT, Visa, Mastercard) to transfer publication charges abroad. Furthermore, this study was conducted without external grant support or commercial funding. In accordance with Springer Nature / BioMed Central open access equity policies and discretionary financial hardship waivers, we respectfully request a 100% Article Processing Charge waiver for this manuscript upon acceptance.

**Suggested Reviewers:**
1. **Matthew M. Churpek, MD, MPH, PhD** — Department of Medicine, University of Wisconsin-Madison. Expert in sepsis early warning systems, clinical informatics, and alarm fatigue. Email: `mchurpek@medicine.wisc.edu`
2. **Leo Anthony Celi, MD, MS, MPH** — MIT Laboratory for Computational Physiology. Expert in MIMIC critical care databases, machine learning in intensive care, and reproducible evaluation. Email: `lceli@mit.edu`
3. **Matthieu Komorowski, MD, PhD** — Department of Surgery and Cancer, Imperial College London. Expert in artificial intelligence in critical care, decision support in sepsis, and clinical translation. Email: `m.komorowski@imperial.ac.uk`

Thank you for your consideration of our work.

Sincerely,

Somayeh Afrasiabi, Ph.D. (Corresponding Author)  
Assistant Professor  
Department of Computer Science and Engineering & IT  
School of Electrical and Computer Engineering  
Shiraz University, Shiraz, Iran  
Email: afrasiabi@shirazu.ac.ir  

Alireza Shayan, B.Sc. & M.Sc. Candidate (First Author)  
Department of Computer Science and Engineering & IT  
School of Electrical and Computer Engineering  
Shiraz University, Shiraz, Iran  
Email: Ali404@hafez.shirazu.ac.ir / alirshayan@gmail.com

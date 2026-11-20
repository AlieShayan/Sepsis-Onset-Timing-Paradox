Author:
Dr Piero Lo Monaco (Editor in Chief)
Journal:
BMC Medical Informatics and Decision Making (Springer Nature)
Date:

20th November 2026

Dear Dr Lo Monaco, and Editorial Board Members

We would be pleased to submit this original article titled “When Does Sepsis Prediction Precede Treatment? Retrospective Onset Mechanics, EHR Timelines, and Bedside Alert Workload in ICU Benchmarks” for consideration as a Research Article in BMC Medical Informatics and Decision Making.

There is extensive literature in sepsis prediction models, achieving AUROCs above 0.80-0.88. However, in practice, significant issues prevent successful clinical deployment, including alert fatigue, poor trust and uncertainty around whether the machine learning predictions occur early enough to be beneficial. Recent studies on this topic have produced conflicting results. While one study found significant performance degradation when post-decision periods were removed (Kamran et al., NEJM AI), another study showed consistent discrimination performance between different definitions of intervention, but little utility in true prospective settings (Dutta et al., JAMA Network Open). The field of clinical informatics currently lacks a clear, verifiable benchmark system which accounts for differences in definitions of sepsis onset, EHR temporal resolution and alert workload.

We resolve the discrepancies in this area by performing an end-to-end prospective replay benchmark. We benchmark models using historical time series in MIMIC-III data (CareVue model development, N=12,964; MetaVision prospective replay, N=8,254, 97,700 1-hr intervals). We also perform the 24-hr cut-off binning analysis in modern MIMIC-IV (N=1,596 cases of incident sepsis, recorded at sub-minute resolution in medication administration records [eMAR]). We benchmark eight varied model types, including state space models (BiMamba SSM), Mask-Aware Clinical Transformers, Gradient Boosted Decision Trees (LightGBM, XGBoost), Random Forests and Multi-Model Ensemble models.

We structure the investigation as an audit of performance according to sepsis onset (S), coverage during surveillance (V), pre-treatment opportunity (O) and detection at point-of-care (D) (S→V→O→D). Key findings include:

A 24-hr look-back cut-off artificially creates lead-time in sepsis prediction. We demonstrate analytically and verify empirically that in MIMIC-III, the large proportion (99.3%) of patients with pre-suspicion opportunity is largely driven by application of a 24-hr SQL cut-off on first bin assignment of incident sepsis. This occurs in 66.2% of cases covered during surveillance, and 67.2% of all incident cases. We confirm this effect still occurs in modern MIMIC-IV, with 22.24% of incident sepsis cases occurring at the 24-hr cut-off.

Coarse-grained EHR timestamps cause loss of early warning opportunities. If early warning is performed based on prescriptions binned at daily level (with data truncated at midnight), then all definite pre-treatment observations in the 151 surveillance-covered sepsis cases are completely lost (0/151). Thus, early warning performance is extremely vulnerable to artefacts in the EHR administrative timestamps.

Realistic alert workload limits drastically limit sensitivity. With a realistic alert workload limit of 10 alerts per 100 patient days, with 12-hr period of alert desensitisation, detection sensitivity is limited to very low levels in the overall population (1.72%, 7/408 detected cases, NNE: 58.1). Hypothetically simulating the alert boundary shows that even an ideal classifier with AUROC 0.85, when considering ICU hourly prevalence (0.694%), can achieve a maximum sensitivity of 10.81% and PPV of 18.00% under realistic bedside alert budget constraints (over 82% of alerts are false positives). Therefore, despite high AUROC values, severe class imbalance due to operational constraints on clinicians' alert workload means sensitivity cannot be increased beyond a certain level.

As BMC Medical Informatics and Decision Making focuses on decision support systems, alarm fatigue and translation of clinical informatics in critical care settings, this work is highly appropriate for publication in this journal. This work provides a repeatable benchmarking system compliant with TRIPOD+AI guidelines, allowing intensivists, informaticists and health care AI developers to determine whether high performance in retrospective benchmarks translates to safe and useful performance at the point of care.

Statements:
Originality: This manuscript contains original research and has not been submitted for publication elsewhere.
Authorship: All authors have contributed significantly to this work. They have reviewed and approved the manuscript.
Competing Interests: None declared.
Ethics Statement and Data Access: Data from human participants was obtained from PhysioNet. Both MIMIC-III (v1.4) and MIMIC-IV (v2.2) were accessed via Credentialed Data Use Agreements. Both databases have been approved by IRB (Beth Israel Deaconess Medical Centre and MIT). As data was fully de-identified in compliance with HIPAA, informed consent was waived.
Reproducibility and Code: Complete code, feature extraction queries, bootstrapping methods and figure/table rendering code is publicly available on GitHub, under MIT license: https://github.com/AlieShayan/Sepsis-Onset-Timing-Paradox (Tag v1.0.1-freeze).
AI/Language Model: Large language models were used to improve language, formatting, and pre-review of the article. Scientific analysis, data integrity, and content has been fully reviewed, verified and guaranteed by authors.
Waiver Request (APC): Both authors are affiliated to Shiraz University in Iran. Due to international Banking sanctions, researchers in Iran have no access to international banking services (SWIFT, Visa, Mastercard) to pay for international publication fees. Additionally, this work was not supported by external grants/funding. Therefore, as part of equitable policies in open access publishing by Springer Nature/BioMed Central, we kindly ask to waive the APC by 100% on acceptance of this manuscript.
Reviewer Suggestions:

Dr Samaneh Kouchaki (PhD) – Centre for Vision, Speech and Signal Processing (CVSSP), School of Computer Science and Electronic Engineering, University of Surrey, Guildford, UK. Machine Learning and Deep Learning expert; Early sepsis detection; Clinical decision support systems. Email: samaneh.kouchaki@surrey.ac.uk.
Prof Farid Zand (MD) – Anesthesiology and Critical Care Research Center, Shiraz University of Medical Sciences, Shiraz, Iran. Critical care Medicine; Sepsis management; Organ dysfunction; Intensive care outcomes. Email: zandf@sums.ac.ir.

Thank you for considering this work.
Kind regards,

Somayeh Afrasiabi, Ph.D. (Corresponding Author)
Assistant Professor
Dept. of Computer Science and Engineering and IT
School of Electrical and Computer Engineering
Shiraz University, Shiraz, Iran.
Email: afrasiabi@shirazu.ac.ir

Alireza Shayan, B.Sc. & M.Sc. Candidate (First Author)
Dept. of Computer Science and Engineering and IT
School of Electrical and Computer Engineering
Shiraz University, Shiraz, Iran.
Email: Ali404@hafez.shirazu.ac.ir / alirshayan@gmail.com

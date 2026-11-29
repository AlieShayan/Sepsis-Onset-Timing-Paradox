# Analytical Release Manifest and Reproducibility Checksums

- **Manifest Version:** `2.0.0-reproducibility-audit`
- **Timestamp:** `2026-11-28T13:59:12.922712+00:00`
- **Git Commit:** `cb3549b`
- **Environment:** Python 3.10.19 | NumPy 1.26.4 | Pandas 1.5.3

## 1. Tie-Aware First-Alert Predicate Verification
- **Status:** PASSED: Full equivalence established between boundary selection and first-alert timestamps.
- **Target K=814 Selected:** 814
- **True Sepsis Detections:** 10
- **Pretreatment Verified:** 100.0%
- **2-Hour Lead Time Verified:** 100.0%

## 2. Boundary Ties Audit (Full IEEE 754 Float64 Precision)
| Prespecified Budget | Model | Full-Precision Cutoff Score | Strictly Above | Tied at Boundary | Selected from Tied |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 5.0 episodes / 100 pt-days | Multi-Model Stacking Ensemble | `0.014490108370127998` | 203 | 2 | 1 |
| 20.0 episodes / 100 pt-days | Tabular GBDT (LightGBM) | `0.010536972856183402` | 623 | 2636 | 191 |
| 20.0 episodes / 100 pt-days | Tabular GBDT (XGBoost) | `0.010525625922113648` | 812 | 5 | 2 |
| 5.0 episodes / 100 pt-days | Random Forest | `0.017658340327200716` | 202 | 2 | 2 |

## 3. Cryptographic File Checksums (SHA256)
| Relative File Path | SHA256 Checksum | Size (Bytes) |
| :--- | :--- | :---: |
| `reports/predictions/canonical_test_predictions_harmonized.parquet` | `271fb8038ddf15eede658b0b2ec6160bf2408b4f56d9e5814e13386b0936ba38` | 7,861,720 |
| `reports/tables/Table1_Cohort_Progression_Ledger.csv` | `3f66c939c3fcfb104c8ffdbabb857612766f97a2afbeb13eb1c353129c604827` | 4,416 |
| `reports/tables/Table2_Pretreatment_Sepsis_Benchmark_CI.csv` | `4c2b765a09a33eff7ba955ae1852df1ae54ec38adb11465d5dce00b04dc44701` | 2,058 |
| `reports/tables/Table2B_PreAntimicrobial_R0_Rx_Benchmark_CI.csv` | `3dba1a7665ba8d88861b1abe833ece765d64e46b65421b2695cecb054f1e8e55` | 1,245 |
| `reports/tables/Table3_Alert_Budget_Refractory_Workload.csv` | `20fa591c271622e67a87982159e9f17a7f6c49f30d77c782abf84bab21270a7f` | 4,337 |
| `reports/tables/Table4_Two_Axis_Subgroup_Uncertainty_Matrix.csv` | `da5469bdc9039100c12df3cc44d7fe20fe18e12cd35b0084b2e0c7607241ece2` | 3,374 |
| `reports/tables/TableS1D_Cross_Database_Lookback_Floor_Summary.csv` | `6953ff8b421f7fca0d0fa6563c624ee8e0c8d176c7662986243c5e2b37cf638c` | 603 |
| `reports/tables/TableS5_Theoretical_Alert_Frontier_Simulation.csv` | `535d6493d0b820df1dfcb1b7291f35075ce25dbac96130fb11258c736a1ed0e0` | 324 |
| `reports/figures/Figure1_Clocks_and_Opportunity_Waterfall.pdf` | `2a166ffef4255744690bc7c819b4db8dd4365f0ad8413d63cb484fc3ee83b16f` | 39,025 |
| `reports/figures/Figure1_Clocks_and_Opportunity_Waterfall.png` | `7e9f08b8c1dfa8bc5bc4a460db8d90cfd440fb70004b431808ba3bc3d1dfd142` | 413,934 |
| `reports/figures/Figure2_Operational_Alert_Budget_Frontier.pdf` | `4e2c449c667119439fc49d85dab6439404b1803d0ca248b04e04db381596d932` | 26,785 |
| `reports/figures/Figure2_Operational_Alert_Budget_Frontier.png` | `e9be71eb6f75f398f155bec0285d3abd4bbc509777df8926d00c2b7929967335` | 438,128 |
| `reports/figures/Figure3_Three_Stage_Decomposition.pdf` | `d944fa1fa4d616c04e7ae7936a28d4084228ace5bda990c4024f62ce2ae7ca3e` | 28,423 |
| `reports/figures/Figure3_Three_Stage_Decomposition.png` | `78e82252b76cf789e0c16e1f5ebc36f1b769e5d6e9ffba22149ab1b525f96bbe` | 205,960 |
| `src/data/antimicrobial_dictionary.py` | `43eb0fbb2b50ac740f5083c14a060116cb7097f5ecc2ee02e93ff4d5050cfd71` | 5,766 |
| `src/data/prediction_loader.py` | `60986df6372712b728f8057494fd0cde04327eea2f701d0983d7dd36b99965f4` | 1,691 |
| `scripts/extract_tri_onset_labels.py` | `e976d11e75202a9b84d119eabd6f5cce4cb73e2df9df0b786cf631b32bdc61b8` | 24,771 |
| `scripts/reconcile_harmonized_antimicrobial_clocks.py` | `738941ea28e69983ceebc1c3af108111e08f81f0ad247051bba9a1bf655064c6` | 9,817 |
| `scripts/metrics/generate_table1_cohort_progression_ledger.py` | `c734668dde7c0831563fc83bcd8443058f37d4e51ef965ac4fff4ea1b3972032` | 16,149 |
| `scripts/metrics/compute_pretreatment_sepsis_benchmark.py` | `3cf593bfa781ca4ba9b59fee1398ade9458b5a4de03adca07e6b8e53d8c6116a` | 12,481 |
| `scripts/metrics/compute_alert_budget_and_refractory.py` | `069b2493731a1c266da29507a1dc485b04671c340eefe2f9ee1d16b81a896101` | 13,835 |
| `scripts/metrics/compute_interval_censored_bounds.py` | `5fe903cd5b7fed3d07df7b86ea4fbea38eeb6b1780f0d6540559e1eca3cbcb38` | 11,388 |
| `scripts/metrics/generate_cross_database_lookback_table.py` | `b28a7f1983268d2af154aece51c56b8af1bdb1097d8584f1a5df1c55d9c6bcc0` | 4,394 |
| `scripts/figures/generate_jamia_figures.py` | `e100379a4d9289e83d11e8ada8d46f09fe3832151ffa2d80b10dd4ff99d4ca16` | 25,439 |
| `manuscript_bmc_format.tex` | `bac50220ff7f23ec5ea366e76a352602aa56dae63b2c6d8dac5a1f8d999e5426` | 105,206 |
| `Additional_file_1_Supplementary_Material.tex` | `f70eb6d9eeef661654d0259c72e4f4131886ee79512b5b9f0b2d29b08ebd0c44` | 128,035 |
| `manuscript/supplementary_material.md` | `652b02a707727adfa83f3cc2e786b2ed709c018645bd9d944047b60edbccd9ed` | 94,634 |

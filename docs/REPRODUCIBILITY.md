# Reproduction and validation procedure

## Scientific release and source integrity

The original scientific release snapshot is commit `19aa736c62f36f259c611eb9cc5a841c48dc7ac7`. Scientific source was selected from CS-ML commit `c4df022497f6b4a3438dd8372335df58178cfe89`; unchanged scientific modules were verified by Git blob identity. Field comparison used checkout `e3bc30027b6bbcb331a08cc620c397e183ae3106`. The documentation-only consolidation preserves the scientific implementation, scripts, environment and reference results. Reference table provenance is recorded in ../reference_results/REFERENCE_MANIFEST.json. See FIELD_REPRODUCIBILITY_REPORT.md for completed results and limitations.

## Levels of verification

1. Source integrity: record the exact checkout commit; verify reference integrity and compare scientific file hashes against the original scientific snapshot.
2. Installation and execution: use a clean Python 3.10 environment, record interpreter, platform, CPU/GPU, package versions and logs. Test imports and shell syntax, then run scripts/run_synthetic_smoke.sh. No numerical manuscript comparison is implied by a synthetic pass.
3. Protocol consistency: use authorized original inputs, record their local hashes and metadata, inspect generated config.json, DATASET_MANIFEST.txt, PROTOCOL.txt and RUN_MANIFEST.txt where available. Check channels, well separation, counts, seeds, observation sets, noise, lambda selection and metric definitions.
4. Scientific reproduction: compare regenerated per-seed and aggregate values to the manuscript and authorized reference outputs; distinguish the ten-seed primary pair from three-seed studies. Set comparison tolerances before execution and report discrepancies. Timing is hardware-dependent. Check figures against the intended experiment and profile overlap rule.

The manuscript reports Python 3.10 and NumPy 1.26, pandas 2.3, Matplotlib 3.7, scikit-learn 1.6, PyTorch 2.6, PyWavelets 1.4. The requirements.txt remains a minimum-version list. requirements-release-cpu.txt captures all 33 installed distribution versions from the author-reported unchanged local replay environment. Use scripts/install_release_cpu.sh in a new checkout, then check_release_environment.py. See RELEASE_ENVIRONMENT.md; fresh-install validation passed (see RELEASE_ENVIRONMENT.md), and original historical wheel identities remain unknown.

## Execution order

Run the synthetic smoke first. Obtain and verify field inputs per DATA_REQUIREMENTS.md. Run the main driver and supplemental commands in EXPERIMENTS.md. For the primary cross-well figures, the regenerated bundle records hashes of its local summary files and configurations and of the dedicated depth profile. Historical five-channel runs must not be used as no-GR evidence. The plotter checks CLP means against its published reference values at an absolute tolerance of 5e-5; this check alone does not establish full equivalence.

Do not commit field inputs, prediction profiles, model checkpoints, or other restricted artifacts. Preserve run logs and input identities locally. Report what was actually executed and the commit used.


## Execution and verification commands

Use authorized inputs and a clean checkout. Keep input hashes, configuration, seed identities and outputs locally; never commit restricted data, weights or predictions. Check that output directories are empty before running producers. Use the installation procedure in RELEASE_ENVIRONMENT.md. The following technical checks require no field data:

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python -m pip check
python scripts/check_release.py --static-only --report outputs/validation/static.json
python scripts/check_release.py --report outputs/validation/technical.json
bash scripts/run_synthetic_smoke.sh
python scripts/compare_manuscript_results.py --self-test
python scripts/test_manuscript_adapters.py
python scripts/test_figure_measurement_evidence.py
```

The technical checks cover compilation, shell syntax, imports and selected CLI options; synthetic checks and independent fixtures do not establish field accuracy. With authorized F3 data, use the main driver (including the primary comparison, separate three-seed runs, ablations, controlled prior comparison and figure inputs):

```bash
bash scripts/run_reproduce_clp_csgm.sh
python scripts/clp_csgm_paper_assets.py
python scripts/clp_csgm_uncertainty_assets.py
python scripts/clp_csgm_diagnostic_assets.py
python scripts/normalize_manuscript_results.py --tables 04 05 06 07 08 09 10 12 --out-dir outputs/observed_main
python scripts/compare_manuscript_results.py --tables 04 05 06 07 08 09 10 12 --observed-dir outputs/observed_main --report outputs/validation/main_comparison.json
```

Follow the supplemental producer sequence in EXPERIMENTS.md before normalization. For the stress benchmark and supplementary comparison:

```bash
python scripts/f03_stress_benchmark_bundle.py --dry-run --bundle-root outputs/real_well_f03/stress_dry_run
python scripts/f03_stress_benchmark_bundle.py --bundle-root outputs/real_well_f03/stress_replay
python scripts/normalize_manuscript_results.py --tables 11 13 14 15 16 17 18 19 20 21 --source 21=outputs/real_well_f03/stress_replay/comparison_summary_by_scenario.csv --out-dir outputs/observed_supplement
python scripts/compare_manuscript_results.py --tables 11 13 14 15 16 17 18 19 20 21 --observed-dir outputs/observed_supplement --report outputs/validation/supplement_comparison.json
```

Laboratory porosity:

```bash
python scripts/audit_861_depth_indices.py --row-count 87
python scripts/run_r1m11_861_phi_lab.py --excel-path data/861_integrated_logs_enriched.xlsx
python scripts/aggregate_861_tables.py
python scripts/normalize_manuscript_results.py --tables 23 24 --out-dir outputs/observed_861
python scripts/compare_manuscript_results.py --tables 23 24 --observed-dir outputs/observed_861 --report outputs/validation/861_comparison.json
```

For Table 22 use scripts/auddys_smoke_direct_ub.py with the recovered configuration in EXPERIMENTS.md, both prior variants and explicitly verified CLI options. Normalize with `--tables 22 --source 22=<fresh-run>/tables/summary.csv --out-dir outputs/observed_lapa`, then compare with `--tables 22 --observed-dir outputs/observed_lapa`. The unique strict historical invocation remains unresolved. Reported authorized workbook SHA-256: 4c275a8dcf49042ea9db6f3abb76043a6b2ed622ae226391ffc1c56f7b7a4d7b (well 861), f82c3b6124ba8bb44878063d1a194c1d042b5cd0944d69a5bef66a293906c71f (Lapa).

For the main figure bundle use `bash scripts/run_regenerate_figure_inputs.sh` after the three canonical no-GR Ridge runs exist. Verify profile selection, overlap, coordinates and measurement noise. Do not infer pointwise parity from aggregate metrics. Keep comparison tolerances unchanged; preserve nonzero exit codes, report missing producers as NOT_RUN, and treat timing as informational. Shell launchers accept CLP_CROSS_TRAIN and CLP_CROSS_TEST; the main driver also accepts CLP_F03_POROSITY. Some legacy utilities require canonical local paths.

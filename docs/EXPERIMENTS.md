# Experiment map

All commands are run from the repository root after installing dependencies and supplying authorized data. This is an implementation map; see FIELD_REPRODUCIBILITY_REPORT.md for the completed local campaign and documented numerical agreement and limitations.

## Main results

| Evidence | Protocol | Producer / consumer |
| --- | --- | --- |
| Table 4; Appendix B.9 | Cross-well, ten paired seeds | run_r1m04_seed_panel.sh; clp_csgm_r1m04_seed_panel_assets.py |
| Figure 6 | Five methods, three seeds | run_reproduce_clp_csgm.sh; build_regenerated_figure_inputs.py; plot_r3m06_manuscript_figures.py |
| Figures 8 and 24 | Step 16, seed 7, rho 0.20 | run_regenerate_figure_inputs.sh |
| Tables 5–6, 12; B.2–B.3 | F03-4 GR-only | sir_cs_benchmark_real_well_direct_ub.py; clp_csgm_paper_assets.py; clp_csgm_uncertainty_assets.py |
| Tables 7–8 | Structural ablations, three seeds | main driver; clp_csgm_ablation_assets.py |
| Tables 9–10 | Controlled Ridge/MLP latent prior | main driver; clp_csgm_r1m06_controlled_assets.py |

Cross-well: L=64, steps 8/16/32, nominal rho=0.05/0.10/0.20, at least four observations per window, validation fraction 0.1 per development well (tail). Train/val/test window counts by step: 104/11/97, 52/6/49, 27/3/25. Reference measurement noise std=0.01. F03-4 porosity: L=64, step 1, ratios 0.20/0.30/0.40/0.50/0.60, depth-first split 0.60/0.20/0.20, reference measurement noise std=0.02. Three-seed experiments use 7,23,41; Table 4 also uses 13,29,31,37,43,47,53. The common refinement grid is 0.0001,0.0003,0.001,0.003,0.01,0.03,0.1 unless the experiment explicitly defines a different protocol.

```bash
bash scripts/run_reproduce_clp_csgm.sh
# Additional paper tables, EDA and seed-level uncertainty from local runs:
python scripts/clp_csgm_paper_assets.py
python scripts/clp_csgm_uncertainty_assets.py
```

The legacy three-seed cross-well paired tables and figures carry distinct filenames. They are not Table 4. The main figure script requires the regenerated local bundle and checks published CLP means; historical provenance mode is separate. See RESULT_DEPENDENCIES.md.

## Supplementary diagnostics and sensitivity

| Section | Entry point | Status / dependency |
| --- | --- | --- |
| B.1, Table 11 | python scripts/clp_csgm_srec_diagnostics.py | Sampled separation, not a proof of global S-REC |
| B.4 | scripts/paper_sparse_reconstruction_figures.py --mode crosswell or f03 --skip-lfista | Qualitative windows; confirm selected example against paper |
| B.5 | F03-4 launcher and local profile outputs | Historical selection recovered: seed 7, rho .20, uniform_mean |
| B.6 | python scripts/clp_csgm_diagnostic_assets.py | Requires main benchmark runs |
| B.7, Table 13 / Fig. 20 | python scripts/run_b7_gr_embargo.py | Four controlled step-16 scenarios; --dry-run or --aggregate-only available |
| B.8, Table 14 | bash scripts/run_r1m03_step32_dev_splits.sh | Ten split seeds, fixed model/measurement seed 7 |
| B.10, Table 15 | bash scripts/run_r1m08_explicit_mask.sh | Three paired seeds |
| B.11, Table 16 | bash scripts/run_r2m04_omega_placement.sh | Five observation/noise draws, model seeds fixed |
| B.12, Tables 17–19 | See sequence below | Separate reference-noise and noise-sensitivity experiments |
| B.13 | bash scripts/run_regenerate_figure_inputs.sh | Dedicated profile; historical uniform_mean confirmed |
| B.14, Table 20 | python scripts/clp_csgm_runtime_study.py | Historical GR-inclusive cross-well timing diagnostic; see historical diagnostic settings below |
| C, Table 21 | python scripts/f03_stress_benchmark_bundle.py | Inspect --dry-run first |
| D, Table 22 | scripts/auddys_smoke_direct_ub.py | Authorized data; May 6 protocol recovered, strict May 10 lineage partial |
| E, Tables 23–24 | python scripts/run_r1m11_861_phi_lab.py --excel-path /path/to/authorized.xlsx | Authorized 87-row workbook; then python scripts/aggregate_861_tables.py; within-window withheld score |

For B.7, retain L=64, step 16, rho grid 0.05,0.10,0.20, seeds 7,23,41, tail validation 0.1, noise 0.01, Ridge and the same train/test wells. Run the cross-well launcher four times, with channels sonic,rhob,ai,vp or sonic,rhob,gr,ai,vp and embargo 0 or 4. Use distinct run IDs and a separate base directory; compare with Table 13. The new B.7 driver generates table13.csv and figure20.png; see FIELD_REPRODUCIBILITY_REPORT.md for numerical outcomes.

B.12 ordered local workflow (do not mix earlier saved runs):

```bash
bash scripts/run_r2m04_omega_placement.sh
python scripts/run_r3m03_simple_baselines.py
python scripts/run_r3m03_noise_sweep.py
python scripts/run_r3m03_smooth_audit.py
python scripts/run_r3m03_affine_limit_audit.py
python scripts/plot_r3m03_depth_profiles.py
python scripts/plot_r3m03_noise_panels.py
python scripts/plot_r3m03_rmse_vs_noise.py
```

The simple baseline script requires the offset-zero reference runs. The smooth and affine audit stages require their upstream detail tables. The noise sweep also has a separate --methods interp,smooth --tag option; this does not rerun CLP. Table 19 and Fig. 21 use run_r3m03_smooth_audit.py with seven alpha candidates (1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6), not the exploratory 17-candidate interp_smooth_extended bundle. Fig. 22 uses the affine-limit audit on that same seven-candidate result. Noise std grid 0.01,0.05,0.10,0.20. At fixed step/model seed, comparison changes the noise scale rather than the observation locations; lambda is selected for each noise level.

Lapa: use --help to inspect launcher options; manuscript uses L=16, step 4, log10 k_lab, seven auxiliary channels, ratios 0.20–0.60 and three seeds, with both latent prior variants. The local reproduction recovered the ordered channels density,gr,res_deep,res_shallow,phi_neutron,phi_sonic,phi_nd, contiguous split .6/.2/.2 (10/3/5 windows), noise .01, log10 target, and both priors. The May 6 replay matched Table 22; strict May 10 flag remains unsupported. See FIELD_REPRODUCIBILITY_REPORT.md.

Well 861: three depth-held-out blocks, length 8, step 1, 16 validation rows, three seeds, ratios 0.25/0.50, no added noise. Outputs heldout_rmse_detail.csv, heldout_rmse_summary.csv and protocol.json. The score is withheld coordinates within each window, not globally withheld physical depths. Run python scripts/audit_861_depth_indices.py --row-count 87 to check the index geometry without laboratory data, or use --excel-path with the authorized workbook.

## Known gaps

All 21 experimental tables were executed and all 26 numerical figures regenerated. Exact historical numerical agreement, strict Lapa lineage, original historical environment and pointwise parity identity for Fig. 29 remain limited; see FIELD_REPRODUCIBILITY_REPORT.md. The theoretical proofs in Appendix A are not executable experiments.



## Detailed experimental protocols

### Step-32 development split sensitivity (Appendix B.8)
Run `bash scripts/run_r1m03_step32_dev_splits.sh`. Ten random_per_well development splits (split seeds 0 through 9); validation fraction 0.10; model/measurement seed 7 fixed. Window length 64, step 32, nominal ratios 0.05,0.10,0.20, synthetic noise standard deviation 0.01. Development wells F02-1,F03-2,F06-1, held-out F03-4; target Vc and channels sonic,rhob,ai,vp. No boundary embargo in this experiment. Report paired full-window RMSE across splits, not across new geological realizations. Output: outputs/reviewer_revision/r1m03_step32_dev_splits/ and outputs/paper_assets/tables/. Use the default N_SPLITS=10 for the manuscript.


### Primary paired cross-well comparison (Table 4; Appendix B.9)
Run `bash scripts/run_r1m04_seed_panel.sh` from the repository root. The ten paired seeds are 7,23,41,13,29,31,37,43,47,53. Window length 64; steps 8,16,32; nominal ratios 0.05,0.10,0.20; validation fraction 0.1, tail split per development well. Train/development: F02-1,F03-2,F06-1; held-out test: F03-4. Target Vc; channels sonic,rhob,ai,vp (no GR). Model seed and coordinate/noise realization vary jointly. Compare ridge_prior_csgm and ae_regression_ub with paired full-window RMSE (AE minus CLP); report SE, individual Student-t 95% half-width (df=9 for ten seeds), and win counts. The separate three-seed grid and ablations remain distinct. Results: outputs/reviewer_revision/r1m04_seed_panel/aggregate/tables/ and outputs/paper_assets/tables/. Use the full default seed list for the manuscript comparison.


### Explicit-mask direct AE (Appendix B.10)
Run `bash scripts/run_r1m08_explicit_mask.sh`. Window length 64; steps 8,16,32; ratios 0.05,0.10,0.20; seeds 7,23,41; tail validation fraction 0.10. Target Vc; channels sonic,rhob,ai,vp; development F02-1,F03-2,F06-1 and held-out F03-4. All methods share the coordinate set and noisy measurements in each cell. Compare ridge_prior_csgm, ae_regression_ub and ae_regression_ub_mask. The latter receives [u,b_placed,mask], where unobserved coordinates are zero padded and a separate binary mask identifies observations. Output: outputs/reviewer_revision/r1m08_explicit_mask/ and outputs/paper_assets/tables/. Report full-window RMSE and paired gaps.


### Observation-realization sensitivity (Appendix B.11)
Run `bash scripts/run_r2m04_omega_placement.sh`. Development F02-1,F03-2,F06-1; held-out F03-4. Target Vc, channels sonic,rhob,ai,vp; window length 64, steps 8,16,32; nominal ratios 0.05,0.10,0.20; tail validation fraction 0.10. Model seeds 7,23,41 stay fixed; measurement seed equals model seed plus offset 0,10007,20011,30013,40009. Coordinates and measurement noise change together. Direct AE is refitted, and lambda is reselected on validation for each draw. Report paired full-window RMSE, with output under outputs/reviewer_revision/r2m04_omega_placement/aggregate/tables/. This does not isolate coordinate effects from noise effects.


### Historical diagnostic settings and profile selection

The runtime and empirical separation scripts use sonic,rhob,gr,ai,vp, step 16, validation fraction 0.1, seed 7 and measurement noise 0.02. The separation diagnostic evaluates sampled decoder-window secants without adding observation noise to the ratio. This is distinct from the main no-GR benchmark. Historical commands: `python scripts/clp_csgm_runtime_study.py` and `python scripts/clp_csgm_srec_diagnostics.py`.

Cross-well depth profiles: step 16, seed 7, rho .20, uniform_mean overlap, 832 depth samples. F03 porosity profile: step 1, seed 7, rho .20, uniform_mean. Individual-window examples: F03 rho .20 seed 7 window 0; cross-well step 16 rho .10 seed 7 window 0. Verify selection metadata before regeneration. Matching aggregates do not establish pointwise parity.

For well 861 use the authorized 87-row enriched workbook, 29 rows per block, target Phi_lab (pu), auxiliary GR (API), Res_Deep, Res_Shallow and Lithotype, seeds 7,23,41. Lapa uses the ordered seven-channel configuration above, both prior variants and contiguous window split, not the default four-channel configuration. The May 6 replay matched 105/105 values against the full-precision reference; the unique strict May 10 invocation remains unresolved. Historical script filenames and output paths are retained for compatibility.

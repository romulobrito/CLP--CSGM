# Numerical result normalization

The adapter normalizes independent aggregate output for Tables 04–24. It never uses reference metric values to fill observed cells. Reference row keys are used for coverage only. Original producer files remain unchanged; the output manifest records their SHA-256 and the converted files' SHA-256. The output folder must be new/empty under outputs/ to prevent mixing stale and new artifacts.

| Table | Producer CSV (relative to repository root) |
| --- | --- |
| 04 | outputs/reviewer_revision/r1m04_seed_panel/aggregate/tables/summary_by_cell.csv |
| 05,12 | outputs/real_well_f03/direct_ub/runs/f03_full_gr_only_clp_csgm_ridge/tables/summary.csv |
| 06 | Same F03 run, tables/summary_by_seed.csv |
| 07–10 | outputs/paper_assets/tables/ablation_*_wide.csv and ablation_prior_class_*_wide.csv |
| 11 | outputs/srec_diagnostics/tables/srec_percentiles.csv |
| 13 | outputs/reviewer_revision/b7_gr_embargo/aggregate/table13.csv |
| 14 | outputs/reviewer_revision/r1m03_step32_dev_splits/aggregate/tables/summary_by_rho.csv |
| 15 | outputs/reviewer_revision/r1m08_explicit_mask/aggregate/tables/summary_by_cell.csv |
| 16 | outputs/reviewer_revision/r2m04_omega_placement/aggregate/tables/summary_by_cell.csv |
| 17 | outputs/reviewer_revision/r3m03_simple_baselines/aggregate/tables/summary_by_cell.csv |
| 18,19 | outputs/reviewer_revision/r3m03_noise_sweep/tables/summary_by_cell.csv and r3m03_smooth_audit/tables/summary_by_cell.csv respectively |
| 20 | outputs/runtime_clp_csgm/tables/runtime_summary.csv |
| 21 | Explicit --source 21=.../comparison_summary_by_scenario.csv |
| 22 | Explicit --source 22=.../tables/summary.csv (authorized Lapa run, exact config still required) |
| 23,24 | outputs/reviewer_revision/r1m11_861_phi_lab/table23_paired.csv and table24_by_block.csv (aggregate_861_tables.py) |

Example after independently generating outputs:

```bash
python scripts/normalize_manuscript_results.py --tables 04 05 06 12 \
  --out-dir outputs/observed_subset_01
python scripts/compare_manuscript_results.py --tables 04 05 06 12 \
  --observed-dir outputs/observed_subset_01
```

For all tables specify both explicit source paths for Tables 21 and 22; other paths can also be overridden. Do not select a run merely because its values resemble the reference. Table 06 is calculated from paired seeds; 11 uses only energy-normalized percentiles; 20 averages per-ratio timing ratios as specified in the caption; 21 maps the four stress scenario slugs and derives signed gains. The adapter checks available counts and unique row keys, but cannot independently certify seed identities in pre-aggregated outputs, input identities, configuration, measurement draws or historical profiles. Verify those separately. Table 20 timing remains informational. Missing producers are NOT_RUN; invalid tables are FAIL; either produces nonzero exit status. Valid tables may still be compared individually. Normalization does not replace field execution.

All 21 adapters were validated with independent fixtures and used in the field comparison. See FIELD_REPRODUCIBILITY_REPORT.md for results and historical limitations.

## Functional validation

Run `python scripts/test_manuscript_adapters.py`. Independent artificial producer fixtures cover Tables 04–24, check expected numeric transformations, and require the comparator to reject the artificial results as manuscript reproduction. Negative cases include missing/duplicate rows, missing columns, nonfinite metrics, invalid counts where applicable, and unexpected F03 compact-table ratios. The CLI checks complete normalization, absent producer classification, reference directory rejection and nonempty destination rejection. Results are saved to outputs/validation/adapter_fixtures.json. The technical workflow runs this suite; approval requires an actual successful execution. These fixtures do not establish the validity of historical run selection or field data.

## Executed fixture validation

At commit `b4f05405a30566a33f650288d9345b8876725ee1`, [technical run 45902028961](https://github.com/romulobrito/CLP--CSGM/actions/runs/45902028961) passed 110 static, 169 total technical and 124 adapter checks across all 21 tables. [Synthetic run 45902029001](https://github.com/romulobrito/CLP--CSGM/actions/runs/45902029001) passed both benchmarks and 28 method cells. No field data was executed. See REPRODUCIBILITY.md for the local execution procedure.

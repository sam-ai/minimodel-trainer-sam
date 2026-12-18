# v0.1–v0.3 release gates

This branch is experimental. Do not treat a committed test as a passed test.

1. Architecture: fetch pinned source, review redistribution license, migrate exact source and integrate registry. Strict checkpoint and cache verification required.
2. Offline validation: run the OliveKLM workflow; inspect skipped tests as well as failures.
3. Reproducibility: prepare two independent run directories with identical revisions and settings. Train A to a fixed target; train B to an earlier optimizer boundary and resume to the same target. Compare with scripts/compare_oliveklm_runs.py. Use identical GPU count and hardware. Repeat for scratch and continued stages. The comparison requires exact tensor equality; nondeterminism must be investigated rather than silently ignored.
4. Performance: run single GPU and dual T4 smoke tests, collect result.json and training.csv; summarize with scripts/profile_oliveklm_training.py. Run cache benchmark separately.
5. Export: worker exports only when TOTAL_SCHEDULE is reached. For an export smoke test use a fresh run with TOTAL_SCHEDULE and RUN_UNTIL set to the same small target. Verify reload.json and run strict checkpoint verification on the exported model.

Native registry integration, actual GPU runs, real checkpoint resume and export validation remain open. No private model code or data is vendored by this change.

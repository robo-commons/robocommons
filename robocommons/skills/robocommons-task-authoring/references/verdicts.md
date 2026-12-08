# Verdict contract

Every stage hands off through one of these verdicts. A verdict is issued only by
its producer; another role may cite it, never upgrade it.

| Stage | Producer | Verdicts | Acting on it |
|---|---|---|---|
| Framework discovery | onboarding gate (`python -m robocommons.frameworks.onboarding.auto_register`) | `ok` / `gaps` | Red launches the framework-onboarding session; authoring starts only when green |
| Framework discovery | framework-onboarding session | `onboarded` / `declined` | The re-run gate outranks the session's own claim |
| Judge authoring | `probe_predicate_scenarios` | `FALSE_AT_GOAL` / `TRUE_AT_INITIAL_AND_GOAL` / `INDETERMINATE` / `RELATION_NOT_REFERENCED_IN_CODE` | Each is a judge failure: repair the predicate, then re-probe |
| Validation | `validate_task_draft` (P1–P6) | `pass` / `fail_recoverable` / `infra_blocked` / `fail_loud` | Only `pass` on the exact code/schema bytes is acceptance; `infra_blocked` is the environment, not the task |
| Repair | specialist `repair-result.json` | executed result / labeled proposal | Evidence for the primary to integrate and revalidate; never acceptance |
| Handoff | primary author | validated packet / `decline` with the unresolved claim | A decline is a result, not a failure to hide |
| Review (`--semantic-gate`, off by default) | adversarial-task-verifier, separate session | `PASS` / `BLOCK` / `UNVERIFIED` | Runs on exact validated bytes; never changes mechanical status |

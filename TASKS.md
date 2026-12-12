# Kinetic Phase 1 implementation ledger

Task Master is not available in this environment. This file tracks the original
Phase 1 brief and remains the source of truth until all required work is
verified. The repository migration must stay complete while implementation
tasks advance in dependency order.

## Acceptance criteria

- The public `EmkaczLabs/kinetic` repository preserves the WayHand history; the
  original repository is fetch-only as `upstream` and is never pushed to.
- Kinetic is the package and primary CLI identity, with the WayHand CLI kept as
  a compatibility alias. README, metadata, docs, config path and app labels are
  consistent; MIT attribution is retained.
- Automated lint, type checking and tests run in GitHub Actions.
- Tracking changes are justified by recorded measurements; physical camera and
  motion-to-screen results are reported only after hardware verification.
- Required Phase 1 code, tests, docs, benchmarks and acceptance guidance are
  implemented and verified before this ledger is marked complete.

## Work items

| ID | Work | Depends on | Status | Acceptance evidence |
|---|---|---|---|---|
| KIN-001 | Create public GitHub repository, preserve history, configure remotes and `main`, and push initial state | — | Complete | Initial `main` push to `EmkaczLabs/kinetic`; `origin` and `upstream` checked |
| KIN-002 | Rebrand package, CLI, metadata, docs, config path, app identifiers and retain MIT/upstream attribution | KIN-001 | In progress | Build, legacy/new CLI smoke checks, import and metadata checks |
| KIN-003 | Add CI for lint, type checking and tests | KIN-001 | In progress | Workflow runs the same local commands successfully |
| KIN-004 | Audit current capture, inference, filtering, gesture and uinput paths; record a real baseline | KIN-002 | In progress | Audit notes plus hardware baseline; unavailable hardware is recorded as a blocker to measurement, not guessed |
| KIN-005 | Implement bounded latest-frame capture, timestamps, negotiated camera settings and recovery | KIN-004 | In progress | Deterministic buffer/lifecycle tests and camera-mode hardware checklist |
| KIN-006 | Evaluate formats, resolutions, rates and MediaPipe modes/backends; avoid unsupported modes and unnecessary pose inference | KIN-004, KIN-005 | Not started | Reproducible benchmark report; forced desk + no-presence does not initialize pose |
| KIN-007 | Complete pipeline metrics: capture/inference rates, frame age, inference/processing latency, p50/p95/p99, drops and supported resource usage | KIN-005 | In progress | Metrics tests and documented software-versus-physical latency boundary |
| KIN-008 | Improve timestamp-aware cursor filters, prediction bounds, dead zones, stable identity/reacquisition, mapping, clutch and presets | KIN-004, KIN-007 | Not started | Deterministic synthetic motion tests and tuning/benchmark evidence |
| KIN-009 | Refactor gesture recognition with confidence, hysteresis, lifecycle events, two-hand support, conflict handling and safe release | KIN-008 | Not started | Synthetic gesture tests; no stuck buttons/keys on loss, shutdown or exceptions |
| KIN-010 | Add independently scheduled face and body tracking modules | KIN-005, KIN-009 | Not started | Module tests, independent scheduling evidence and documented limits |
| KIN-011 | Modularize application lifecycle, event bus, actions, profiles, metrics and preview | KIN-005, KIN-009 | Not started | Independently testable modules and profile isolation tests |
| KIN-012 | Extend safe desktop actions and emergency stop; keep new GUI input injection disabled by default | KIN-009, KIN-011 | Not started | Dry-run and safety tests; root is not required |
| KIN-013 | Implement the PySide6/Qt Quick GUI and screens only after the tracking foundation is verified | KIN-005, KIN-007, KIN-011, KIN-012 | Not started | GUI smoke tests; camera/inference never block the UI thread |
| KIN-014 | Define shared-stream reactive compositor and v4l2loopback interfaces without claiming unfinished output works | KIN-005, KIN-011 | Not started | Architecture contract and tests that consumers share one camera session |
| KIN-015 | Add comprehensive automated tests, benchmark commands, hardware checklist and final Phase 1 report | KIN-004–KIN-014 | Not started | Full verification results, measured performance where available, limitations and launch commands |
| KIN-016 | Commit verified increments and push only to verified Kinetic origin | KIN-002–KIN-015 | In progress | Descriptive commits; owner/visibility/remotes rechecked immediately before each push |

## Decisions and evidence so far

- The original checkout was clean on `main` at `3d8e57c` before migration.
- `EmkaczLabs/kinetic` was absent before creation and is public, owned by
  `EmkaczLabs`, with `main` as its default branch.
- `origin` is `https://github.com/EmkaczLabs/kinetic.git`; `upstream` is the
  original WayHand repository. The initial preserved history was pushed to
  `origin/main`.
- Current audit found a single-threaded OpenCV capture/inference loop, requested
  1280x720/60 MJPEG settings without checking negotiation, unconditional pose
  model initialization, and frame conversion plus inference on the main loop.
- Current code has a latest-frame capture worker, capture timestamps, observed
  negotiated settings, camera recovery attempts, optional software metrics and
  skips pose setup for forced desk mode with presence disabled. No physical
  camera baseline has been collected yet.
- Most recent checks: 14 tests passed; Pyright passed; wheel build and both
  `kinetic --help` / `wayhand --help` passed. Ruff currently needs import
  formatting in two test modules; rerun the complete checks after fixing it.
- No changes to unrelated system configuration, kernel modules, or root access
  are authorized by this task.

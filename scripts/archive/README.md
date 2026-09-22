# scripts/archive — non-runnable falsification scripts

These scripts depend on research strategies that were **deleted** from
`vectorflow/strategies/` on 2026-09-19 after failing falsification
(`carry_dispersion`, `slow_momentum_26`, `spot_perp_basis`,
`liquidation_flush_reversion`). They are kept for provenance only:

- they will **not import** (the modules they need no longer exist);
- their published evidence lives in `artifacts/*_falsification.json` and the
  rejection notes in `METHODOLOGY.md` / `docs/ALPHA_LAYERS_PLAYBOOK.md`;
- the removed modules remain available in git history.

Nothing in `tests/` or in the runnable tools depends on this directory.

# SYNTHETIC Test Fixtures

**WARNING: ALL FILES IN THIS DIRECTORY ARE SYNTHETIC TEST DATA.**

They exist solely to test the Phase 3 and Phase 4 analysis scripts (`analysis/deviation_plots.py`,
`analysis/deviation_vs_accuracy.py`, `analysis/per_problem_deviation.py`) offline without a GPU.

Per `program.md` Hard Rule 10:
- Synthetic data lives ONLY in `tests/fixtures/` and is explicitly labeled synthetic.
- Synthetic data and any plots/tables generated from it must NEVER be written to
  `results/`, `figures/`, or cited in `notes/`.

To regenerate the deterministic synthetic fixtures:

```bash
.venv/bin/python tests/fixtures/generate_synthetic_fixtures.py
```

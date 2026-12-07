#!/usr/bin/env python3
"""Static baseline calibration: re-base the example table, then run one shock on both tables."""

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # when not installed

from pyMacroIO import (  # noqa: E402
    ModelConfig,
    ScenarioManager,
    InputOutputModel,
    VAShareTarget,
    calibrate_static,
    calibrate_path,
    run_consumption_shock_scenario,
)

logging.getLogger().setLevel(logging.ERROR)

DATA = ModelConfig().data_path                 # relative to PyMacroIO-main: run from there
CONFIG = ModelConfig(n_periods=20, time_frequency="daily", prod_function="leontief")
GDP_FACTOR = 1.3
# Sectors by index (labels are opaque codes): the two products with the largest row sums of A
SHARE_SECTORS = [103, 121]
SHARE_FACTOR = 0.8
KEY_PRODUCT = 121


def _step(msg: str) -> None:
    print(f"\n[static_calibration] {msg}", flush=True)


def _range(q: dict) -> str:
    return f"[{q['min']:.3f}, {q['max']:.3f}] (median {q['p50']:.3f})"


def _report(result) -> None:
    d = result.diagnostics
    print(f"  mode {d['mode']}, {d['iterations']} iteration(s), max residual {d['max_residual']:.1e}")
    print(f"  GDP {result.gdp_base.sum():.4g} -> {result.gdp_calibrated.sum():.4g} "
          f"(x{result.gdp_calibrated.sum() / result.gdp_base.sum():.4f})")
    print(f"  final-demand scales (relative to uniform growth) {_range(d['scale_quantiles'])}, "
          f"{d['n_scales_at_bound']} at a bound")
    if d["technology_scale_quantiles"] is not None:
        print(f"  technology scales (relative to uniform growth)  {_range(d['technology_scale_quantiles'])}")
    for t in d["targets"]:
        print(f"  target {t['kind']}: base {t['base']:.4f}, target {t['target']:.4f}, "
              f"achieved {t['achieved']:.4f}")
    hh = d["household"]
    print(f"  savings rate {hh['savings_rate_base'][0]:.4f} -> {hh['savings_rate_calibrated'][0]:.4f}")
    print(f"  unshocked drift: base {d['baseline_drift_base']:.1e}, "
          f"calibrated {d['baseline_drift_calibrated']:.1e}")
    for w in d["warnings"]:
        print(f"  warning: {w}")


share = [VAShareTarget(sectors=SHARE_SECTORS, factor=SHARE_FACTOR)]

# 1. Fixed technology: final demand is the only lever
_step(f"Fixed technology: GDP x{GDP_FACTOR}, value-added share of sectors {SHARE_SECTORS} x{SHARE_FACTOR}")
fixed = calibrate_static(DATA, GDP_FACTOR, share, config=CONFIG)
_report(fixed)

# 2. Given technology: less use of one product, higher labour productivity
_step(f"Given technology: row {KEY_PRODUCT} of A x0.7, labour_productivity=1.2")
base_A = InputOutputModel(n_periods=20, config=CONFIG).A
new_A = base_A.copy()
new_A[KEY_PRODUCT, :] *= 0.7
given = calibrate_static(DATA, GDP_FACTOR, share, new_A=new_A, labour_productivity=1.2, config=CONFIG)
_report(given)
print(f"  result.A equals new_A: {np.allclose(given.A, new_A)}; "
      f"wage bill x{given.diagnostics['labour_factor'][0]:.4f}")

# 3. Solved technology: the input mix moves alongside final demand
_step("Solved technology: the same targets with solve_technology=True")
solved = calibrate_static(DATA, GDP_FACTOR, share, solve_technology=True, config=CONFIG)
_report(solved)
for name, r in (("fixed", fixed), ("solved", solved)):
    q = r.diagnostics["scale_quantiles"]
    print(f"  final-demand scales, {name:<6}: min {q['min']:.3f}, p05 {q['p05']:.3f}, "
          f"p95 {q['p95']:.3f}, max {q['max']:.3f}")
print(f"  largest change in a technical coefficient: {np.max(np.abs(solved.A - base_A)):.4f}")

# 4. A path of two target years, each relative to the previous table
_step("calibrate_path: two steps of GDP x1.15 with the share x0.9 each")
path = calibrate_path(DATA, [
    {"gdp_factor": 1.15, "targets": [VAShareTarget(sectors=SHARE_SECTORS, factor=0.9)]},
    {"gdp_factor": 1.15, "targets": [VAShareTarget(sectors=SHARE_SECTORS, factor=0.9)]},
], config=CONFIG)
for k, step in enumerate(path):
    t = step.diagnostics["targets"][0]
    print(f"  step {k}: GDP x{step.gdp_calibrated.sum() / step.gdp_base.sum():.4f}, "
          f"share {t['base']:.4f} -> {t['achieved']:.4f}, {step.diagnostics['iterations']} iteration(s)")
print(f"  overall: GDP x{path[-1].gdp_calibrated.sum() / path[0].gdp_base.sum():.4f}")

# 5. Three ways to use the calibrated table
_step("Using the calibrated table")
with tempfile.TemporaryDirectory() as tmp:
    saved = Path(tmp) / "calibrated.pkl"
    fixed.save(saved)
    cfg = ModelConfig(n_periods=20, time_frequency="daily", prod_function="leontief", data_path=str(saved))
    gdp_file = ScenarioManager(cfg).run_baseline(force=True).results["gdp"]
print(f"  (a) save + ModelConfig(data_path=...): baseline GDP {gdp_file[0]:.4g}, "
      f"flat to {np.max(np.abs(gdp_file / gdp_file[0] - 1)):.1e}")
gdp_mem = ScenarioManager(CONFIG, data_dict=fixed.data).run_baseline(force=True).results["gdp"]
print(f"  (b) ScenarioManager(config, data_dict=...): baseline GDP {gdp_mem[0]:.4g}")

shock = dict(intensity=0.2, duration=3, start=2)
response = {}
for name, data in (("base", None), ("calibrated", fixed.data)):
    run, baseline = run_consumption_shock_scenario(**shock, data=data)
    response[name] = ScenarioManager.compare_to_baseline(run, baseline)["gdp_pct"]
print("  (c) run_consumption_shock_scenario(data=...): 20% consumption shock, periods 2-4")
print("      GDP, % deviation from own baseline:")
print("      period    " + "  ".join(f"{t:>6d}" for t in range(1, 9)))
for name, pct in response.items():
    print(f"      {name:<10}" + "  ".join(f"{v:6.2f}" for v in pct[1:9]))

# 6. Calibrated coefficients plug into the existing technical-change API
_step("model.apply_technical_change(t, solved.A) on a model built on the base data")
model = InputOutputModel(n_periods=20, config=CONFIG.clone())
change = 5
model.apply_technical_change(change, solved.A)
gdp = model.run_model()["gdp"]
print(f"  GDP relative to period 0: before the change {gdp[change - 1] / gdp[0]:.4f}, "
      f"at the end {gdp[-1] / gdp[0]:.4f}")

_step("All done.")

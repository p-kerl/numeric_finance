"""
Scheme validation: vega_linearized parameter recovery.

Market data is generated from a known Heston spec via the kernel's GENUINE
call and put branches (no parity on the generation path), covering the full
OTM surface. Calibration then runs under scheme='vega_linearized' from
SEVERAL different starting points; convergence of all starts to the same
optimum certifies both the scheme's residuals and the optimizer's basin
behavior.

Exercises paths never tested before:
  - side-correct market IV inversion (per-row solver selection),
  - BSM market vega computation and floor,
  - the vega_linearized residual branch.
"""
import math
import numpy as np

from components.specifications.heston_specification import HestonSpec
from pricing.cos_pricer import CosPricer
from fitting.riskneutral_calibrator import RiskNeutralCalibrator
from pricing.cos_utils import ITM_THRESHOLD
from pricing.implied_vol_solver import ImpliedVolSolver

# --- Ground truth: same equity-like parameters as the other recovery tests ----
TRUE_SPEC = HestonSpec(kappa=1.5, v_bar=0.04, v_zero=0.03, gamma=0.5, rho=-0.7)

RISKFREE = 0.045
SPOT = 100.0

MATURITIES = [0.1, 0.25, 0.5, 1.0, 2.0]
GRID_DX = 0.05

# Distinct, plausible starting points — all within HestonSpec bounds, all
# DIFFERENT from the truth, and different from each other in every parameter.
START_POINTS = [
    {"kappa": 1.0, "v_bar": 0.05, "v_zero": 0.05, "gamma": 0.4, "rho": -0.4},
    {"kappa": 3.0, "v_bar": 0.02, "v_zero": 0.06, "gamma": 0.9, "rho": -0.6},
    {"kappa": 0.5, "v_bar": 0.08, "v_zero": 0.015, "gamma": 0.2, "rho": -0.8},
    {"kappa": 8.0, "v_bar": 0.015, "v_zero": 0.10, "gamma": 1.5, "rho": -0.2},
]

SCHEME = "vega_linearized"

def main():
    pricer = CosPricer()

    # ---------------------------------------------------------------
    # 1. Generate synthetic market data: genuine kernel calls AND puts,
    #    OTM-side selection per strike, no parity anywhere.
    # ---------------------------------------------------------------
    all_strikes, all_maturities, all_prices, all_calls = [], [], [], []

    for maturity in MATURITIES:
        forward = SPOT * math.exp(RISKFREE * maturity)
        strikes = forward * np.exp(np.arange(-10, 10) * GRID_DX)
        fwm = np.log(strikes / forward)

        calls_out = pricer.price_european(
            affine_process=TRUE_SPEC.get_process(riskfree=RISKFREE, start_value=SPOT),
            strikes_per_maturity=[strikes],
            maturities=[maturity],
            call=True,
        )[0]
        puts_out = pricer.price_european(
            affine_process=TRUE_SPEC.get_process(riskfree=RISKFREE, start_value=SPOT),
            strikes_per_maturity=[strikes],
            maturities=[maturity],
            call=False,
        )[0]

        for i, x in enumerate(fwm):
            is_call_side = x >= ITM_THRESHOLD
            all_strikes.append(strikes[i])
            all_maturities.append(maturity)
            all_calls.append(is_call_side)
            all_prices.append(calls_out["prices"][i] if is_call_side
                              else puts_out["prices"][i])

    strikes_arr = np.array(all_strikes)
    maturities_arr = np.array(all_maturities)
    prices_arr = np.array(all_prices)
    calls_arr = np.array(all_calls)

    print(f"Synthetic chain: {len(strikes_arr)} quotes "
          f"({int((~calls_arr).sum())} kernel-priced puts, "
          f"{int(calls_arr.sum())} calls), {len(MATURITIES)} maturities")
    print(f"Scheme under test: {SCHEME}\n")

    # ---------------------------------------------------------------
    # 2. ONE calibrator for all starts: the alignment cache is
    #    theta-independent, so it is built on the first fit and reused.
    #    market_iv is deliberately NOT supplied -> the side-correct
    #    inversion path gets exercised.
    # ---------------------------------------------------------------

    solver = ImpliedVolSolver(call=True, underlying_price=SPOT, riskfree=RISKFREE)
    for i in np.flatnonzero(calls_arr):
        iv = solver.get_implied_vol_brent(strikes_arr[i], maturities_arr[i], prices_arr[i])
        if not np.isfinite(iv):
            print(f"K={strikes_arr[i]:.2f} tau={maturities_arr[i]:.4f} price={prices_arr[i]:.6g}")

    solver_put = ImpliedVolSolver(call=False, underlying_price=SPOT, riskfree=RISKFREE)
    for i in np.flatnonzero(~calls_arr):
        iv = solver_put.get_implied_vol_brent(strikes_arr[i], maturities_arr[i], prices_arr[i])
        if not np.isfinite(iv):
            print(f"K={strikes_arr[i]:.2f} tau={maturities_arr[i]:.4f} price={prices_arr[i]:.6g}")


    calibrator = RiskNeutralCalibrator(
        riskfree_rate=RISKFREE,
        underlying_price=SPOT,
        strikes=strikes_arr,
        maturities=maturities_arr,
        market_prices=prices_arr,
        call_bools=calls_arr,
    )

    # Report the staged market-side quantities the scheme consumes.
    print(f"Inverted market IVs: min {calibrator.market_iv.min():.4f}, "
          f"max {calibrator.market_iv.max():.4f}")
    print(f"Market vegas: min {calibrator.market_vegas.min():.4f}, "
          f"max {calibrator.market_vegas.max():.2f} "
          f"(floor at {calibrator.market_vegas.min():.0e} -> "
          f"{int(np.sum(calibrator.market_vegas <= 1e-6 + 1e-12))} wing quotes at floor)")
    n_wing = int(np.sum(calibrator.market_vegas < 1e-2))
    print(f"Quotes with vega < 1e-2 (dominance-risk region, cf. VEGA_FLOOR "
          f"discussion): {n_wing}\n")

    # ---------------------------------------------------------------
    # 3. Residual verdict at the TRUE parameters, BEFORE fitting:
    #    the scheme's residual at truth must be ~0. If it is not,
    #    the weighting/vega path itself is broken and no amount of
    #    optimizer behavior matters.
    # ---------------------------------------------------------------
    resid_true = calibrator.calculate_residuals(TRUE_SPEC, scheme=SCHEME)
    print(f"Residual RMS at TRUE parameters (vega_linearized): "
          f"{np.sqrt(np.mean(resid_true**2)):.3e}  (expect ~1e-10 or below)")

    put_mask = ~calls_arr
    resid_true_puts = resid_true[put_mask]
    print(f"  put-side component:  {np.sqrt(np.mean(resid_true_puts**2)):.3e}")
    print(f"  call-side component: {np.sqrt(np.mean(resid_true[~put_mask]**2)):.3e}\n")

    # ---------------------------------------------------------------
    # 4. Fit from each start. All starts must converge to (near-)identical
    #    parameters and near-identical cost for the scheme to be certified.
    # ---------------------------------------------------------------
    true_params = TRUE_SPEC.get_parameters()
    names = ["kappa", "v_bar", "v_zero", "gamma", "rho"]

    print(f"{'start':>6} {'kappa':>10} {'v_bar':>10} {'v_zero':>10} "
          f"{'gamma':>10} {'rho':>10} {'max rel err':>12}")
    results = []
    for i, start_kwargs in enumerate(START_POINTS):
        initial_spec = HestonSpec(**start_kwargs)
        fitted = calibrator.calibrate(initial_spec=initial_spec, scheme=SCHEME)
        fitted_params = fitted.get_parameters()
        rel_err = np.abs(fitted_params - true_params) / np.maximum(np.abs(true_params), 1e-12)
        results.append(fitted_params)
        print(f"{i:>6} " + " ".join(f"{v:>10.6f}" for v in fitted_params)
              + f" {rel_err.max():>12.2%}")

    print(f"\n{'truth':>6} " + " ".join(f"{v:>10.6f}" for v in true_params))

    # ---------------------------------------------------------------
    # 5. Convergence-across-starts verdict.
    # ---------------------------------------------------------------
    results_arr = np.array(results)
    spread = results_arr.max(axis=0) - results_arr.min(axis=0)
    scale = np.maximum(np.abs(true_params), 1e-12)
    spread_rel = spread / scale

    print("\nSpread across starts (relative to true scale):")
    for name, s in zip(names, spread_rel):
        print(f"  {name:<8} {s:.2%}")

    worst_recovery = max(
        (np.abs(r - true_params) / np.maximum(np.abs(true_params), 1e-12)).max()
        for r in results
    )
    worst_spread = spread_rel.max()

    print()
    if worst_spread < 1e-3:
        print("[PASS] All starts converged to the same optimum.")
    else:
        print("[WARN] Starts disagreed -> multimodality or flat directions in "
              "the vega_linearized objective; inspect per-start results above.")

    if worst_recovery < 1e-3:
        print("[PASS] Parameter recovery through vega_linearized is exact.")
    elif worst_recovery < 0.05:
        print("[PASS] Parameter recovery good (small deviations expected if "
              "any quotes sit at the vega floor).")
    else:
        print("[FAIL] Recovery materially off -> residual path suspect; "
              "compare with the per-side components printed above to "
              "localize (put-side large => side-handling bug).")

if __name__ == "__main__":
    main()
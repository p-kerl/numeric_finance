"""
Scheme validation: implied_vol parameter recovery.

Same harness as the vega_linearized test — genuine kernel calls AND puts on
the generation path, OTM-side selection at the shared threshold, no parity
during generation — but fitting the residual branch
    cos_iv (model table, col 7) - market_iv.
This exercises the table creator's calculate_implied_vol path (IV inversion
inside the table maker) for the first time, plus the side-correct market
inversion from the calibrator constructor.

Grid kept deliberately modest: extreme wings produce dust-level prices whose
IVs are undefined (the -7e-14 lesson); the implied_vol scheme is even more
sensitive to them than the price schemes because it inverts model quotes too.
"""
import math
import numpy as np

from components.specifications.heston_specification import HestonSpec
from pricing.cos_pricer import CosPricer
from fitting.riskneutral_calibrator import RiskNeutralCalibrator
from pricing.cos_utils import ATM_THRESHOLD

TRUE_SPEC = HestonSpec(kappa=1.5, v_bar=0.04, v_zero=0.03, gamma=0.5, rho=-0.7)

RISKFREE = 0.045
SPOT = 100.0

MATURITIES = [0.1, 0.25, 0.5, 1.0, 2.0]
GRID_DX = 0.05
MAX_SD = 2.5        # modest wing extent: ~2.5 SD per side, well clear of dust
IMPL_VOL_GUESS = 0.25  # for sizing the grid; true vol is ~0.17-0.25

START_POINTS = [
    {"kappa": 1.0, "v_bar": 0.05, "v_zero": 0.05, "gamma": 0.4, "rho": -0.4},
    {"kappa": 3.0, "v_bar": 0.02, "v_zero": 0.06, "gamma": 0.9, "rho": -0.6},
    {"kappa": 0.5, "v_bar": 0.08, "v_zero": 0.015, "gamma": 0.2, "rho": -0.8},
    {"kappa": 8.0, "v_bar": 0.015, "v_zero": 0.10, "gamma": 1.5, "rho": -0.2},
]

SCHEME = "implied_vol"

def main():
    pricer = CosPricer()

    # ---------------------------------------------------------------
    # 1. Synthetic market: genuine kernel calls and puts, OTM selection,
    #    maturity-scaled grid (short expiries narrow, long expiries wide).
    # ---------------------------------------------------------------
    all_strikes, all_maturities, all_prices, all_calls = [], [], [], []

    for maturity in MATURITIES:
        forward = SPOT * math.exp(RISKFREE * maturity)
        n_side = min(12, max(2, int(math.ceil(MAX_SD * IMPL_VOL_GUESS
                                        * math.sqrt(maturity) / GRID_DX))))
        strikes = forward * np.exp(np.arange(-n_side, n_side + 1) * GRID_DX)
        fwm = np.log(strikes / forward)

        calls_out = pricer.price_european(
            affine_process=TRUE_SPEC.get_process(riskfree=RISKFREE, start_value=SPOT),
            strikes_per_maturity=[strikes], maturities=[maturity], call=True,
        )[0]
        puts_out = pricer.price_european(
            affine_process=TRUE_SPEC.get_process(riskfree=RISKFREE, start_value=SPOT),
            strikes_per_maturity=[strikes], maturities=[maturity], call=False,
        )[0]

        for i, x in enumerate(fwm):
            is_call_side = x >= ATM_THRESHOLD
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
          f"({int((~calls_arr).sum())} puts, {int(calls_arr.sum())} calls), "
          f"{len(MATURITIES)} maturities")
    print(f"Scheme under test: {SCHEME}\n")

    # ---------------------------------------------------------------
    # 2. Calibrator: no market_iv supplied -> side-correct inversion path.
    #    (Could equally supply the TRUE IVs here, since we know them —
    #    but going through inversion exercises the production path.)
    # ---------------------------------------------------------------
    calibrator = RiskNeutralCalibrator(
        riskfree_rate=RISKFREE,
        underlying_price=SPOT,
        strikes=strikes_arr,
        maturities=maturities_arr,
        market_prices=prices_arr,
        call_bools=calls_arr,
    )

    # Free cross-check: inverted market IVs should cluster tightly around the
    # true smile levels (roughly 0.17-0.30 band for these parameters).
    print(f"Inverted market IVs: min {calibrator.market_iv.min():.4f}, "
          f"max {calibrator.market_iv.max():.4f}\n")

    # ---------------------------------------------------------------
    # 3. Residual verdict at TRUE parameters, BEFORE fitting. For this
    #    scheme the residual is IV-space: both the model side (table IV
    #    inversion) and the market side (constructor inversion) must be
    #    dust-level for the scheme to be coherent.
    # ---------------------------------------------------------------
    resid_true = calibrator.calculate_residuals(TRUE_SPEC, scheme=SCHEME)
    print(f"Residual RMS at TRUE parameters (implied_vol): "
          f"{np.sqrt(np.mean(resid_true**2)):.3e}  (expect ~1e-8 or below)")
    put_mask = ~calls_arr
    print(f"  put-side component:  "
          f"{np.sqrt(np.mean(resid_true[put_mask]**2)):.3e}")
    print(f"  call-side component: "
          f"{np.sqrt(np.mean(resid_true[~put_mask]**2)):.3e}\n")

    # ---------------------------------------------------------------
    # 4. Fit from each start.
    # ---------------------------------------------------------------
    true_params = TRUE_SPEC.get_parameters()
    names = ["kappa", "v_bar", "v_zero", "gamma", "rho"]

    print(f"{'start':>6} {'kappa':>10} {'v_bar':>10} {'v_zero':>10} "
          f"{'gamma':>10} {'rho':>10} {'max rel err':>12}")
    results = []
    for i, start_kwargs in enumerate(START_POINTS):
        initial_spec = HestonSpec(**start_kwargs)
        warm = calibrator.calibrate(initial_spec=initial_spec, scheme="plain_price")
        fitted = calibrator.calibrate(initial_spec=warm, scheme="implied_vol")
        fitted_params = fitted.get_parameters()
        rel_err = np.abs(fitted_params - true_params) / np.maximum(np.abs(true_params), 1e-12)
        results.append(fitted_params)
        print(f"{i:>6} " + " ".join(f"{v:>10.6f}" for v in fitted_params)
              + f" {rel_err.max():>12.2%}")

    print(f"\n{'truth':>6} " + " ".join(f"{v:>10.6f}" for v in true_params))

    # ---------------------------------------------------------------
    # 5. Verdicts.
    # ---------------------------------------------------------------
    results_arr = np.array(results)
    spread_rel = (results_arr.max(axis=0) - results_arr.min(axis=0)) / \
                 np.maximum(np.abs(true_params), 1e-12)
    worst_recovery = max(
        (np.abs(r - true_params) / np.maximum(np.abs(true_params), 1e-12)).max()
        for r in results
    )

    print("\nSpread across starts (relative):")
    for name, s in zip(names, spread_rel):
        print(f"  {name:<8} {s:.2%}")

    print()
    if spread_rel.max() < 1e-3:
        print("[PASS] All starts converged to the same optimum.")
    else:
        print("[WARN] Starts disagreed -> inspect per-start results; possible "
              "multimodality in the IV-space objective.")

    if worst_recovery < 1e-3:
        print("[PASS] Parameter recovery through implied_vol is exact.")
    else:
        print("[FAIL] Recovery materially off -> localize with the per-side "
              "components printed above (put-side large => side handling in "
              "table IV or market inversion).")

if __name__ == "__main__":
    main()
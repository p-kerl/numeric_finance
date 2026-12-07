"""
Self-calibration test, put side: generate synthetic OTM-side quotes using the
kernel's GENUINE put branch (price_european with call=False — parity nowhere on
the generation path), then calibrate back through the standard calls-only
calibrator, which obtains put-side model prices via PC-parity.

Recovery to high precision certifies: kernel put branch, _call_to_put, flip
threshold, and moneyness convention are jointly consistent, against an
independent source. Failure indicts the parity path.

Complements the circular calls-only recovery test (which certified pipeline
self-consistency) and the FD test (calls only).
"""
import math
import numpy as np

from components.specifications.heston_specification import HestonSpec
from pricing.cos_pricer import CosPricer
from interfaces.calibration import Calibration

# --- Ground truth: same equity-like parameters as the call-side test ----------
TRUE_SPEC = HestonSpec(kappa=1.5, v_bar=0.04, v_zero=0.03, gamma=0.5, rho=-0.7)

RISKFREE = 0.045
SPOT = 100.0

MATURITIES = [0.1, 0.25, 0.5, 1.0, 2.0]

ATM_THRESHOLD = -1e-2   # must mirror cos_utils' flip threshold exactly
GRID_DX = 0.05          # 5% log-forward-moneyness spacing


def main():
    pricer = CosPricer()

    # ---------------------------------------------------------------
    # 1. Generation WITHOUT parity: price calls and puts directly with
    #    the kernel, then select the OTM side per strike, exactly as
    #    the market data layer would hand it to the calibrator.
    # ---------------------------------------------------------------
    all_strikes, all_maturities, all_prices, all_calls = [], [], [], []

    for maturity in MATURITIES:
        forward = SPOT * math.exp(RISKFREE * maturity)
        n_below, n_above = 9, 9
        strikes = forward * np.exp(np.arange(-n_below, n_above + 1) * GRID_DX)
        fw_log_moneyness = np.log(strikes / forward)

        # Genuine, independent evaluations — one per side, no parity.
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

        # OTM selection: calls at/above threshold, puts below — the same
        # policy string the market-data path implements.
        for i, x in enumerate(fw_log_moneyness):
            if x >= ATM_THRESHOLD:
                all_strikes.append(strikes[i])
                all_maturities.append(maturity)
                all_prices.append(calls_out["prices"][i])
                all_calls.append(True)
            else:
                all_strikes.append(strikes[i])
                all_maturities.append(maturity)
                all_prices.append(puts_out["prices"][i])
                all_calls.append(False)

    strikes_arr = np.array(all_strikes)
    maturities_arr = np.array(all_maturities)
    prices_arr = np.array(all_prices)
    calls_arr = np.array(all_calls)

    n_puts = int((~calls_arr).sum())
    print(f"Synthetic chain: {len(strikes_arr)} quotes "
          f"({n_puts} kernel-priced puts, {len(strikes_arr) - n_puts} calls), "
          f"{len(MATURITIES)} maturities")

    # Sanity: the generated puts must NOT be parity clones of the calls,
    # otherwise this test is circular too. Compare one deep-OTM put directly.
    chk_mat = MATURITIES[0]
    chk_forward = SPOT * math.exp(RISKFREE * chk_mat)
    chk_strikes = chk_forward * np.exp(np.arange(-3, 1) * GRID_DX)
    chk_calls = pricer.price_european(
        TRUE_SPEC.get_process(riskfree=RISKFREE, start_value=SPOT),
        [chk_strikes], [chk_mat], call=True)[0]["prices"]
    chk_puts = pricer.price_european(
        TRUE_SPEC.get_process(riskfree=RISKFREE, start_value=SPOT),
        [chk_strikes], [chk_mat], call=False)[0]["prices"]
    chk_parity = chk_calls - SPOT * (np.exp(np.log(chk_strikes / chk_forward)) - 1)
    print(f"[CHECK] kernel put vs parity put, deep wing (should differ by "
          f"floating-point dust only, since kernel satisfies parity exactly): "
          f"max|diff| = {np.max(np.abs(chk_puts - chk_parity)):.3e}")

    # ---------------------------------------------------------------
    # 2. Calibrate back: default spec as initial point (different from
    #    truth), calls-only calibrator -> model puts via _call_to_put.
    # ---------------------------------------------------------------
    initial_spec = HestonSpec()

    fitted_spec = Calibration.calibrate_riskneutral(
        specification=initial_spec,
        starting_price=SPOT,
        riskfree=RISKFREE,
        strikes=strikes_arr,
        maturities=maturities_arr,
        mid_prices=prices_arr,
        call_bools=calls_arr,
    )

    true_params = TRUE_SPEC.get_parameters()
    fitted_params = fitted_spec.get_parameters()
    names = ["kappa", "v_bar", "v_zero", "gamma", "rho"]

    print("\nParameter recovery (kernel-priced puts, calls-mode calibration):")
    print(f"{'name':<8} {'true':>10} {'fitted':>14} {'rel. err':>10}")
    for name, t, f in zip(names, true_params, fitted_params):
        rel = abs(f - t) / max(abs(t), 1e-12)
        print(f"{name:<8} {t:>10.4f} {f:>14.6f} {rel:>10.2%}")

    # ---------------------------------------------------------------
    # 3. Residual verdict, separated by side.
    # ---------------------------------------------------------------
    # Reconstruct the calibrator the same way calibrate_riskneutral does to
    # interrogate residuals directly.
    from fitting.riskneutral_calibrator import RiskNeutralCalibrator
    calibrator = RiskNeutralCalibrator(
        riskfree_rate=RISKFREE,
        underlying_price=SPOT,
        strikes=strikes_arr,
        maturities=maturities_arr,
        market_prices=prices_arr,
        call_bools=calls_arr,
    )
    resid_true = calibrator.calculate_residuals(TRUE_SPEC, scheme="plain_price")
    resid_fit = calibrator.calculate_residuals(fitted_spec, scheme="plain_price")

    put_mask = ~calls_arr
    print(f"\nResidual RMS (all):     true {np.sqrt(np.mean(resid_true**2)):.3e}   "
          f"fitted {np.sqrt(np.mean(resid_fit**2)):.3e}")
    print(f"Residual RMS (calls):   true {np.sqrt(np.mean(resid_true[~put_mask]**2)):.3e}   "
          f"fitted {np.sqrt(np.mean(resid_fit[~put_mask]**2)):.3e}")
    print(f"Residual RMS (puts):    true {np.sqrt(np.mean(resid_true[put_mask]**2)):.3e}   "
          f"fitted {np.sqrt(np.mean(resid_fit[put_mask]**2)):.3e}")

    # The single most diagnostic number: if _call_to_put or the flip threshold
    # is wrong, the put-side residuals at TRUE parameters will be orders of
    # magnitude above the call-side ones, while call-side stays clean.
    if np.sqrt(np.mean(resid_true[put_mask]**2)) > 1e-6:
        print("\n[FAIL] Put-side residuals at true parameters are NOT dust:")
        print("       the parity-derived model puts disagree with kernel-priced")
        print("       puts -> bug in _call_to_put, threshold, or moneyness convention.")
    else:
        print("\n[PASS] Parity-derived model puts match kernel-priced puts.")
        if np.max(np.abs(fitted_params - true_params)) < 1e-4:
            print("[PASS] Full parameter recovery through the put side.")
        else:
            print("[WARN] Puts are consistent, but recovery imperfect ->")
            print("       optimizer/objective issue, not a parity bug.")

if __name__ == "__main__":
    main()
"""
Self-calibration test: generate synthetic quotes from a known Heston spec via the
full pipeline (CosPricer -> CosUtils table), then calibrate back and attempt
parameter recovery. If recovery fails on synthetic data, the pipeline is broken;
if it succeeds, the AAPL misbehavior is objective/data-side.
"""
import math
import numpy as np

from numeric_finance import HestonSpec
from numeric_finance import CosPricer
from numeric_finance import CosUtils
from numeric_finance import RiskNeutralCalibrator

# --- Ground truth: a sane, equity-like Heston parameter set -------------------
TRUE_SPEC = HestonSpec(kappa=1.5, v_bar=0.04, v_zero=0.03, gamma=0.5, rho=-0.7)

RISKFREE = 0.045
SPOT = 100.0

# A synthetic chain resembling a real one: several expiries, a few dozen
# strikes each, centered around the forward.
MATURITIES = [0.1, 0.25, 0.5, 1.0, 2.0]
GRID_DX = 0.05
MAX_SD = 2.5        # modest wing extent: ~2.5 SD per side, well clear of dust
IMPL_VOL_GUESS = 0.25
ATM_THRESHOLD = -0.01

def make_strike_grid(maturity: float) -> np.ndarray:
    forward = SPOT * math.exp(RISKFREE * maturity)
    n_below, n_above = 12, 12
    dx = 0.05  # 5% log-forward-moneyness spacing
    strikes = forward * np.exp(np.arange(-n_below, n_above + 1) * dx)
    return strikes


def main():
    pricer = CosPricer()
    utils = CosUtils(cos_pricer=pricer)

    # 1. Generate synthetic market data through the exact path the calibration
    #    uses: table creator with OTM selection via parity.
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

    print(f"Synthetic chain: {len(strikes_arr)} quotes, "
          f"{len(MATURITIES)} maturities")

    # 2. Calibrate back from a deliberately *different* starting point than the
    #    truth, mirroring the real setup (default spec as initial guess).
    initial_spec = HestonSpec()  # kappa=1.0, v_bar=0.04, v_zero=0.04, gamma=0.5, rho=-0.7

    calibrator = RiskNeutralCalibrator(
        riskfree_rate=RISKFREE,
        underlying_price=SPOT,
        strikes=strikes_arr,
        maturities=maturities_arr,
        market_prices=prices_arr,
        call_bools=calls_arr
    )

    fitted_spec = calibrator.calibrate(initial_spec=initial_spec, scheme="plain_price")

    true_params = TRUE_SPEC.get_parameters()
    fitted_params = fitted_spec.get_parameters()
    names = ["kappa", "v_bar", "v_zero", "gamma", "rho"]

    print("\nParameter recovery (plain_price scheme):")
    print(f"{'name':<8} {'true':>10} {'fitted':>14} {'rel. err':>10}")
    for name, t, f in zip(names, true_params, fitted_params):
        rel = abs(f - t) / max(abs(t), 1e-12)
        print(f"{name:<8} {t:>10.4f} {f:>14.6f} {rel:>10.2%}")

    # 3. The decisive residuals check: residuals against the TRUE spec must be
    #    ~machine precision (pipeline consistency), and against the FIT must be
    #    comparably small (globally good optimum, no multimodality trap).
    resid_true = calibrator.calculate_residuals(TRUE_SPEC, scheme="plain_price")
    resid_fit = calibrator.calculate_residuals(fitted_spec, scheme="plain_price")

    print(f"\nResidual RMS at true parameters:   {np.sqrt(np.mean(resid_true**2)):.3e}")
    print(f"Residual RMS at fitted parameters:  {np.sqrt(np.mean(resid_fit**2)):.3e}")


if __name__ == "__main__":
    main()
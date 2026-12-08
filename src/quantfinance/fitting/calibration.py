from typing import Optional

import numpy as np
import numpy.typing as npt

import pandas as pd

from quantfinance.components.specifications.base import Specification
from quantfinance.fitting.riskneutral_calibrator import RiskNeutralCalibrator
from quantfinance.pricing.implied_vol_solver import ImpliedVolSolver

ATM_THRESHOLD = -1e-2

class Calibration:

    """

    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def _clean_option_chain(raw_option_chain: pd.DataFrame) -> pd.DataFrame:

        """
        This is just an internal housekeeping cleanup. Real cleanup should happen with data on open interest etc.
        :param raw_option_chain: The raw option chain dataframe from calibrate_riskneutral
        :return: Cleaned option chain dataframe
        """

        needed_cols = ['strikes', 'maturities', 'mid_prices', 'call_bools', 'implied_vols']
        if any(x not in raw_option_chain.columns for x in needed_cols):
            raise ValueError('Please ensure the options data has correct column names')

        maturity_counts = raw_option_chain['maturities'].value_counts()
        liquid_maturities = maturity_counts.index[maturity_counts.gt(5)]

        cleaned_option_chain = raw_option_chain.query(
            "(implied_vols.notnull()) & (implied_vols >= 0) & (implied_vols <= 5)"
            " & (maturities >= 0) & maturities.isin(@liquid_maturities)",
            engine='python'
        )

        return cleaned_option_chain

    @staticmethod
    def calibrate_riskneutral(
            specification: Specification,
            starting_price: float,
            riskfree: float,
            strikes: npt.NDArray[np.float64],
            maturities: npt.NDArray[np.float64],
            mid_prices: npt.NDArray[np.float64],
            call_bools: npt.NDArray[np.bool_],
            implied_vols: Optional[npt.NDArray[np.float64]] = None,
    ) -> Specification:
        if not(len(strikes) == len(maturities) == len(mid_prices) == len(call_bools)):
            raise ValueError("length of log_forward_moneyness, maturity, mid_price, call must have same length")

        if implied_vols is not None:
            if len(implied_vols) != len(strikes):
                raise ValueError("implied_vol must have same length as all other arrays")

        else:

            # This call/put splitting is evidently not ideal...

            implied_vol_solver_call = ImpliedVolSolver(
                call=True,
                underlying_price=starting_price,
                riskfree=riskfree
            )

            implied_vol_solver_put = ImpliedVolSolver(
                call=False,
                underlying_price=starting_price,
                riskfree=riskfree
            )

            iv = []

            for strike, mat, mid, is_call in zip(strikes, maturities, mid_prices, call_bools):

                if is_call:
                    iv.append(implied_vol_solver_call.get_implied_vol_brent(
                        strike=strike,
                        maturity=mat,
                        price=mid
                    ))

                else:
                    iv.append(implied_vol_solver_put.get_implied_vol_brent(
                        strike=strike,
                        maturity=mat,
                        price=mid
                    ))

            implied_vols = np.array(iv)

        forwards = starting_price * np.exp(riskfree * maturities)
        quote_fw_log_moneyness = np.log(strikes / forwards)

        keep_call = call_bools & (quote_fw_log_moneyness >= ATM_THRESHOLD)
        keep_put = (~call_bools) & (quote_fw_log_moneyness < ATM_THRESHOLD)
        keep_otm = keep_call | keep_put

        if not keep_otm.any():
            raise ValueError("OTM selection removed all quotes; check spot/riskfree inputs.")

        strikes = strikes[keep_otm]
        maturities = maturities[keep_otm]
        mid_prices = mid_prices[keep_otm]
        implied_vols = implied_vols[keep_otm]
        call_bools = call_bools[keep_otm]

        raw_data = pd.DataFrame({
            'strikes': strikes,
            'maturities': maturities,
            'mid_prices': mid_prices,
            'call_bools': call_bools,
            'implied_vols': implied_vols,
        })

        cleaned_data = Calibration._clean_option_chain(raw_data)

        calibrator = RiskNeutralCalibrator(
            riskfree_rate=riskfree,
            underlying_price=starting_price,
            strikes=cleaned_data['strikes'].to_numpy(),
            maturities=cleaned_data['maturities'].to_numpy(),
            market_prices=cleaned_data['mid_prices'].to_numpy(),
            call_bools=cleaned_data['call_bools'].to_numpy(),
            market_iv=cleaned_data['implied_vols'].to_numpy(),
        )

        fitted_spec = calibrator.calibrate(
            initial_spec=specification,
        )

        return fitted_spec



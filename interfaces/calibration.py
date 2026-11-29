import math
from typing import Optional

import numpy as np
import numpy.typing as npt

import pandas as pd

from components.specifications.base import Specification
from pricing.implied_vol_solver import ImpliedVolSolver


class Calibration:

    def __init__(self) -> None:
        pass

    @staticmethod
    def _clean_option_chain(raw_option_chain: pd.DataFrame) -> pd.DataFrame:

        """
        This is just an internal housekeeping cleanup. Real cleanup should happen with data on open interest etc.
        :param raw_option_chain: The raw option chain dataframe from calibrate_riskneutral
        :return: Cleaned option chain dataframe
        """

        needed_cols = ['log_forward_prices', 'maturity', 'mid_prices', 'call_bools', 'implied_vols']
        if any(x not in raw_option_chain.columns for x in needed_cols):
            raise ValueError('Please ensure the options data has correct column names')

        maturity_counts = raw_option_chain['maturity'].value_counts()
        liquid_maturities = maturity_counts.index[maturity_counts.gt(5)]

        cleaned_option_chain = raw_option_chain.query(
            "(implied_vols.notnull()) & (implied_vols >= 0) & (implied_vols <= 5)"
            " & (maturity >= 0) & maturity.isin(@liquid_maturities)",
            engine='python'
        )

        return cleaned_option_chain

    def calibrate_riskneutral(
            self,
            specification: Specification,
            starting_price: float,
            riskfree: float,
            log_forward_prices: npt.NDArray[np.float64],
            maturities: npt.NDArray[np.float64],
            mid_prices: npt.NDArray[np.float64],
            call_bools: npt.NDArray[np.bool],
            implied_vols: Optional[npt.NDArray[np.float64]] = None,
    ) -> Specification:
        if not(len(log_forward_prices) == len(maturities) == len(mid_prices) == len(call_bools)):
            raise ValueError("length of log_forward_price, maturity, mid_price, call must have same length")

        if implied_vols is not None:
            if len(implied_vols) != len(log_forward_prices):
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

            for log_fwp, mat, mid, is_call in zip(log_forward_prices, maturities, mid_prices, call_bools):

                strike = math.exp(log_fwp + math.log(starting_price) + riskfree * mat)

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

            implied_vols = np.ndarray(iv)

        raw_data = pd.DataFrame(
            data = [log_forward_prices, maturities, mid_prices, call_bools, implied_vols],
        ).T

        raw_data.columns = ['log_forward_prices', 'maturity', 'mid_prices', 'call_bools', 'implied_vols']

        cleaned_data = self._clean_option_chain(raw_data)

        # Then we do something with the data.

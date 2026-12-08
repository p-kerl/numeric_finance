import logging
from typing import Optional

import numpy as np
import numpy.typing as npt

import pandas as pd

from quantfinance.components.specifications.base import Specification
from quantfinance.fitting.riskneutral_calibrator import RiskNeutralCalibrator
from quantfinance.pricing.implied_vol_solver import ImpliedVolSolver

ATM_THRESHOLD = -1e-2

logger = logging.getLogger(__name__)

class Calibration:

    """
    The interaction surface for solving the affine process calibration problem. All public methods defined here are
    static and can be called immediately from the package.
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

        logger.debug(f"Filtered option chain, kept {len(cleaned_option_chain)} of {len(raw_option_chain)} prices at"
                    f" {len(cleaned_option_chain['maturities'].unique())} maturities.")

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
            scheme:str = "implied_vol"
    ) -> Specification:

        """
        The main method for calibrating an affine process to option price data. Calibration is done by computing the
        model option prices using the specification and solving the resulting nonlinear least squares problem. The
        exact calculation of the residuals depends on the chosen scheme.

        The data on market traded options is given in four to five separate arrays, as detailed below.

        Parameters:
            specification (Specification): A specification object (e.g. a HestonSpec instance) defining the process to
                be fitted. The parameters of this spec are used as the initial point when solving the nonlinear least
                squares problem.
            starting_price (float): The underlying's price at time 0.
            riskfree (float): The riskfree interest rate.
            strikes (npt.NDArray[np.float64]): An array of market prices of options on the underlying.
                Must have the same length as all other arrays.
            maturities (npt.NDArray[np.float64]): An array of maturities of options on the underlying.
                Must have the same length as all other arrays.
            mid_prices (npt.NDArray[np.float64]): An array of mid-prices of options on the underlying.
                Must have the same length as all other arrays.
            call_bools (npt.NDArray[np.bool_]): An array of booleans indicating whether an option is a call or a put.
                Must have the same length as all other arrays.
            implied_vols (Optional[npt.NDArray[np.float64]]): Optional. An array of implied volatilites. Computed if not
                supplied. Must have the same length as all other arrays if supplied.
            scheme (str): The scheme used in calculating the residuals for the least squares problem.

                - 'plain_price': plain difference of model and market prices.
                  Recommended for an initial, quick calibration.
                - 'weighted_price': price residuals within an ATM band are
                  weighted more strongly. Useful to enforce ATM BS price equality
                  in an existing specification.
                - 'vega_linearized': price residuals are divided by the market
                  vega. Fits the smile shape well, at the cost of ATM fit.
                - 'implied_vol': difference of model and market implied volatility
                  is used as a residual. Recommended in the literature. Implemented
                  by a two-stage design where an initial point is found via 'plain_price'.

        Returns:
            Specification: An object matching the class of specification, with fitted parameters.

        """

        logger.info(f"Starting calibration of '{specification.get_name()}' using scheme '{scheme}'")

        if not(len(strikes) == len(maturities) == len(mid_prices) == len(call_bools)):
            raise ValueError("length of log_forward_moneyness, maturity, mid_price, call must have same length")

        if implied_vols is not None:
            if len(implied_vols) != len(strikes):
                raise ValueError("implied_vol must have same length as all other arrays")

        else:

            logger.debug("Computing implied volatilities.")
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

        logger.debug("Starting data transformation")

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

        logger.debug(f"Finished data transformation, raw data has {len(raw_data)} entries. Proceeding to clean.")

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

        if scheme == "implied_vol":
            warm = calibrator.calibrate(
                initial_spec=specification,
                scheme="plain_price"
            )
            fitted_spec = calibrator.calibrate(
                initial_spec=warm,
                scheme=scheme
            )
        else:
            fitted_spec = calibrator.calibrate(
                initial_spec=specification,
                scheme=scheme
            )

        logger.debug("Calibration converged. Returning.")

        return fitted_spec



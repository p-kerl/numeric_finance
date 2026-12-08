import copy
import logging
from typing import Optional

import numpy as np
import numpy.typing as npt

import scipy as sp

from numeric_finance.components.specifications.base import Specification
from numeric_finance.pricing.cos_pricer import CosPricer
from numeric_finance.pricing.cos_utils import CosUtils
from numeric_finance.pricing.implied_vol_solver import ImpliedVolSolver

DEFAULT_COS_PRICER = CosPricer()
MAX_SORT_ATTEMPTS = 10
MATCH_TOLERANCE = 1e-8
ALLOWED_SCHEMES = ['plain_price', 'implied_vol', 'weighted_price', 'vega_linearized']
WEIGHTING_BAND = .03
ATM_WEIGHT = 10
VEGA_FLOOR = 1e-2
ATM_THRESHOLD = -1e-2

logger = logging.getLogger(__name__)

class RiskNeutralCalibrator:

    """
    The class responsible for setting up and solving the risk-neutral calibration problem. Calibration is solved via
    nonlinear least square estimation. The least square algorithm used is scipy.optimize.least_squares with method 'trf'
    and x_scale 'jac'.\n

    The data on market traded options is given in four to five separate arrays, as detailed below. To ensure good
    calibration, market prices must be entered such that all instruments are either ATM or OTM, since intrinsic value
    makes fitting to ITM options difficult. For the moment being, a fixed cutoff is enforced. If the forward log
    moneyness of an option is greater or equal to atm_threshold, it must be entered as a call, else, it must be entered
    as a put.

    Attributes:
        riskfree_rate (float): The riskfree interest rate
        underlying_price (float): The underlying price at time 0
        strikes (npt.NDArray[np.float64]): An array of strikes of market traded options. Must have same length and order
            as all other input arrays.
        maturities (npt.NDArray[np.float64]): An array of maturities of market traded options. Must have same length and
            order as all other input arrays.
        market_prices (npt.NDArray[np.float64]): An array of market prices of traded options. Must have same length and
            order as all other input arrays.
        call_bools (npt.NDArray[np.bool_]): An array of booleans with value 1 for calls and 0 for puts. Must have same
            length and order as all other input arrays.
        market_iv (Optional[npt.NDArray[np.float64]]): An array of market implied volatilities. Must have same length
             and order as all other input arrays. Default is None. If None, will be calculated via Brent's Root Solver.
        cos_pricer (CosPricer): The pricer used to calculate prices used in calibration. Left open in case user wishes to
            adjust solver settings. It is recommended to use the default.
        max_sort_attempts (int): The calibration table to market table sorting scheme is cached for runtime reasons. If the
            cached scheme fails, the matching is recomputed. This gives the maximum number of recomputations.
        match_tolerance (float): The maximum tolerated difference in forward log moneyness accepted in matching. It is typically
            recommended to leave this at the default level.
        atm_threshold (float): The lowest forward log moneyness at which the initiator expects to find puts. See the explanation
            above.
        weighting_band (float): If the calibration scheme weights the ATM region more heavily, this defines the ATM region.
        atm_weight (float): If the calibration scheme weights the ATM region more heavily, this defines the weight which gets
            applied.
    """

    def __init__(
            self,
            riskfree_rate: float,
            underlying_price: float,
            strikes: npt.NDArray[np.float64],
            maturities: npt.NDArray[np.float64],
            market_prices: npt.NDArray[np.float64],
            call_bools: npt.NDArray[np.bool_],
            market_iv: Optional[npt.NDArray[np.float64]] = None,
            cos_pricer: CosPricer = DEFAULT_COS_PRICER,
            max_sort_attempts: int = MAX_SORT_ATTEMPTS,
            match_tolerance: float = MATCH_TOLERANCE,
            atm_threshold: float = ATM_THRESHOLD,
            weighting_band: float = WEIGHTING_BAND,
            atm_weight: float = ATM_WEIGHT,
            vega_floor: float = VEGA_FLOOR,
    ) -> None:

        logger.debug("Attempting to initialize the riskneutral calibrator.")

        if not (maturities.shape == strikes.shape == market_prices.shape):
            raise ValueError('maturity, log_forward_moneyness and market_prices must have the same shape')

        self.riskfree_rate = riskfree_rate
        self.underlying_price = underlying_price
        self.strikes = strikes
        self.maturities = maturities
        self.market_prices = market_prices
        self.market_iv = market_iv
        self.call_bools = call_bools
        self.cos_pricer = cos_pricer

        self.vega_floor = vega_floor
        self.atm_weight = atm_weight
        self.atm_threshold = atm_threshold
        self.weighting_band = weighting_band
        self.match_tolerance = match_tolerance
        self.max_sort_attempts = max_sort_attempts

        self.index_order: Optional[npt.NDArray[np.int64]] = None
        self._prepare()

        logger.debug("Successfully initiated the riskneutral calibrator.")
        logger.info(f"Staged {len(self.strikes)} quotes across {len(self.maturities_list)} expiries, "
                    f"{'solved for market IVs' if market_iv is None else ''},"
                    f"enforced Vega floor of {self.vega_floor} on {int(self.low_vegas)} positions.")

    def _prepare(self) -> None:

        if self.max_sort_attempts < 1:
            raise ValueError("max_sort_attempts must be greater than 0")

        self.cos_utils = CosUtils(cos_pricer=self.cos_pricer, atm_threshold=self.atm_threshold)
        self.maturities_list = np.unique(self.maturities).tolist()
        self.strikes_per_maturity = []
        for maturity in self.maturities_list:
            self.strikes_per_maturity.append(self.strikes[self.maturities == maturity])
        self.forward_log_moneyness = np.log(
            self.strikes / (np.exp(self.riskfree_rate * self.maturities) * self.underlying_price)
        )
        expected_calls = self.forward_log_moneyness >= self.atm_threshold
        mismatch = (expected_calls != self.call_bools)
        if mismatch.any():
            raise ValueError(f"{mismatch.sum()} market rows carry the wrong-side "
                             f"instrument for their strike region (e.g., call quotes "
                             f"below the OTM cutoff). Refusing to calibrate on data "
                             f"that violates the model table's side convention. Please see the class documentation"
                             f"for details.")

        self.sort_attempts = 0
        self.atm_band = (np.abs(self.forward_log_moneyness) <= self.weighting_band)
        self.weights = 1 + self.atm_band * (self.atm_weight - 1)

        if self.market_iv is None:
            market_iv = []
            implied_vol_solver_call = ImpliedVolSolver(
                call=True,
                underlying_price=self.underlying_price,
                riskfree=self.riskfree_rate
            )
            implied_vol_solver_put = ImpliedVolSolver(
                call=False,
                underlying_price=self.underlying_price,
                riskfree=self.riskfree_rate
            )
            for call, strike, maturity, price in zip(
                    self.call_bools, self.strikes, self.maturities, self.market_prices):
                if call:
                    iv = implied_vol_solver_call.get_implied_vol_brent(strike, maturity, price)
                else:
                    iv = implied_vol_solver_put.get_implied_vol_brent(strike, maturity, price)
                market_iv.append(iv)
            self.market_iv = np.array(market_iv)

        if not np.all(np.isfinite(self.market_iv)):
            raise ValueError(f"{np.sum(~np.isfinite(self.market_iv))} quotes "
                             f"failed IV inversion or carried invalid IVs; "
                             f"clean the data upstream.")

        self.market_vegas = self._calculate_bs_vega(
            sigma=self.market_iv,
            strike=self.strikes,
            maturity=self.maturities,
        )

        self.low_vegas = np.sum(self.market_vegas < self.vega_floor)

        self.market_vegas = np.maximum(self.market_vegas, self.vega_floor)

    def _calculate_bs_vega(
            self,
            sigma:npt.NDArray[np.float64],
            strike:npt.NDArray[np.float64],
            maturity:npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        d1 = (
            (np.log(self.underlying_price / strike) + (self.riskfree_rate + np.power(sigma, 2) / 2) * maturity) /
            (sigma * np.sqrt(maturity))
        )
        return self.underlying_price * sp.stats.norm.pdf(d1) * np.sqrt(maturity)

    def calculate_residuals(
            self,
            spec: Specification,
            scheme: str = 'plain_price'
    ) -> npt.NDArray[np.float64]:
        """
        Calculates the residuals used in the calibration least squares problem.

        Parameters:
            spec (Specification): The object which must be fitted to the data in self, specifying the affine processes
                parametric class.
            scheme (str): The scheme used to set up the problem.

        Returns:
            npt.NDArray[np.float64]: A 1d array of residuals used in the calibration least squares problem.
        """
        if scheme not in ALLOWED_SCHEMES:
            raise ValueError(f'scheme {scheme} is not a valid scheme')

        calculate_iv: bool = scheme in ['implied_vol']

        calibration_table = self.cos_utils.get_calibration_table(
            affine_process=spec.get_process(riskfree=self.riskfree_rate, start_value=self.underlying_price),
            strikes_per_maturity=self.strikes_per_maturity,
            maturities=self.maturities_list,
            calculate_implied_vol=calculate_iv,
            use_only_call_side=True
        )

        if self.index_order is not None:
            if len(calibration_table) != len(self.index_order):  # <- the missing guard
                logger.warning("Cached index failed: table row count changed "
                               f"({len(self.index_order)} cached positions vs "
                               f"{len(calibration_table)} rows); rematch performed.")
                self.index_order = None
            elif not np.allclose(self.maturities, calibration_table[self.index_order,1]):
                self.index_order = None
                logger.warning("Cached index failed during calibration, rematch was necessary")
            elif not np.allclose(self.forward_log_moneyness, calibration_table[self.index_order,0]):
                self.index_order = None
                logger.warning("Cached index failed during calibration, rematch was necessary")

        if self.index_order is None:

            if self.sort_attempts < self.max_sort_attempts:
                self.sort_attempts += 1
            else:
                raise RuntimeError("Sort attempts exceeded maximum number of attempts")

            index_order = np.empty(len(self.forward_log_moneyness), dtype=np.int64)

            for i, (fwm, maturity) in enumerate(zip(self.forward_log_moneyness, self.maturities)):

                maturity_mask = calibration_table[:, 1] == maturity
                maturity_rows = np.flatnonzero(maturity_mask)
                if maturity_rows.size == 0:
                    raise ValueError(f"No model row found for maturity {maturity}.")

                candidate_fwm = calibration_table[maturity_rows, 0]

                closest_position = np.abs(candidate_fwm - fwm).argmin()
                if abs(candidate_fwm[closest_position] - fwm) > self.match_tolerance:
                    raise ValueError(
                        f"No model row within tolerance for (maturity={maturity}, "
                        f"fwm={fwm}); closest was {candidate_fwm[closest_position]}."
                    )

                index_order[i] = maturity_rows[closest_position]

            # noinspection bad-assignment
            self.index_order = np.asarray(index_order, dtype=np.int64)

        cos_prices = calibration_table[self.index_order,2]

        if scheme == 'plain_price':
            residuals = cos_prices - self.market_prices
        elif scheme == 'weighted_price':
            unweighted_residuals = cos_prices - self.market_prices
            residuals = unweighted_residuals * self.weights
        elif scheme == 'implied_vol':
            cos_iv = calibration_table[self.index_order, 7]
            residuals = cos_iv - self.market_iv
        elif scheme == 'vega_linearized':
            residuals = (cos_prices - self.market_prices)/self.market_vegas
        else:
            raise NotImplementedError(f'scheme {scheme} is not implemented')

        return residuals

    def calibrate(
            self,
            initial_spec: Specification,
            scheme: str = 'plain_price',
            ) -> Specification:

        """
        Sets up and solves the risk neutral calibration problem.

        Parameters:
            initial_spec (Specification): The specification of the affine process
                to be fitted. Its parameters are used as the initial point.
            scheme (str): The scheme according to which the problem is solved.

                - 'plain_price': plain difference of model and market prices.
                  Recommended for an initial, quick calibration.
                - 'weighted_price': price residuals within an ATM band are
                  weighted more strongly. Useful to enforce ATM BS price equality
                  in an existing specification.
                - 'vega_linearized': price residuals are divided by the market
                  vega. Fits the smile shape well, at the cost of ATM fit.
                - 'implied_vol': difference of model and market implied volatility
                  is used as a residual. Recommended in the literature, but
                  numerically costly and may fail to converge.

                It is advisable to use a 'plain_price' scheme first to find a
                suitable initial point, reducing computation time and improving
                convergence.

        Returns:
            Specification: A specification of the same type as initial_spec,
                but with the parameters replaced by the fitted parameters.
        """

        if scheme not in ALLOWED_SCHEMES:
            raise ValueError(f'scheme {scheme} is not a valid scheme')

        logger.debug(f"Setting up the calibration problem according to the following scheme: {scheme}")

        initial_parameters = initial_spec.get_parameters()
        bounds = initial_spec.get_bounds()
        solution = copy.deepcopy(initial_spec)

        def residual_fn(theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            solution.set_parameters(theta)
            return self.calculate_residuals(solution, scheme)

        least_squares = sp.optimize.least_squares(
            fun=residual_fn,
            x0=initial_parameters,
            bounds=bounds,
            method='trf',
            x_scale='jac'
        )

        if not least_squares.success:
            logger.error(f"Least squares failed with status {least_squares.status}.")
            raise RuntimeError("Failed to solve the calibration problem")

        solution.set_parameters(least_squares.x)

        solution_dict = dict(zip(solution.get_parameter_names(), solution.get_parameters().tolist()))
        number_of_steps = least_squares.nfev

        logger.info(f"Successfully solved the calibration problem in {number_of_steps} steps. Solution: {solution_dict}")

        return solution
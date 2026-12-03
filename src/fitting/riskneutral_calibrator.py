import copy
import logging
from typing import Optional

import numpy as np
import numpy.typing as npt

import scipy as sp

from components.specifications.base import Specification
from pricing.cos_pricer import CosPricer
from pricing.cos_utils import CosUtils

DEFAULT_COS_PRICER = CosPricer()
MAX_SORT_ATTEMPTS = 10
MATCH_TOLERANCE = 1e-8
ALLOWED_SCHEMES = ['plain_price']

logger = logging.getLogger(__name__)

class RiskNeutralCalibrator:

    def __init__(
            self,
            riskfree_rate: float,
            underlying_price: float,
            strikes: npt.NDArray[np.float64],
            maturities: npt.NDArray[np.float64],
            market_prices: npt.NDArray[np.float64],
            market_iv: Optional[npt.NDArray[np.float64]] = None,
            cos_pricer = DEFAULT_COS_PRICER,
    ) -> None:

        if not (maturities.shape == strikes.shape == market_prices.shape):
            raise ValueError('maturity, log_forward_moneyness and market_prices must have the same shape')

        self.riskfree_rate = riskfree_rate
        self.underlying_price = underlying_price
        self.strikes = strikes
        self.maturities = maturities
        self.market_prices = market_prices
        self.market_iv = market_iv
        self.cos_pricer = cos_pricer

        self.cos_utils = CosUtils(cos_pricer=cos_pricer)

        self.maturities_list = np.unique(maturities).tolist()

        self.strikes_per_maturity = []
        for maturity in self.maturities_list:
            self.strikes_per_maturity.append(self.strikes[self.maturities == maturity])

        self.forward_log_moneyness = np.log(
            self.strikes/(np.exp(self.riskfree_rate * self.maturities) * self.underlying_price)
        )

        self.index_order: Optional[npt.NDArray[np.int64]] = None
        self.sort_attempts = 0


    def calculate_residuals(
            self,
            spec: Specification,
            scheme: str = 'plain_price'
    ) -> npt.NDArray[np.float64]:

        if scheme not in ALLOWED_SCHEMES:
            raise ValueError(f'scheme {scheme} is not a valid scheme')

        calculate_iv: bool = scheme in []

        calibration_table = self.cos_utils.get_calibration_table(
            affine_process=spec.get_process(riskfree=self.riskfree_rate, start_value=self.underlying_price),
            strikes_per_maturity=self.strikes_per_maturity,
            maturities=self.maturities_list,
            calculate_implied_vol=calculate_iv,
            use_only_call_side=True
        )

        if self.index_order is not None:
            if not np.allclose(self.maturities, calibration_table[self.index_order,1]):
                self.index_order = None
                logger.warning(f"Cached index failed during calibration, rematch was necessary")
            elif not np.allclose(self.forward_log_moneyness, calibration_table[self.index_order,0]):
                self.index_order = None
                logger.warning(f"Cached index failed during calibration, rematch was necessary")

        if self.index_order is None:

            if self.sort_attempts < MAX_SORT_ATTEMPTS:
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
                if abs(candidate_fwm[closest_position] - fwm) > MATCH_TOLERANCE:
                    raise ValueError(
                        f"No model row within tolerance for (maturity={maturity}, "
                        f"fwm={fwm}); closest was {candidate_fwm[closest_position]}."
                    )

                index_order[i] = maturity_rows[closest_position]

            # noinspection bad-assignment
            self.index_order = np.asarray(index_order, dtype=np.int64)

        cos_prices = calibration_table[self.index_order,2]

        if calculate_iv:
            cos_iv = calibration_table[self.index_order,7]

        if scheme == 'plain_price':
            residuals = cos_prices - self.market_prices
        else:
            raise NotImplementedError(f'scheme {scheme} is not implemented')

        return residuals

    def calibrate(
            self,
            initial_spec: Specification,
            scheme: str = 'plain_price',
            ):

        if scheme not in ALLOWED_SCHEMES:
            raise ValueError(f'scheme {scheme} is not a valid scheme')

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
            logger.debug(f"Least squares failed with status {least_squares.status}.")
            raise RuntimeError("Failed to solve the calibration problem")

        solution.set_parameters(least_squares.x)

        return solution
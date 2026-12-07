import logging
import math

import numpy as np
import numpy.typing as npt

from components.processes.base import AffineProcess

logger = logging.getLogger(__name__)

class CosPricer:

    def __init__(
            self,
            integration_range: float = 6,
            number_terms: int = 2 ** 10
    ):
        self.integration_range = integration_range
        self.number_terms = number_terms
        logger.debug(f'Initializing CosPricer with integration range: {self.integration_range} and'
                     f' number of terms: {self.number_terms}')

    @staticmethod
    def _chi(k: int, a: float, b: float, c: float, d: float) -> npt.NDArray[np.float64]:
        part1:float = 1 / (1 + (k * math.pi / (b - a)) ** 2)
        part2:npt.NDArray[np.float64] = (
                np.cos(k * math.pi * (d - a) / (b - a)) * np.exp(d) -
                np.cos(k * math.pi * (c - a) / (b - a)) * np.exp(c) +
                k * math.pi / (b - a) * np.sin(k * math.pi * (d - a) / (b - a)) * np.exp(d) -
                k * math.pi / (b - a) * np.sin(k * math.pi * (c - a) / (b - a)) * np.exp(c)
        )

        return part1 * part2

    @staticmethod
    def _psi(
            k: npt.NDArray[np.int64],
            a: float,
            b: float,
            c: float,
            d: float,
    ) -> npt.NDArray[np.float64]:
        result = np.empty_like(k, dtype=np.float64)

        k_pi_over_range = k * math.pi / (b - a)

        # k = 0 term: integral of 1 over [c, d].
        result[k == 0] = d - c

        # k > 0 terms: closed-form sine integral.
        nonzero = k != 0
        result[nonzero] = (
                (np.sin(k_pi_over_range[nonzero] * (d - a)) -
                 np.sin(k_pi_over_range[nonzero] * (c - a))
                 ) / (k_pi_over_range[nonzero])
        )

        return result

    def _u_k(
            self,
            k: npt.NDArray[np.int64],
            a: float,
            b: float,
            call: bool = True,
    ) -> npt.NDArray[np.float64]:
        if call:
            return 2 / (b - a) * (self._chi(k, a, b, c=0, d=b) - self._psi(k, a, b, c=0, d=b))
        else:
            return - 2 / (b - a) * (self._chi(k, a, b, c=a, d=0) - self._psi(k, a, b, c=a, d=0))

    def price_european(
            self,
            affine_process: AffineProcess,
            strikes_per_maturity: list[npt.NDArray[np.float64]] | npt.NDArray[np.float64],
            maturities: list[float],
            call: bool = True,
    ) -> list[dict]:
        """Price European options via the COS method, vectorized over the series terms.

        Requires the process's `char_function` and `cos_vega_c_bar` to accept
        `u` as a 1-D array (element-wise evaluation) in addition to scalars.
        """
        riskfree = affine_process.get_riskfree_rate()
        starting_value = affine_process.get_starting_price()

        if isinstance(strikes_per_maturity, np.ndarray):
            strikes_seq = [strikes_per_maturity] * len(maturities)
        elif isinstance(strikes_per_maturity, (list, tuple)):
            if len(strikes_per_maturity) != len(maturities):
                raise ValueError("If submitting a strike grid per maturity, the number of strike grids must match"
                                 " the number of maturities.")
            strikes_seq = strikes_per_maturity
        else:
            raise TypeError("strikes_per_maturity must be an ndarray (shared grid) "
                            "or a list of ndarrays, one per maturity.")

        if any(m <= 0 for m in maturities):
            raise ValueError("maturities must be positive.")

        if any(len(k) == 0 or np.min(k) <= 0 for k in strikes_seq):
            raise ValueError("strikes_per_maturity must be non-empty, positive arrays.")

        k_vec = np.arange(self.number_terms)
        correction_vec = np.ones(self.number_terms)
        correction_vec[0] = 0.5

        output = []

        for strikes, maturity in zip(strikes_seq, maturities):

            log_moneyness = np.log(starting_value / strikes)

            a = - self.integration_range * math.sqrt(maturity)
            b = -a

            if not (np.min(log_moneyness) >= a and np.max(log_moneyness) < b):
                raise ValueError("The log moneyness grid was not fully between a and b.")

            u_vec = k_vec * math.pi / (b - a)

            # One vectorized characteristic-function evaluation per maturity.
            part1_vec = affine_process.char_function(u=u_vec, end_time=maturity)

            # Fourier coefficients, vectorized over k.
            part2_vec = self._u_k(k_vec, a, b, call=call)

            # Phase matrix: (number_terms, n_strikes).
            phase_matrix = np.outer(k_vec, log_moneyness - a) * math.pi / (b - a)
            part3_mat = np.exp(1j * phase_matrix)

            # Column-vector factors (number_terms, 1), broadcast against the phase matrix.
            factor = (correction_vec * part1_vec * part2_vec)[:, None]
            part4_vec = 1j * u_vec
            part5_vec = part4_vec ** 2 - part4_vec

            price_value = np.sum(factor * part3_mat, axis=0)
            delta_value = np.sum(factor * part4_vec[:, None] * part3_mat, axis=0)
            gamma_value = np.sum(factor * part5_vec[:, None] * part3_mat, axis=0)
            vega_value = np.sum(
                factor
                * np.asarray(
                    affine_process.cos_vega_c_bar(u=u_vec, end_time=maturity)
                )[:, None]
                * part3_mat,
                axis=0,
            )

            prices = strikes * math.exp(-riskfree * maturity) * np.real(price_value)
            deltas = strikes / starting_value * math.exp(-riskfree * maturity) * np.real(delta_value)
            gammas = strikes / (starting_value ** 2) * math.exp(-riskfree * maturity) * np.real(gamma_value)
            vegas = strikes * math.exp(-riskfree * maturity) * np.real(vega_value)

            result_dict = {
                "maturity": maturity,
                "strikes": strikes,
                "prices": prices,
                "deltas": deltas,
                "gammas": gammas,
                "vegas": vegas,
            }

            output.append(result_dict)

        return output
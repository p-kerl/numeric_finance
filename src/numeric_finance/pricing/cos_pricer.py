import logging
import math

import numpy as np
import numpy.typing as npt

from numeric_finance.components.processes.base import AffineProcess

logger = logging.getLogger(__name__)

class CosPricer:

    """
    The COS method for European Option valuation as described in Chapter 6 of Oosterlee & Grzelak (2020). Essentially,
    we substitute the density function by its Fourier cosine expansion. Advantages of the Fourier Cosine method is that
    Greeks are computed at essentially zero added numerical cost, and that we can find the prices at exact strikes.

    Attributes:
        integration_range (float): We use the simple integration range proposed in Remark 6.4.2 on page 179 of Oosterlee
            & Grzelak (2020). This is the recommended procedure when pricing multiple strikes simultaneously. The
            integration range is computed as -+ integration_range * sqrt(maturity).
        number_terms (float): The number of terms in the Fourier cosine expansion. Increasing this buys numerical
            accuracy at the cost of speed. It is recommended to choose some power of two.
    """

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
    def _chi(
            k: npt.NDArray[np.int64], a: float, b: float, c: float, d: float
    ) -> npt.NDArray[np.float64]:

        """
        The function chi in Equation (6.32) on page 172 of Oosterlee & Grzelak (2020), giving a part of the cosine series
            coefficient.

        Parameters:
            k (npt.NDArray[np.int64]): Array of indexes of the cosine expansion terms.
            a (float): Start of the cosine evaluation integral
            b (float): End of the cosine evaluation integral
            c (float): Start of the integration integral
            d (float): End of the integration integral

        Returns:
            npt.NDArray(np.float64): The  components of the coefficients for the cosine expansion terms, ordered by k.
        """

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

        """
        The function psi in Equation (6.33) on page 172 of Oosterlee & Grzelak (2020), giving a part of the cosine series
            coefficient.

        Parameters:
            k (npt.NDArray[np.int64]): Array of indexes of the cosine expansion terms.
            a (float): Start of the cosine evaluation integral
            b (float): End of the cosine evaluation integral
            c (float): Start of the integration integral
            d (float): End of the integration integral

        Returns:
            npt.NDArray(np.float64): The components of the coefficients for the cosine expansion terms, ordered by k.
        """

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

        """
        The functions H_call and H_put in Equations (6.34) and (6.35) on page 173 of Oosterlee & Grzelak (2020). These
        are the cosine series coefficients used in Equation (6.28) for calls and puts, respectively.

        Parameters:
            k (npt.NDArray[np.int64]): Array of indexes of the cosine expansion terms.
            a (float): Start of the cosine evaluation integral
            b (float): End of the cosine evaluation integral

        Returns:
            npt.NDArray(np.float64): The cosine series coefficients.
        """

        if call:
            return 2 / (b - a) * (self._chi(k, a, b, c=0, d=b) - self._psi(k, a, b, c=0, d=b))
        else:
            return - 2 / (b - a) * (self._chi(k, a, b, c=a, d=0) - self._psi(k, a, b, c=a, d=0))

    def price_european(
            self,
            affine_process: AffineProcess,
            maturities: list[float],
            strikes_per_maturity: list[npt.NDArray[np.float64]] | npt.NDArray[np.float64],
            call: bool = True,
    ) -> list[dict]:
        """
        The COS method for European option valuation. The core is an implementation of Equation (6.28) on page 171 of
        Oosterlee & Grzelak (2020), vectorized over all expansion terms to optimize runtime. We also implement the
        computation of the option Greeks Delta (6.36), Gamma (6.37) and Vega (8.56).

        Parameters:
            affine_process (AffineProcess): The stochastic process defining the underlying's dynamics. Supplies the
                characteristic funtion.
            maturities (list[float]): A list of maturities in years.
            strikes_per_maturity (list[npt.NDArray[np.float64]] | npt.NDArray[np.float64]): A list of strike arrays or a
                single arrays of strikes. If a list of strike arrays, the ith array is evaluated at the ith maturity. If
                a single array of strikes, this array is evaluated at every maturity.
            call (bool): Wether to generate call prices or put prices. Defaults to True, which generates call prices.

        Returns:
            A dict with length equal to the number of evaluated maturity/ strike combinations. The dict gives the
            maturity, strike, price, Delta, Gamma and Vega of a European option.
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
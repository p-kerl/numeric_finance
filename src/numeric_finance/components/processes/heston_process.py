import math
from dataclasses import dataclass
import numpy as np
import numpy.typing as npt

from numeric_finance.components.processes.base import AffineProcess
from numeric_finance.components.processes.cir_process import CirProcess

@dataclass
class HestonProcess(AffineProcess):

    """
    The Heston process is a stochastic volatility process. We deal with two stochastic differential equations. The stock
    price is driven by the equation

    dS(t) = riskfree * S(t)dt + sqrt(v(t))S(t)dW_x(t),

    while the volatility is driven by a square-root CIR process

    dv(t) = kappa * (v_bar - v(t)) + gamma * sqrt(v(t))dW_v(t),

    with W_x and W_v Wiener processes with correlation rho, and boundary conditions

    S(t_0) = s_zero = exp(x_zero), v(t_0) = v_zero.

    Attributes:
        riskfree (float): The riskfree rate.
        kappa (float): The speed of mean reversion. Must be nonnegative.
        v_bar (float): The long-term mean of the variance process. Must be non-negative.
        v_zero (float): The variance at time zero. Must be non-negative.
        gamma (float): The volatility of the variance process. Must be positive.
        rho (float): The correlation of W_x and W_v, with -1 <= rho <= 1.
        x_zero (float): The initial log price.
    """

    riskfree: float
    kappa: float
    v_bar: float
    v_zero: float
    gamma: float
    rho: float
    x_zero: float

    def __post_init__(self):

        self.cir_process = CirProcess(
            kappa=self.kappa,
            v_bar=self.v_bar,
            v_zero=self.v_zero,
            gamma=self.gamma,
        )
        self.s_zero = math.exp(self.x_zero)

    def get_dimension(self) -> int:
        return 1

    def get_starting_price(self) -> float:
        return self.s_zero

    def get_riskfree_rate(self) -> float:
        return self.riskfree

    def _function_d1(self, u: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        """
        The helper function D_1 as found in Oosterlee & Grzelak (2020), p. 248
        :param u: Same as in the characteristic function
        :return: A helper term
        """
        return np.sqrt(
            (self.kappa - self.gamma * self.rho * 1j * u) ** 2 +
            (u ** 2 + 1j * u) * self.gamma ** 2
        )

    def _function_g(self, u: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        """
                The helper function g as found in Oosterlee & Grzelak (2020), p. 248
                :param u: Same as in the characteristic function
                :return: A helper term
                """
        return (
                (self.kappa - self.gamma * self.rho * 1j * u - self._function_d1(u)) /
                (self.kappa - self.gamma * self.rho * 1j * u + self._function_d1(u))
        )

    def char_function(
            self, u: npt.ArrayLike, end_time: float, start_time: float = 0
    ) -> npt.NDArray[np.complex128]:
        """
        The characteristic function of the log return increment of the Heston process. We use the formulation as found
        in Oosterlee and Grzelak (2020), p.248.
        :param u: The frequency at which to evaluate the characteristic function.
        :param end_time: The time of maturity
        :param start_time: The time t_0, typically 0
        :return: CF values with the same shape as u
        """
        u = np.asarray(u, dtype = np.complex128)
        tau: float = end_time - start_time
        d1 = self._function_d1(u)
        g = self._function_g(u)

        part_1: npt.NDArray[np.complex128] = (
                1j * u * self.riskfree * tau +
                self.v_zero / self.gamma ** 2 * (1 - np.exp(-d1 * tau)) / (1 - g * np.exp(-d1 * tau)) *
                (self.kappa - 1j * self.rho * self.gamma * u - d1)
        )

        part_2: npt.NDArray[np.complex128] = (
                self.kappa * self.v_bar / self.gamma ** 2 *
                (
                        tau * (self.kappa - 1j * self.rho * self.gamma * u - d1) -
                        2 * np.log((1 - g * np.exp(-d1 * tau)) / (1 - g))
                )
        )

        return np.exp(part_1) * np.exp(part_2)

    def cos_vega_c_bar(
            self, u: npt.ArrayLike, end_time: float, start_time: float = 0
    ) -> npt.NDArray[np.complex128]:
        """
        The expression c_bar as found in Oosterlee & Grzelak (2020), p.249
        :param u: Frequency at which the characteristic function is evaluated
        :param end_time: Time of maturity
        :param start_time: Time t_0, typically 0
        :return: CF adjustment needed for COS calculation of vega.
        """
        u = np.asarray(u, dtype=np.complex128)
        tau: float = end_time - start_time
        d1 = self._function_d1(u)
        g = self._function_g(u)

        r_minus: npt.NDArray[np.complex128] = (
            1 / (self.gamma ** 2) * (self.kappa - self.gamma * self.rho * 1j * u - d1)
        )

        part1 = np.asarray((1 - np.exp(-d1 * tau))/ (1 - g * np.exp(-d1 * tau)), dtype=np.complex128)
        part2 = r_minus

        return part1 * part2
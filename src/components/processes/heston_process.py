import math
from dataclasses import dataclass
import numpy as np
import numpy.typing as npt

from components.processes.base import AffineProcess
from components.processes.cir_process import CirProcess

#TODO: reprogram the char function with numpy to ensure it can be vectorized

@dataclass
class HestonProcess(AffineProcess):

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
        return np.sqrt(
            (self.kappa - self.gamma * self.rho * 1j * u) ** 2 +
            (u ** 2 + 1j * u) * self.gamma ** 2
        )

    def _function_g(self, u: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        return (
                (self.kappa - self.gamma * self.rho * 1j * u - self._function_d1(u)) /
                (self.kappa - self.gamma * self.rho * 1j * u + self._function_d1(u))
        )

    def char_function(
            self, u: npt.ArrayLike, end_time: float, start_time: float = 0
    ) -> npt.NDArray[np.complex128]:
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
        u = np.asarray(u, dtype=np.complex128)
        tau: float = end_time - start_time
        d1 = self._function_d1(u)
        g = self._function_g(u)

        r_minus: npt.NDArray[np.complex128] = (
            1 / (2 * (.5 * self.gamma ** 2)) * (self.kappa - self.gamma * self.rho * 1j * u - d1)
        )

        part1 = np.asarray((1 - np.exp(-d1 * tau))/ (1 - g * np.exp(-d1 * tau)), dtype=np.complex128)
        part2 = r_minus

        return part1 * part2
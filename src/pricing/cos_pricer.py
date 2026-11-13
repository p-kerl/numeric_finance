import math

import numpy as np
import numpy.typing as npt

from components.instruments.pv_europeans import EuropeanOptionBase, EuropeanCall
from components.processes.base import AffineProcess


class CosPricer:

    def __init__(
            self,
            integration_range: float,
            number_terms: int
    ):

        self.integration_range = integration_range
        self.number_terms = number_terms

    @staticmethod
    def _chi(k: int, a: float, b: float, c: float, d: float) -> float:
        part1 = 1 / (1 + (k * math.pi / (b - a)) ** 2)
        part2 = (
                math.cos(k * math.pi * (d - a) / (b - a)) * math.exp(d) -
                math.cos(k * math.pi * (c - a) / (b - a)) * math.exp(c) +
                k * math.pi / (b - a) * math.sin(k * math.pi * (d - a) / (b - a)) * math.exp(d) -
                k * math.pi / (b - a) * math.sin(k * math.pi * (c - a) / (b - a)) * math.exp(c)
        )

        return part1 * part2

    @staticmethod
    def _psi(k: int, a: float, b: float, c: float, d: float) -> float:
        if k == 0:
            return d - c

        return (
                (math.sin(k * math.pi * (d - a) / (b - a)) -
                 math.sin(k * math.pi * (c - a) / (b - a))
                 ) * (b - a) / (k * math.pi)
        )

    def _u_k(self, k: int, a: float, b: float, call: bool = True):
        if call:
            return 2 / (b - a) * (self._chi(k, a, b, c=0, d=b) - self._psi(k, a, b, c=0, d=b))
        else:
            return - 2 / (b - a) * (self._chi(k, a, b, c=a, d=0) - self._psi(k, a, b, c=a, d=0))

    def price_european(
            self,
            affine_process: AffineProcess,
            strikes: npt.NDArray[np.float64],
            maturity: float,
            call: bool = True,
    ) -> dict:

        riskfree = affine_process.get_riskfree_rate()
        starting_value = affine_process.get_starting_price()

        log_moneyness = np.log(starting_value / strikes)

        a = - self.integration_range * math.sqrt(maturity)
        b = -a

        price_value = np.zeros(len(strikes), dtype="complex")
        delta_value = np.zeros(len(strikes), dtype="complex")
        gamma_value = np.zeros(len(strikes), dtype="complex")
        vega_value = np.zeros(len(strikes), dtype="complex")

        for k in range(self.number_terms):
            part1 = affine_process.char_function(
                u=k * math.pi / (b - a),
                end_time=maturity
            )

            part2 = self._u_k(k, a, b, call=call)

            part3 = np.exp(1j * k * math.pi * (log_moneyness - a) / (b - a))

            part4 = 1j * k * math.pi / (b - a)

            part5 = (part4 ** 2 - part4)

            correction = .5 if k == 0 else 1

            price_value += correction * part1 * part2 * part3
            delta_value += correction * part1 * part2 * part3 * part4
            gamma_value += correction * part1 * part2 * part3 * part5
            vega_value += (correction * part1 * part2 * part3 *
                           affine_process.cos_vega_c_bar(
                               u=k * math.pi / (b - a),
                               end_time= maturity
                           ))

        prices = strikes * math.exp(-riskfree * maturity) * np.real(price_value)
        deltas = strikes / starting_value * math.exp(-riskfree * maturity) * np.real(delta_value)
        gammas = strikes / (starting_value ** 2) * math.exp(-riskfree * maturity) * np.real(gamma_value)
        vegas = strikes * math.exp(-riskfree * maturity) * np.real(vega_value)

        return {
            "prices": prices,
            "deltas": deltas,
            "gammas": gammas,
            "vegas": vegas
        }

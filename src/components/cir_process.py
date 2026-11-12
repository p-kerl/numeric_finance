import logging
import math

import numpy as np
import numpy.random
import numpy.typing as npt

from dataclasses import dataclass

DEFAULT_RNG = np.random.default_rng(0)

logger = logging.getLogger(__name__)

@dataclass
class CirProcess:

    kappa:float
    v_bar:float
    v_zero:float
    gamma:float

    def __post_init__(self):
        logging.debug(
            f"Initiated CIR process with parameters kappa={self.kappa}; v_bar={self.v_bar}; v_zero={self.v_zero};"
            f" gamma={self.gamma}. Feller condition is {'' if self._check_feller_condition() else 'NOT '}"
            f"fulfilled."
        )
        pass

    def _check_feller_condition(self):
        feller_condition:bool = 2 * self.kappa * self.v_bar > self.gamma ** 2
        return feller_condition

    def _c_bar(self, t: float, s:float) -> float:
        return self.gamma ** 2 / (4 * self.kappa) * (1 - math.exp(-self.kappa * (t - s)))

    def _delta(self) -> float:
        return 4 * self.kappa * self.v_bar/ self.gamma ** 2

    def _kappa_bar(self, t:float, s:float, v_s:npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        part1 = 4 * self.kappa * math.exp(-self.kappa * (t - s))
        part2 = self.gamma ** 2 * (1 - math.exp(-self.kappa * (t - s)))

        return part1/part2 * v_s

    def exact_sim(
            self,
            maturity:float=1,
            n_sim=100000,
            n_times=1000,
            rng: numpy.random.Generator = DEFAULT_RNG
    ) -> npt.NDArray[np.float64]:

        delta_t = maturity/n_times

        paths = np.zeros((n_sim, n_times + 1))
        paths[:, 0] = self.v_zero

        for k in range(n_times):
            t = k * delta_t
            c_bar = self._c_bar(t + delta_t, t)
            kappa_bar = self._kappa_bar(t + delta_t, t, paths[:, k])

            v_t_plus_1 = c_bar * rng.noncentral_chisquare(df=self._delta(), nonc=kappa_bar, size=n_sim)

            paths[:, k + 1] = v_t_plus_1

        return paths
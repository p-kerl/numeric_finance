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

    """
    The Cox-Ingersoll-Ross process. It is the mean-reverting process driving the stochastic variance in the Heston
    model. For details, see Oosterlee and Grzelak (2020), "Mathematical Modeling and Computation in Finance", Chapter 8.
    """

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

        """
        If the Feller condition is satisfied, it will have only positive values, otherwise the process will reach
        value zero. This will lead to near-singular behavior at zero.
        :return: True if the Feller condition is satisfied, False otherwise.
        """

        feller_condition:bool = 2 * self.kappa * self.v_bar > self.gamma ** 2
        return feller_condition

    def _c_bar(self, t: float, s:float) -> float:

        """
        The function can be found on p.279 in Oosterlee and Grzelak (2020), "Mathematical Modeling and Computation
        in Finance".
        :param t: Time at discretization step.
        :param s: Time at previous discretization step.
        :return: The scale factor applied to the noncentral chi square distribution.
        """

        return self.gamma ** 2 / (4 * self.kappa) * (1 - math.exp(-self.kappa * (t - s)))

    def _delta(self) -> float:
        return 4 * self.kappa * self.v_bar/ self.gamma ** 2

    def _kappa_bar(self, t:float, s:float, v_s:npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        The function can be found on p.279 in Oosterlee and Grzelak (2020), "Mathematical Modeling and Computation
        in Finance".
        :param t: Time at discretization step.
        :param s: Time at previous discretization step.
        :param v_s: The value of the process at the previous discretization step.
        :return: The parameter of noncentrality of the noncentral chi square distribution.
        """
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

        """
        Simulation of the CIR process via sampling from the noncentral chi square distribution. The implementation
        follows Oosterlee and Grzelak (2020), Section 9.3.3
        :param maturity: The time up to which the process values are simulated
        :param n_sim: How many paths of the process get simulated.
        :param n_times: The resolution of the time grid.
        :param rng: A random number generator for the simulation.
        :return: An array of simulated paths of the process, of size (n_sim, n_times + 1).
        """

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
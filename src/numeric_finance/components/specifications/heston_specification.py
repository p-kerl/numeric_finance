import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import numpy.typing as npt

from numeric_finance.components.processes.base import AffineProcess
from numeric_finance.components.processes.heston_process import HestonProcess
from numeric_finance.components.specifications.base import Specification

# Ordered once, referenced everywhere. get/set/bounds all read from this list,
# so the encoding contract has exactly one home.
_PARAMETER_NAMES = ["kappa", "v_bar", "v_zero", "gamma", "rho"]

# Bounds expressed in model space, aligned with _PARAMETER_NAMES.
_LOWER_BOUNDS = np.array([1e-3, 1e-4, 1e-4, 1e-3, -0.999])
_UPPER_BOUNDS = np.array([15.0, 1.0, 4.0, 5.0, 0.999])


@dataclass
class HestonSpec(Specification):

    """
    Specifies the Heston process. The Heston process is a stochastic volatility process. We deal with two stochastic
        differential equations. The stock price is driven by the equation

    dS(t) = riskfree * S(t)dt + sqrt(v(t))S(t)dW_x(t),

    while the volatility is driven by a square-root CIR process

    dv(t) = kappa * (v_bar - v(t)) + gamma * sqrt(v(t))dW_v(t),

    with W_x and W_v Wiener processes with correlation rho, and boundary conditions

    S(t_0) = s_zero = exp(x_zero), v(t_0) = v_zero.

    Attributes:
        kappa (float): The speed of mean reversion. Must be in [0.001, 15].
        v_bar (float): The long-term mean of the variance process. Must be in [0.0001, 1].
        v_zero (float): The variance at time zero. Must be in [0.0001, 4].
        gamma (float): The volatility of the variance process. Must be in [0.001, 5].
        rho (float): The correlation of W_x and W_v, must be in [-0.999, 0.999].
    """

    kappa: float = 1.0
    v_bar: float = 0.04
    v_zero: float = 0.04
    gamma: float = 0.5
    rho: float = -0.7

    def __post_init__(self):
        # Cheap consistency guard: a spec constructed outside the bounds
        # would otherwise silently sabotage the optimizer's first probe.
        params = self.get_parameters()
        if np.any(params < _LOWER_BOUNDS) or np.any(params > _UPPER_BOUNDS):
            bad = {name: val for name, val in zip(_PARAMETER_NAMES, params)
                   if val < dict(zip(_PARAMETER_NAMES, _LOWER_BOUNDS))[name]
                   or val > dict(zip(_PARAMETER_NAMES, _UPPER_BOUNDS))[name]}
            raise ValueError(f"Initial parameters outside calibration bounds: {bad}")

    def get_process(self, riskfree: float = 0, start_value: float = 0) -> AffineProcess:

        """
        Creates the Heston process specified by the specification.
        :param riskfree: The riskfree interest rate.
        :param start_value: The current underlying price.
        :return: The Heston process.
        """

        return HestonProcess(
            riskfree=riskfree,
            kappa=self.kappa,
            v_bar=self.v_bar,
            v_zero=self.v_zero,
            gamma=self.gamma,
            rho=self.rho,
            x_zero=math.log(start_value),
        )

    def get_parameters(self) -> npt.NDArray[np.float64]:
        """
        :return: An array of Heston parameters kappa, v_bar, v_zero, gamma, rho
        """
        return np.array([self.kappa, self.v_bar, self.v_zero, self.gamma, self.rho])

    def set_parameters(self, parameters: npt.NDArray[np.float64]) -> None:
        """
        Setter used by the optimizer. Overwrites all five parameters in place.

        :param parameters: Array of five parameters, in order:
                           kappa, v_bar, v_zero, gamma, rho
        """
        if len(parameters) != len(_PARAMETER_NAMES):
            raise ValueError(
                f"HestonSpec expects {len(_PARAMETER_NAMES)} parameters, "
                f"received {len(parameters)}."
            )
        self.kappa = float(parameters[0])
        self.v_bar = float(parameters[1])
        self.v_zero = float(parameters[2])
        self.gamma = float(parameters[3])
        self.rho = float(parameters[4])

    def get_bounds(self) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Bounds in optimizer space (= model space for now), in parameter order."""
        return _LOWER_BOUNDS.copy(), _UPPER_BOUNDS.copy()

    def get_parameter_names(self) -> list[str]:
        return list(_PARAMETER_NAMES)

    def get_name(self) -> str:
        return "Heston_Specification"
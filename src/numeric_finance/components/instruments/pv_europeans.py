import numpy as np
from numpy import typing as npt

from numeric_finance.components.instruments.base import FinancialInstrument
from numeric_finance.components.processes.base import AffineProcess


class EuropeanOptionBase(FinancialInstrument):

    """
    A superclass for European Calls and Puts, which defines all attributes. The implementations of Calls and Puts
    only differ in the payoff function. This class should not be instantiated directly. Instead, instantiate either
    EuropeanCall or EuropeanPut.
    """

    def __init__(
            self,
            maturity: float,
            strike: float,
            underlying_process: AffineProcess
    ):

        self.strike = strike
        self._maturity = maturity
        self._underlying_process = underlying_process

        if self._underlying_process.get_dimension() != 1:
            raise ValueError("A European Option must have a single underlying!")

    def get_underlying_process(self) -> AffineProcess:
        return self._underlying_process

    def get_maturity(self) -> float:
        return self._maturity

    def set_maturity(self, maturity: float):
        self._maturity = maturity

    def get_pricing_methods(self) -> list[str]:
        return ["fft", "cos", "monte_carlo"]

    def payoff_function(self, terminal_value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        raise NotImplementedError

class EuropeanCall(EuropeanOptionBase):

    def payoff_function(self, terminal_value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:

        if terminal_value.ndim > 1:
            raise ValueError(f"Terminal value dimension must be 1, was {terminal_value.ndim}!")

        return np.maximum(terminal_value - self.strike, 0)

class EuropeanPut(EuropeanOptionBase):

    def payoff_function(self, terminal_value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:

        if terminal_value.ndim > 1:
            raise ValueError(f"Terminal value dimension must be 1, was {terminal_value.ndim}!")

        return np.maximum(self.strike - terminal_value, 0)
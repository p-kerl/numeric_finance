from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

from numeric_finance.components.processes.base import AffineProcess


class FinancialInstrument(ABC):

    """
    The abstract base class for all financial instruments. Mainly used to have a consistent interface for pricing
    methods to interact with.
    """

    @abstractmethod
    def get_underlying_process(self) -> AffineProcess:
        raise NotImplementedError

    @abstractmethod
    def set_maturity(self, maturity:float) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_maturity(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_pricing_methods(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def payoff_function(self, terminal_value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        raise NotImplementedError
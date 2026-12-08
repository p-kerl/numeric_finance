from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np
import numpy.typing as npt

from numeric_finance.components.processes.base import AffineProcess


class Specification(ABC):

    @abstractmethod
    def get_process(self, riskfree: float, start_value: float) -> AffineProcess:
        raise NotImplementedError()

    @abstractmethod
    def get_parameters(self) -> npt.NDArray[np.float64]:
        raise NotImplementedError()

    @abstractmethod
    def set_parameters(self, parameters: npt.NDArray[np.float64]) -> None:
        raise NotImplementedError()

    @abstractmethod
    def get_bounds(self) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        raise NotImplementedError()

    @abstractmethod
    def get_parameter_names(self) -> list[str]:
        raise NotImplementedError()

    @abstractmethod
    def get_name(self) -> str:
        raise NotImplementedError()
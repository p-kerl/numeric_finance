from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

#TODO: This structure will not work terribly well for multidimensional processes

class AffineProcess(ABC):

    """
    The abstract base class for all affine processes. For details on affine processes, see for example  Oosterlee and
    Grzelak (2020), "Mathematical Modeling and Computation in Finance", Chapter 7.
    """

    @abstractmethod
    def get_dimension(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_starting_price(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_riskfree_rate(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def char_function(
            self, u: npt.ArrayLike, end_time: float, start_time: float = 0
    ) -> npt.NDArray[np.complex128]:
        raise NotImplementedError

    @abstractmethod
    def cos_vega_c_bar(
            self, u: npt.ArrayLike, end_time: float, start_time: float = 0
    ) -> npt.NDArray[np.complex128]:
        raise NotImplementedError
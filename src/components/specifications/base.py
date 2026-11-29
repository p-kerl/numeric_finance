from abc import ABC, abstractmethod

from components.processes.base import AffineProcess


class Specification(ABC):

    @abstractmethod
    def get_process(self, riskfree: float) -> AffineProcess:
        raise NotImplementedError()
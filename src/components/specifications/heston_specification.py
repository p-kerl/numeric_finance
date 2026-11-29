import math
from dataclasses import dataclass

from components.processes.base import AffineProcess
from components.processes.heston_process import HestonProcess
from components.specifications.base import Specification


#TODO: Put actual default values in here!

@dataclass
class HestonSpec(Specification):

    kappa: float
    v_bar: float
    v_zero: float
    gamma: float
    rho: float

    def __post_init__(self):

        if self.kappa is None:
            self.kappa = 0
        if self.v_bar is None:
            self.v_bar = 0
        if self.v_zero is None:
            self.v_zero = 0
        if self.gamma is None:
            self.gamma = 0
        if self.rho is None:
            self.rho = 0

    def get_process(self, riskfree:float = 0, start_value:float = 0) -> AffineProcess:
        return HestonProcess(
            riskfree=riskfree,
            kappa=self.kappa,
            v_bar=self.v_bar,
            v_zero=self.v_zero,
            gamma=self.gamma,
            rho=self.rho,
            x_zero=math.log(start_value)
        )
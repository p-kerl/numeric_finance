"""
Exercise 8.7 (ported): Compute the option Greeks delta, gamma, and vega for the Heston model
by using the refactored CosPricer + HestonProcess and compare the results to the finite
difference approximations. Parameter values as in Example 8.4.1.

This is the runnable counterpart of the validated reference script: same parameters,
same strike grid, same FD setup — only the pricing stack is the new one.
"""
import copy
import math
import numpy as np
import matplotlib.pyplot as plt

from quantfinance.components.processes import HestonProcess
from quantfinance.pricing import CosPricer


def main():

    strikes = np.array([50 + 5 * x for x in range(21)])
    maturity = 1.0

    process = HestonProcess(
        x_zero=math.log(100),
        riskfree=0.0,
        kappa=1.5768,
        gamma=0.5751,
        v_bar=0.0398,
        v_zero=0.0175,
        rho=-0.5711,
    )

    pricer = CosPricer(integration_range=6, number_terms=2 ** 10)

    # single-maturity call: bare ndarray -> shared-grid branch, result unwrapped once
    cos_eval = pricer.price_european(process, strikes, [maturity], call=True)[0]

    _epsilon = 1e-2
    fd_eval = {}

    def price(process_to_price: HestonProcess) -> np.ndarray:
        return pricer.price_european(
            process_to_price, strikes, [maturity], call=True
        )[0]["prices"]

    base_prices = price(process)

    # delta / gamma: central FD on S0
    fd_process = copy.deepcopy(process)
    fd_process.s_zero = process.s_zero * (1 + _epsilon)
    fd_process.x_zero = math.log(fd_process.s_zero)
    fd_s_plus_prices = price(fd_process)

    fd_process = copy.deepcopy(process)
    fd_process.s_zero = process.s_zero * (1 - _epsilon)
    fd_process.x_zero = math.log(fd_process.s_zero)
    fd_s_minus_prices = price(fd_process)

    # vega: one-sided FD on v_zero
    fd_process = copy.deepcopy(process)
    fd_process.v_zero = process.v_zero * (1 + _epsilon)
    fd_v_plus_prices = price(fd_process)

    fd_eval["deltas"] = (fd_s_plus_prices - fd_s_minus_prices) / (2 * _epsilon * process.s_zero)
    fd_eval["gammas"] = (
        (fd_s_minus_prices + fd_s_plus_prices - 2 * base_prices)
        / (_epsilon * process.s_zero) ** 2
    )
    fd_eval["vegas"] = (fd_v_plus_prices - base_prices) / (_epsilon * process.v_zero)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)

    names = ["prices", "deltas", "gammas", "vegas"]

    for ax, name in zip(axes.flat, names):
        ax.plot(strikes, cos_eval[name], label="COS method", color="red", marker="o")
        if name != "prices":
            ax.plot(strikes, fd_eval[name], label="Finite differences", color="blue", marker="x")
        ax.set_title(name)
        ax.set_xlabel("Strike")
        ax.legend()

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
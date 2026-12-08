# numeric_finance: Numerical methods for finance

This package implements typical numerical operations in quantitative finance. The aim is to implement, for
common affine diffusion processes, three operations. Calibration under riskneutral measure, calibration under
physical measure, and Monte Carlo simulation.

I mostly follow Osterlee & Grzelak (2020), "Mathematical Modeling and Computation in Finance", and will reference this
quite commonly in the documentation.

## Current state
Note that this is **WORK IN PROGRESS**, and any and all features are subject to change. Currently, only calibration of
the Heston Process under $\mathbb{Q}$ and pricing via the COS method are implemented.

## Planned expansions
The following is planned to be implemented:

- Processes:
  - Merton
  - Bates
  - Kou
  - Variance Gamma
  - Normal Inverse Gaussian

- Calibration
  - Maximum-Likelihood calibration under $\mathbb{P}$ to intraday data.
  - If feasible, fitting dependence under $\mathbb{P}$, which would be of interest to pricing multi-underlying
    derivatives.

- Pricing & Risk Management
  - Monte Carlo Simulation of all processes.

## Installation

Clearly, this is not yet on PyPI. Just install it from GitHub if you want to try it.

## Project Layout

While the project is at an overall early stage of development, the layout of the project is already well planned. The
current setup of src/quantfinance is split into three parts.

- **Components** contains all objects which are mainly used to save attributes and supply methods. All processes are
defined here. All affine processes will also have a specification, which is the basic object used in fitting.

- **Fitting** contains the classes used in setting up and solving calibration problems.

- **Pricing** contains the classes used in setting up and solving pricing problems.

Some test scripts are included in /scripts. These show successful recovery of input parameters using the riskneutral
calibration, a validation of the COS Greeks against a finite difference computation, and a successful calibration to
AAPL options data. (The AAPL data is not supplied, a script for getting it via yfinance 
(https://pypi.org/project/yfinance/) is supplied in /scripts/data_acquisition).
The test scripts are largely AI-generated.


## Installation

Clearly, this is not yet on PyPI. Just install it from GitHub if you want to try it.

```bash
pip install numeric_finance @ git+https://github.com/p-kerl/numeric_finance.git
```

## Quickstart
Recover Heston parameters from a synthetic option chain:
```python
import numpy as np

from numeric_finance import HestonSpec, CosPricer, calibrate_riskneutral

# --- A "market" to calibrate to: Heston prices on a synthetic option chain ---
true_spec = HestonSpec(kappa=1.5, v_bar=0.04, v_zero=0.03, gamma=0.5, rho=-0.7)
pricer = CosPricer()

spot, riskfree, maturity = 100.0, 0.045, 0.5
forward = spot * np.exp(riskfree * maturity)
strikes = forward * np.exp(np.linspace(-0.3, 0.3, 15))

process = true_spec.get_process(riskfree=riskfree, start_value=spot)
calls = pricer.price_european(process, strikes_per_maturity=[strikes],
                               maturities=[maturity], call=True)[0]["prices"]
puts = pricer.price_european(process, strikes_per_maturity=[strikes],
                             maturities=[maturity], call=False)[0]["prices"]

# keep OTM quotes: calls above the forward, puts below
otm = strikes >= forward
chain_prices = np.array(np.where(otm, calls, puts), dtype= np.float64)

# --- Calibrate from an (intentionally wrong) initial guess ---
fitted = calibrate_riskneutral(
    specification=HestonSpec(kappa=1.0, v_bar=0.05, v_zero=0.05, gamma=0.4, rho=-0.4),
    starting_price=spot,
    riskfree=riskfree,
    strikes=strikes,
    maturities=np.full_like(strikes, maturity),
    mid_prices=chain_prices,
    call_bools=otm,
)

for name, p, t in zip(fitted.get_parameter_names(), fitted.get_parameters(), [1.5, 0.04, 0.03, 0.5, -0.7]):
    print(f"{name:>6}: {p:.4f}   (true {t})")
```




## License

    Copyright (C) 2026  Patrick Kerl

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
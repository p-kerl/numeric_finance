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
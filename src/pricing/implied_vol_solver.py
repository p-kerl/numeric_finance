import math
import scipy as sp


class ImpliedVolSolver:
    """
    Solves for the Black-Scholes implied volatility of a single quoted option price.

    The instance holds only the parameters fixed across a calibration snapshot:
    option style, underlying price, risk-free rate, and the volatility bracket.
    All per-quote quantities (strike, maturity, price) are passed explicitly
    to the solve call, so no state can leak between invocations.
    """

    def __init__(
            self,
            call: bool,
            underlying_price: float,
            riskfree: float,
            min_vol: float = 1e-4,
            max_vol: float = 5.0,
    ) -> None:
        self.call = call
        self.underlying_price = underlying_price
        self.riskfree = riskfree
        self.min_vol = min_vol
        self.max_vol = max_vol

    def bs_price(
            self,
            sigma: float,
            strike: float,
            maturity: float,
    ) -> float:

        d1 = ((math.log(self.underlying_price / strike)
               + (self.riskfree + sigma ** 2 / 2) * maturity)
              / (sigma * math.sqrt(maturity)))
        d2 = d1 - sigma * math.sqrt(maturity)

        if self.call:
            return (self.underlying_price * sp.stats.norm.cdf(d1)
                    - strike * math.exp(-self.riskfree * maturity) * sp.stats.norm.cdf(d2))
        else:
            return (- self.underlying_price * sp.stats.norm.cdf(-d1)
                    + strike * math.exp(-self.riskfree * maturity) * sp.stats.norm.cdf(-d2))

    def _implied_vola_identity(
            self,
            sigma: float,
            strike: float,
            maturity: float,
            price: float,
    ) -> float:
        return self.bs_price(sigma, strike, maturity) - price

    def get_implied_vol_brent(
            self,
            strike: float,
            maturity: float,
            price: float,
    ) -> float:

        identity = lambda sigma: self._implied_vola_identity(sigma, strike, maturity, price)

        if identity(self.min_vol) >= 0:   # price <= intrinsic → no vol solves this
            return float('nan')
        if identity(self.max_vol) <= 0:   # price too high even at max_vol
            return float('nan')

        return float(sp.optimize.brentq(identity, self.min_vol, self.max_vol))
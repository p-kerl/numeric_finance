import numpy as np

from components.processes.base import AffineProcess
from pricing.cos_pricer import CosPricer

import numpy.typing as npt

from pricing.implied_vol_solver import ImpliedVolSolver


class CosUtils:

    def __init__(
            self,
            cos_pricer: CosPricer,
    ) -> None:
        self.cos_pricer = cos_pricer

    @staticmethod
    def _table_maker(
            pricer_output: list[dict],
            risk_free_rate: float,
            starting_price: float,
            call: bool = True
    ) -> npt.NDArray[np.float64]:
        if len(pricer_output) == 0:
            raise ValueError("Pricer output is empty.")

        if any(sorted(d.keys()) != ["maturity", "strikes", "prices", "deltas", "gammas", "vegas"] for d in pricer_output):
            raise ValueError("Could not read pricer output.")

        iv_solver = ImpliedVolSolver(
            call=call,
            underlying_price=starting_price,
            riskfree=risk_free_rate,
        )

        table = np.zeros(shape=(sum(len(d["strikes"]) for d in pricer_output), 8))

        counter = 0

        for d in pricer_output:
            maturity = d["maturity"]
            strikes = d["strikes"]
            prices = d["prices"]
            deltas = d["deltas"]
            gammas = d["gammas"]
            vegas = d["vegas"]

            for i in range (len(strikes)):

                fw_log_moneyness: float= np.log(np.exp(- risk_free_rate * maturity) * strikes[i]/starting_price)

                implied_volatility = iv_solver.get_implied_vol_brent(
                    strike=strikes[i],
                    maturity=maturity,
                    price=prices[i],
                )

                table[counter, :] = [
                    fw_log_moneyness,
                    maturity,
                    prices[i],
                    deltas[i],
                    gammas[i],
                    vegas[i],
                    implied_volatility,
                    call
                ]

                counter += 1

        return table

    def get_calibration_table(
            self,
            affine_process: AffineProcess,
            strikes_per_maturity: list[npt.NDArray[np.float64]] | npt.NDArray[np.float64],
            maturities: list[float],
    ) -> npt.NDArray[np.float64]:
        """
        Create a table with calibration points for some affine process. The output has one row for each strike/ maturity
         pair. It has 8 columns.

        The first column is the forward log-moneyness, the second column is the maturity, the
         third the price, the fourth the gamma, the fifth the delta, the sixth the vega and the seventh the implied
         BS-volatility, and the eighth denotes if the row was computed from call or put prices (with 1 denoting call).

        :param affine_process: The affine process of interest.
        :param strikes_per_maturity: Either a list of arrays of strikes, which corresponds to a separate grid for each
        maturity, or an array, which corresponds to the same strike grid for each maturity.
        :param maturities: The maturities of interest, given as a list.
        """

        risk_free_rate = affine_process.get_riskfree_rate()
        starting_price = affine_process.get_starting_price()

        pricer_output_calls = self.cos_pricer.price_european(
            affine_process=affine_process,
            strikes_per_maturity=strikes_per_maturity,
            maturities=maturities,
            call=True,
        )

        pricer_output_puts = self.cos_pricer.price_european(
            affine_process=affine_process,
            strikes_per_maturity=strikes_per_maturity,
            maturities=maturities,
            call=False,
        )

        table_calls = self._table_maker(pricer_output_calls, risk_free_rate, starting_price, call=True)
        table_puts = self._table_maker(pricer_output_puts, risk_free_rate, starting_price, call=False)

        # Put call comparison -> Make put table call table too, compare

        # Final merge -> If calls OTM, keep call rows, else use put rows

        # Output
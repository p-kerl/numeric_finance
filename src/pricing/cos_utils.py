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
            call: bool = True,
            calculate_implied_vol: bool = False,
    ) -> npt.NDArray[np.float64]:
        if len(pricer_output) == 0:
            raise ValueError("Pricer output is empty.")

        expected = {"maturity", "strikes", "prices", "deltas", "gammas", "vegas"}
        if any(set(d.keys()) != expected for d in pricer_output):
            raise ValueError("Could not read pricer output.")

        if calculate_implied_vol:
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

                if calculate_implied_vol:
                    implied_volatility = iv_solver.get_implied_vol_brent(
                        strike=strikes[i],
                        maturity=maturity,
                        price=prices[i],
                    )
                else:
                    implied_volatility = float("nan")

                table[counter, :] = [
                    fw_log_moneyness,
                    maturity,
                    prices[i],
                    deltas[i],
                    gammas[i],
                    vegas[i],
                    call,
                    implied_volatility,
                ]

                counter += 1

        return table

    @staticmethod
    def _call_to_put(
        call_price:npt.NDArray[np.float64],
        fw_log_moneyness:npt.NDArray[np.float64],
        starting_price:float
    ) -> npt.NDArray[np.float64]:
        put_price = call_price - starting_price * (np.exp(fw_log_moneyness) - 1)
        return put_price

    def get_calibration_table(
            self,
            affine_process: AffineProcess,
            strikes_per_maturity: list[npt.NDArray[np.float64]] | npt.NDArray[np.float64],
            maturities: list[float],
            calculate_implied_vol: bool = False,
            use_only_call_side: bool = True,
    ) -> npt.NDArray[np.float64]:
        """
        Create a table with calibration points for some affine process. The output has one row for each strike/ maturity
         pair. It has 8 columns.

        The first column is the forward log-moneyness, the second column is the maturity, the
         third the price, the fourth the delta, the fifth the gamma, the sixth the vega and the seventh a call indicator.
        The eighth column is optional and gives the implied volatility.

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
        table_calls = self._table_maker(
            pricer_output_calls,
            risk_free_rate,
            starting_price,
            call=True,
            calculate_implied_vol=calculate_implied_vol,
        )

        if not use_only_call_side:
            pricer_output_puts = self.cos_pricer.price_european(
                affine_process=affine_process,
                strikes_per_maturity=strikes_per_maturity,
                maturities=maturities,
                call=False,
            )
            table_puts = self._table_maker(
                pricer_output_puts,
                risk_free_rate,
                starting_price,
                call=False,
                calculate_implied_vol=calculate_implied_vol,
            )

            call_implied_put_prices = self._call_to_put(
                call_price=table_calls[: 2],
                fw_log_moneyness=table_calls[: 0],
                starting_price=starting_price,
            )

            if max(abs(call_implied_put_prices - table_puts[: 2])) > 1e-6:
                print("[WARN] Put call parity was violated") #Replace this later when threading logging through

        # Final merge -> If calls OTM, keep call rows, else use put rows

        # Output
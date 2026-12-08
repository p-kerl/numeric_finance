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
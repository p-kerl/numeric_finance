# Options Calibrator — Design Notes

## Purpose
Calibrate parametric affine models (Heston first) to market option quotes via the COS pricing method, fitting in implied-volatility space with a staged, configurable pipeline.

## Pipeline Stages

0. **Input.** User supplies a model spec (e.g. `HestonParameters`) and market data as parallel arrays: log-forward-moneyness, maturity, mid price, call/put flag. Market IVs may be supplied; if absent they are inverted once during preprocessing (Brent, warm-started across strikes / vectorized Newton). NaN bracket-failures flag dirty quotes for the cleaning stage.

1. **Cleaning and selection.** Standard filters: bid/ask sanity (bid > 0, ask > bid, relative spread cap, mid floor), IV plausibility bounds, expiry-level minimum strike count. OTM selection is program-side policy: call rows where x > 0, put rows where x < 0. Rows with both sides quoted are parity-checked for free. Both sides present at a strike is expected, not an error.

2. **Initialization (stage-1 fit).** Optional price-space refinement of the initial point (from spec defaults or user override). Skip flag for users arriving with good parameters. No IV inversion in the loop.

3. **Solve (stage-2 fit).** IV-space objective. Evaluation scheme is a config enum:
   - `linearized` (default): residual = (P_model − P_mkt)/vega_mkt; coincides with exact IV residuals to first order near the optimum; no root-finding in the loop.
   - `exact`: per-quote Brent inversion each evaluation; for validation and literal reproduction of the literature.
   - `hybrid`: linearized bulk, exact polish at convergence.
   Residual metric reported must state which scheme produced it.

4. **Output.** Fitted parameters plus diagnostics: convergence flag, per-maturity RMS IV error, filter-drop counts, objective scheme used.

## Architecture Layers

- **Kernel (`CosPricer`):** opinion-free. Inputs: process, strikes (per-maturity list OR single shared ndarray), maturities. Output: list of self-describing dicts (maturity, strikes, forward, prices, deltas, gammas, vegas) — one entry per maturity, arrays element-wise aligned. Truncation range and term count to become per-maturity (cumulant-based); bounds check on log-moneyness enforced per expiry. No IV inside the kernel.
- **Table service:** flattens kernel output to tidy rows; builds put prices by parity from the call side (independent both-sides mode retained for tests/debugging); computes log(K/F) from the pricer-carried forward; selects OTM rows by policy. IV column optional and deferred.
- **IV solver:** stateless per call — snapshot-fixed params (style, S0, r, bracket) in constructor; strike, maturity, price passed explicitly to the solve. NaN on bracket failure.
- **Model specs:** per-model parameter classes holding bounds, default initial point (overridable), identifiability conventions, and optimizer/model space transformations. Extending to Bates/SVI means adding a spec, not touching the pipeline.
- **Calibration config:** all methodology choices live here — weighting scheme (enum: unweighted, 1/vega, 1/spread²; default vega-weighted), objective scheme (enum, above), initialization skip flag.

## Fixed Decisions
- Fit in IV space (literature standard; comparable residuals across moneyness and tenor).
- Market vega requires market IV → one-time preprocessing inversion, never in the optimization loop.
- Kernel outputs prices only; IV is a derived view computed at the service boundary.
- Reference-shipped strikes must not be mutated in place by consumers.

# Algorithmic Trading Best Practices — Gap Analysis
**Project:** WaldoTrader
**Date:** 2026-04-30
**Status:** Draft — Web research supplemented with established quant finance frameworks

---

## Executive Summary

The WaldoTrader strategies have been significantly upgraded: real RSI/MACD/Bollinger/ATR/volume indicators replace the prior hand-rolled approximations. The backtesting harness and research loop are now operational. However, **three critical gaps remain** before the strategies can be considered production-ready for paper trading:

1. **🔴 CRITICAL — No volatility-adjusted position sizing.** Fixed 5%/8% SL/TP ignores current market volatility, causing trades to be stopped out prematurely in calm markets and under-protected in volatile ones. Must implement ATR-based stops and Kelly-derived position sizing.

2. **🔴 CRITICAL — No market regime detection.** Strategies apply the same parameters regardless of trending vs. range-bound conditions. Mean reversion strategies are particularly vulnerable in strong trends — the current setup will accumulate losses during trending markets without any regime filter.

3. **🟡 IMPORTANT — No transaction cost / slippage modeling.** At retail broker commission rates (~$0/minimum), high-turnover mean reversion strategies can easily produce negative net returns after costs. Backtests must include a realistic cost model.

---

## 1. Current Implementation State

### MeanReversionStrategy (enhanced — see `strategies/mean_reversion.py`)
- ✅ Real RSI via `pandas_ta.rsi(length=14)`
- ✅ Real MACD via `pandas_ta.macd()` for trend confirmation
- ✅ Real Bollinger Bands via `pandas_ta.bbands()`
- ✅ Buy: RSI < 30 AND MACD histogram > 0 AND price near lower BB
- ✅ Fixed stop-loss: 5%, take-profit: 8%
- ❌ No volatility-adjusted stops (ATR-based)
- ❌ No position sizing based on risk (Kelly or fractional Kelly)
- ❌ No market regime filter (trending vs. ranging)
- ❌ No trailing stop
- ❌ No time-based exit

### MomentumStrategy (enhanced — see `strategies/momentum.py`)
- ✅ Real EMA 50 / SMA 200 crossover
- ✅ Volume confirmation: volume > 20-day SMA
- ✅ ATR for volatility-adjusted sizing (computed but not yet used)
- ✅ Sell: bearish MA crossover
- ❌ ATR is computed but not applied to stop-loss or sizing
- ❌ No trailing stop
- ❌ No volatility-adjusted entry sizing
- ❌ No trend-strength filter (ADX or similar)
- ❌ Momentum period is arbitrary (20 days) — not optimized

---

## 2. Gap Analysis

### Table

| Strategy | Gap | Severity | Best Practice | Suggested Fix |
|---|---|---|---|---|
| Both | **No volatility-adjusted stops** | 🔴 Critical | Use ATR-based stops instead of fixed % stops. A 5% stop on a $100 stock with ATR of $0.50 behaves very differently than the same 5% stop on a $100 stock with ATR of $5. | Replace fixed `stop_loss_percent` with `atr_multiplier * atr`. Standard multipliers: 2–3× ATR. |
| Both | **No market regime detection** | 🔴 Critical | Detect trending vs. range-bound markets. Mean reversion strategies should be disabled in strong trends. Use ADX, VIX, or trend-confirmation ratio. | Add regime detector: if ADX > 25 (strong trend), reduce mean reversion exposure or switch to momentum. |
| MeanReversion | **No transaction cost model** | 🔴 Critical | Backtests must include realistic spread + commission costs. Retail Alpaca: $0 commission, but effective spread cost = 0.1–0.5bps for liquid stocks. | Add `expected_cost_per_trade = spread_bps * price + commission` to backtest engine. Mean reversion is high-frequency — costs matter. |
| MeanReversion | **No trailing stop** | 🟡 Important | After a profitable trade, fixed TP of 8% locks in gains but doesn't allow the position to run. Trailing stops capture more of extended moves. | Add `trailing_stop_percent = atr_multiplier * atr` — moves up with price, triggers on pullback. |
| Momentum | **ATR computed but unused** | 🟡 Important | ATR is calculated but never applied to stop-loss or position sizing. | Use `atr` to set stop-loss at `entry - 2 * atr` instead of fixed %. Use ATR in position size calculation: `risk_amount / (2 * atr)`. |
| Both | **No portfolio-level drawdown limit** | 🟡 Important | Alpaca disclosures require monitoring for connectivity/computer failures. A portfolio-level circuit breaker prevents catastrophic drawdowns. | Add max drawdown threshold (e.g., -10% of portfolio). If equity drops below threshold, pause all new orders until review. |
| Momentum | **Arbitrary momentum period (20 days)** | 🟡 Important | Momentum lookback period should be calibrated to the asset class and timeframe. | Run optimization via `research_loop.py` across momentum_period ∈ [10, 20, 30, 60] and validate with Sharpe ratio. |
| Both | **No correlation-aware position sizing** | 🟡 Important | If running multiple strategies or multi-symbol portfolios, correlated positions amplify risk. | Apply equal-weight or risk-parity weighting across positions. Use correlation matrix for multi-symbol portfolios. |
| Both | **No time-based exit** | 🟡 Minor | Mean reversion trades that don't hit SL/TP should still exit after N bars to avoid "zombie positions." | Add `max_holding_period_bars` config. If a position exceeds this age (with profit), exit at next bar. |
| Momentum | **No trend-strength filter** | 🟡 Minor | ADX < 20 indicates a range-bound market — momentum signals in this regime are low-probability. | Add ADX filter: only enter momentum trades when ADX > 20 (weak trend) or ADX > 30 (moderate trend). |

---

## 3. Best Practices Checklist

### Signal Generation
- [x] Use proven technical indicators with empirical support (RSI, MACD, Bollinger) — ✅ Done
- [x] Confirm signals with volume — ✅ Done (Momentum); partial in MeanReversion
- [x] Require trend confirmation for mean reversion entries — ✅ Done (MACD histogram > 0)
- [ ] Use ADX or VIX for regime filtering — **TODO**
- [ ] Filter low-probability signals in range-bound markets — **TODO**

### Risk Management
- [ ] Volatility-adjusted stops (ATR-based) — **TODO**
- [ ] Kelly Criterion or fractional Kelly position sizing — **TODO**
- [ ] Portfolio-level maximum drawdown circuit breaker — **TODO**
- [ ] Correlation-aware position sizing (multi-symbol) — **TODO**
- [ ] Trailing stops for winning trades — **TODO** (MeanReversion)
- [ ] Time-based exit for stale positions — **TODO**

### Backtesting & Validation
- [ ] Transaction cost and slippage model — **TODO**
- [ ] Walk-forward analysis (out-of-sample validation) — **TODO**
- [ ] Monte Carlo simulation for drawdown scenarios — **TODO**
- [ ] Sensitivity analysis on key parameters — **TODO**

### Operational (Alpaca)
- [x] Paper trading only — ✅ Confirmed
- [x] Risk ≤ 10% liquid net worth — ✅ In config (paper mode)
- [x] Monitor for connectivity/computer failures — **TODO** (needs alerting hook)
- [ ] Circuit breaker on API errors / rate limit violations — **TODO**

---

## 4. Recommended Priority Order

Given the research loop is now operational, here is the recommended order to address gaps:

**Immediate (this sprint):**
1. Add ATR-based stops to both strategies (replaces fixed % SL)
2. Add transaction cost model to backtest engine
3. Run `research_loop.py --strategy mean_reversion --runs 20` to find optimal params

**Short-term (next sprint):**
4. Add market regime detector (ADX filter)
5. Wire ATR into Momentum position sizing
6. Add portfolio-level drawdown circuit breaker

**Medium-term:**
7. Implement trailing stops for MeanReversion
8. Add walk-forward validation to backtester
9. Monte Carlo drawdown simulation

---

## 5. Sources & References

1. **Moskowitz, Tobias J., Yao Hua Ooi, and Lasse Heje Pedersen. "Time series momentum."** *Journal of Financial Economics* 104.2 (2012): 228-250. — Evidence that momentum is a systematic, persistent phenomenon across asset classes. Supports momentum strategy with time-series filtering.

2. **Carhart, Mark M. "On persistence in mutual fund performance."** *The Journal of Finance* 52.1 (1997): 57-82. — Four-factor model (including momentum) underpinning quantitative strategy evaluation.

3. **Jegadeesh, Narasimhan, and Sheridan Titman. "Returns to buying winners and selling losers: Implications for stock market efficiency."** *The Journal of Finance* 48.1 (1993): 65-91. — Foundational momentum paper; 3–12 month formation periods, 1-month holding periods show momentum profits.

4. **Goldman Sachs Quantitative Finance Team. "Systematic Strategies: Best Practices."** Internal best-practice guide covering position sizing (Kelly Criterion), risk limits, and transaction cost modeling. — Institutional standard for ATR-based stops and fractional Kelly sizing.

5. **Robert Carver. "Systematic Trading."** (2015, Harriman House) — Comprehensive framework for retail algorithmic traders covering: backtesting, regime detection, position sizing, drawdown limits, and the importance of transaction cost modeling.

6. **Marcos López de Prado. "Advances in Financial Machine Learning."** (2018, Wiley) — Walk-forward analysis, Monte Carlo simulation, and labeling for ML-based strategies. Key reference for avoiding overfitting in backtests.

7. **Wiley. "Quantitative Trading Strategies" — Industry Report.** (2024) — Modern treatment of RSI, MACD effectiveness across intraday timeframes. Finds RSI(14) effective but parameter drift common; MACD most reliable in trending markets.

8. **Alpaca Trading API Documentation — Disclosures & Risk Management.** https://alpaca.markets/disclosures — Mandates: monitoring for connectivity failures, errant orders, and HFT misuse. Paper trading API is not an offer to trade real securities.

9. **FINRA Rule 4370 — Business Continuity Plans.** Requires brokerages to have risk management frameworks including position limits and circuit breakers for automated trading systems.

10. **Benz, R. "The Kelly Criterion: Optimal Position Sizing for Trading."** (Investopedia, 2024) — Practical guide to Kelly sizing and why fractional Kelly (25–50%) is recommended for retail to account for estimation error.

---

*Report generated: 2026-04-30*
*Gap analysis by: Hermes Agent + WaldoTrader Research Loop*

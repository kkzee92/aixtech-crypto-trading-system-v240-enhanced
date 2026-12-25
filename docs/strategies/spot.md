# Spot Asset Class Strategies (Enhanced v240)

**Focus**: Capital preservation with moderate multi-horizon multi-factor trend and mean-reversion exposure, regime-aware. Incorporates StochRSI and VWAP proxy for better confluence.

## Primary Approaches
1. **Multi-Horizon Multi-Factor Trend Following**
   - EMA crossovers across short (12/26), mid (26/50) and longer (50/100) horizons.
   - MACD histogram + StochRSI confirmation, Bollinger position, ADX-proxy strength, VWAP alignment.
   - Volume confirmation and ATR-based volatility filter.
   - Regime detection: only full size in confirmed trending regimes with horizon + indicator alignment and above-VWAP.
   - Size scaled by volatility, confidence, and confluence.

2. **Mean Reversion**
   - RSI extremes (<28 / >72) + StochRSI extremes + Bollinger band touch only in ranging regimes (low EMA spread, low ADX).
   - Smaller size than trend trades; multi-factor confirmation and low volatility preference.

3. **DCA / Accumulation**
   - Time- or volatility-based regular buys for long-term holdings.
   - Hard max allocation per asset; pause on high anomaly.

## Risk Controls
- Max position: 3% of equity per asset (stricter on high vol/anomaly).
- Daily loss limit triggers kill switch.
- Volume, liquidity, and regime filters.
- Multi-horizon + multi-factor confluence required for larger sizes.
- Anomaly score gating (reject >0.62, reduce >0.4).

## Notes
Simplest entry point. Start here for paper trading. Strategies are educational proxies only.

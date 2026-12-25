"""Signal Layer: Asset-class aware multi-factor adaptive signal generation (educational v240).

Supports multi-horizon trend (EMA), momentum (MACD/StochRSI), volatility (Bollinger/ATR), regime (ADX-proxy), VWAP proxy, mean-reversion.
All signals are suggestions only — must pass RiskGate. Enhanced confluence and asset-class specific rules.
"""
from typing import Dict, Any, List
import numpy as np

class SignalGenerator:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.rsi_period = self.config.get("rsi_period", 14)
        self.ema_fast = self.config.get("ema_fast", 12)
        self.ema_slow = self.config.get("ema_slow", 26)
        self.ema_long = self.config.get("ema_long", 50)
        self.ema_very_long = self.config.get("ema_very_long", 100)
        self.bb_period = self.config.get("bb_period", 20)
        self.stoch_period = self.config.get("stoch_period", 14)

    def _rsi(self, closes: List[float], period: int = 14) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes[-period-1:])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains) if np.any(gains) else 0
        avg_loss = np.mean(losses) if np.any(losses) else 1e-8
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _ema(self, closes: List[float], period: int) -> float:
        if len(closes) < period:
            return closes[-1] if closes else 0.0
        k = 2 / (period + 1)
        ema = closes[0]
        for price in closes[1:]:
            ema = price * k + ema * (1 - k)
        return ema

    def _macd(self, closes: List[float]) -> Dict[str, float]:
        ema12 = self._ema(closes, 12)
        ema26 = self._ema(closes, 26)
        macd_line = ema12 - ema26
        # Simplified signal line
        signal = self._ema([macd_line] * 9, 9)
        return {"macd": macd_line, "signal": signal, "hist": macd_line - signal}

    def _bollinger(self, closes: List[float], period: int = 20) -> Dict[str, float]:
        if len(closes) < period:
            return {"upper": closes[-1]*1.02, "middle": closes[-1], "lower": closes[-1]*0.98}
        window = closes[-period:]
        middle = np.mean(window)
        std = np.std(window) or 1e-8
        return {"upper": middle + 2*std, "middle": middle, "lower": middle - 2*std}

    def _stoch_rsi(self, closes: List[float], period: int = 14) -> float:
        """Stochastic RSI proxy (0-100)."""
        if len(closes) < period * 2:
            return 50.0
        rsi_vals = []
        for i in range(period, len(closes)):
            rsi_vals.append(self._rsi(closes[:i+1], period))
        if not rsi_vals:
            return 50.0
        recent = rsi_vals[-period:]
        min_rsi = min(recent)
        max_rsi = max(recent)
        if max_rsi == min_rsi:
            return 50.0
        return 100 * (rsi_vals[-1] - min_rsi) / (max_rsi - min_rsi)

    def _vwap_proxy(self, ohlcv: List) -> float:
        """Simple VWAP proxy using typical price * volume."""
        if len(ohlcv) < 20:
            return ohlcv[-1][4] if ohlcv else 0.0
        typical = [(c[2] + c[3] + c[4]) / 3 for c in ohlcv[-20:]]
        vols = [c[5] for c in ohlcv[-20:]]
        total_vol = sum(vols) or 1
        return sum(t * v for t, v in zip(typical, vols)) / total_vol

    def _adx_proxy(self, ohlcv: List, period: int = 14) -> float:
        if len(ohlcv) < period + 1:
            return 20.0
        plus_dm, minus_dm, trs = [], [], []
        for i in range(1, min(period+1, len(ohlcv))):
            high, low, prev_high, prev_low, prev_close = ohlcv[-i][2], ohlcv[-i][3], ohlcv[-i-1][2], ohlcv[-i-1][3], ohlcv[-i-1][4]
            up_move = high - prev_high
            down_move = prev_low - low
            plus_dm.append(up_move if up_move > down_move and up_move > 0 else 0)
            minus_dm.append(down_move if down_move > up_move and down_move > 0 else 0)
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(tr)
        atr = np.mean(trs) or 1e-8
        plus_di = 100 * np.mean(plus_dm) / atr
        minus_di = 100 * np.mean(minus_dm) / atr
        dx = abs(plus_di - minus_di) / (plus_di + minus_di + 1e-8) * 100
        return min(60.0, dx)

    def _atr_proxy(self, ohlcv: List, period: int = 14) -> float:
        if len(ohlcv) < period + 1:
            return 0.0
        trs = []
        for i in range(1, min(period+1, len(ohlcv))):
            high, low, prev_close = ohlcv[-i][2], ohlcv[-i][3], ohlcv[-i-1][4]
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            trs.append(tr)
        return np.mean(trs) if trs else 0.0

    def generate(self, market_data: Dict[str, Any], asset_class: str = "spot") -> Dict[str, Any]:
        ohlcv = market_data.get("ohlcv", [])
        if len(ohlcv) < 60:
            return {
                "action": "hold",
                "confidence": 0.0,
                "size_suggestion": 0.0,
                "reason": "Insufficient data",
                "asset_class": asset_class,
                "regime": "unknown"
            }

        closes = [c[4] for c in ohlcv]
        volumes = [c[5] for c in ohlcv]
        rsi = self._rsi(closes, self.rsi_period)
        stoch_rsi = self._stoch_rsi(closes, self.stoch_period)
        ema_fast = self._ema(closes, self.ema_fast)
        ema_slow = self._ema(closes, self.ema_slow)
        ema_long = self._ema(closes, min(self.ema_long, len(closes)))
        ema_vlong = self._ema(closes, min(self.ema_very_long, len(closes)))
        last_close = closes[-1]
        avg_vol = np.mean(volumes[-25:]) if len(volumes) >= 25 else np.mean(volumes)
        atr = self._atr_proxy(ohlcv)
        atr_pct = atr / last_close if last_close else 0
        macd = self._macd(closes)
        bb = self._bollinger(closes, self.bb_period)
        adx = self._adx_proxy(ohlcv)
        vwap = self._vwap_proxy(ohlcv)
        above_vwap = last_close > vwap

        # Enhanced regime detection
        short_up = ema_fast > ema_slow and last_close > ema_fast
        mid_up = ema_slow > ema_long and last_close > ema_slow
        long_up = ema_long > ema_vlong and last_close > ema_long
        trending_up = short_up and mid_up and adx > 22
        ranging = abs(ema_fast - ema_slow) / last_close < 0.007 and adx < 18
        regime = "trending" if trending_up else ("ranging" if ranging else "mixed")

        trend_up = short_up and macd["hist"] > 0 and stoch_rsi > 40
        trend_down = ema_fast < ema_slow and last_close < ema_fast and macd["hist"] < 0 and stoch_rsi < 60
        oversold = rsi < 28 and stoch_rsi < 20 and last_close < bb["lower"]
        overbought = rsi > 72 and stoch_rsi > 80 and last_close > bb["upper"]
        volume_confirm = volumes[-1] > avg_vol * 1.2
        low_vol = atr_pct < 0.022
        high_vol = atr_pct > 0.055

        # Asset-class specific adjustments (enhanced)
        size_mult = 1.0
        conf_boost = 1.0
        extra_filters = True
        if asset_class == "futures":
            size_mult = 0.25
            conf_boost = 0.8
            # Futures prefer stronger trends and funding-aware (stub)
            extra_filters = adx > 25 and low_vol
        elif asset_class == "defi":
            size_mult = 0.15
            conf_boost = 0.75
            extra_filters = low_vol  # Prefer stable for yield
        elif asset_class == "options":
            size_mult = 0.1
            conf_boost = 0.7
            extra_filters = high_vol or ranging  # Vol strategies
        elif asset_class == "stable":
            size_mult = 0.4
            conf_boost = 0.9
            extra_filters = True

        confluence = 1.0 if long_up and mid_up and trend_up and adx > 28 and above_vwap else (0.75 if mid_up else 0.6)

        if trend_up and volume_confirm and not overbought and regime == "trending" and low_vol and not high_vol and macd["macd"] > 0 and extra_filters and above_vwap:
            conf = 0.85 * confluence * conf_boost
            return {
                "action": "buy",
                "confidence": min(0.94, conf),
                "size_suggestion": 0.011 * size_mult,
                "reason": f"Multi-horizon multi-factor trend up (regime={regime}, ADX~{adx:.0f}, StochRSI={stoch_rsi:.0f}, MACD+, VWAP+, BB), RSI={rsi:.1f}, ATR%={atr_pct:.3f}",
                "asset_class": asset_class,
                "regime": regime
            }
        elif trend_down and volume_confirm and not oversold and extra_filters:
            conf = 0.78 * confluence * conf_boost
            return {
                "action": "sell",
                "confidence": min(0.9, conf),
                "size_suggestion": 0.008 * size_mult,
                "reason": f"Trend down with MACD-/StochRSI, RSI={rsi:.1f}, regime={regime}, ADX~{adx:.0f}",
                "asset_class": asset_class,
                "regime": regime
            }
        elif oversold and ranging and not trend_down and low_vol and extra_filters:
            return {
                "action": "buy",
                "confidence": 0.55 * conf_boost,
                "size_suggestion": 0.005 * size_mult,
                "reason": f"Mean reversion in ranging: RSI/StochRSI oversold ({rsi:.1f}/{stoch_rsi:.0f}), below BB, ADX~{adx:.0f}",
                "asset_class": asset_class,
                "regime": regime
            }
        elif overbought and ranging and not trend_up and extra_filters:
            return {
                "action": "sell",
                "confidence": 0.55 * conf_boost,
                "size_suggestion": 0.005 * size_mult,
                "reason": f"Mean reversion: RSI/StochRSI overbought above BB in ranging, ADX~{adx:.0f}",
                "asset_class": asset_class,
                "regime": regime
            }

        return {
            "action": "hold",
            "confidence": 0.22,
            "size_suggestion": 0.0,
            "reason": f"No clear multi-factor signal (RSI={rsi:.1f}, StochRSI={stoch_rsi:.0f}, regime={regime}, ADX~{adx:.0f}, above_VWAP={above_vwap})",
            "asset_class": asset_class,
            "regime": regime
        }

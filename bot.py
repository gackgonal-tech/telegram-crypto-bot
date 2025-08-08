# bot.py
"""
Full-featured Telegram Crypto Bot (Polling) — Technical Indicator Suite

- يحسب: SMA, EMA, MACD, Bollinger Bands, RSI, Stochastic, Stochastic RSI, ATR, OBV
- يستخدم Binance لجلب بيانات OHLC وCoinGecko لسعر فوري كنسخة احتياطية
- يعمل باستخدام polling (run_polling) لتسهيل التشغيل كخدمة عامل (worker)
"""

import logging
import requests
import pandas as pd
import numpy as np
from typing import Dict, Any
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# ----------------- إعداد التوكن (المدموج كما طلبت) -----------------
TOKEN = "6613881787:AAGKbvKR5lMGDJ0GtsTWIuU9UDuuh0BLYzU"

# ----------------- إعدادات API -----------------
COINGECKO_API = "https://api.coingecko.com/api/v3"
BINANCE_KLINES = "https://api.binance.com/api/v3/klines"

# ----------------- تسجيل -----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------- مساعدة جلب الأسعار -----------------
def fetch_price_coingecko(symbol: str, vs_currency: str = "usd") -> Dict[str, Any]:
    """Fetch price and 24h change from CoinGecko by coin id (e.g., 'bitcoin')."""
    try:
        r = requests.get(
            f"{COINGECKO_API}/simple/price",
            params={
                "ids": symbol,
                "vs_currencies": vs_currency,
                "include_24hr_change": "true",
            },
            timeout=10,
        )
        r.raise_for_status()
        return r.json().get(symbol, {})
    except Exception:
        logger.exception("CoinGecko fetch failed")
        return {}

def symbol_to_binance_pair(symbol: str, vs: str = "USDT") -> str:
    """Try common mapping, otherwise assume symbol+VS (e.g., BTC -> BTCUSDT)."""
    mapping = {
        "BITCOIN": "BTC", "BTC": "BTC",
        "ETHEREUM": "ETH", "ETH": "ETH",
        "BNB": "BNB", "ADA": "ADA", "XRP": "XRP", "DOGE": "DOGE", "SOL": "SOL", "DOT": "DOT"
    }
    s = symbol.upper()
    base = mapping.get(s, s)
    return f"{base}{vs}"

def fetch_ohlc_binance(pair: str, interval: str = "1h", limit: int = 500) -> pd.DataFrame:
    """Fetch OHLC (klines) from Binance and return cleaned DataFrame. Returns empty df on failure."""
    try:
        resp = requests.get(BINANCE_KLINES, params={"symbol": pair, "interval": interval, "limit": limit}, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame(data, columns=[
            "open_time","open","high","low","close","volume",
            "close_time","quote_av","trades","taker_base","taker_quote","ignore"
        ])
        # convert types
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
        df[["open","high","low","close","volume"]] = df[["open","high","low","close","volume"]].astype(float)
        return df
    except Exception:
        logger.exception("Binance OHLC fetch failed for pair %s", pair)
        return pd.DataFrame()

# ----------------- المؤشرات -----------------
def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()

def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False).mean()

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    fast_e = ema(series, fast)
    slow_e = ema(series, slow)
    macd_line = fast_e - slow_e
    sig = ema(macd_line, signal)
    hist = macd_line - sig
    return pd.DataFrame({"macd": macd_line, "signal": sig, "hist": hist})

def bollinger_bands(series: pd.Series, window: int = 20, num_std: int = 2) -> pd.DataFrame:
    mid = sma(series, window)
    std = series.rolling(window=window, min_periods=1).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower})

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder smoothing with EMA-like alpha=1/window
    avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_vals = 100 - (100 / (1 + rs))
    return rsi_vals.fillna(50)

def stochastic(df: pd.DataFrame, k_window: int = 14, d_window: int = 3) -> pd.DataFrame:
    low_k = df["low"].rolling(window=k_window, min_periods=1).min()
    high_k = df["high"].rolling(window=k_window, min_periods=1).max()
    k = 100 * (df["close"] - low_k) / (high_k - low_k).replace(0, np.nan)
    d = k.rolling(window=d_window, min_periods=1).mean()
    return pd.DataFrame({"stoch_k": k.fillna(50), "stoch_d": d.fillna(50)})

def stochastic_rsi(series: pd.Series, rsi_window: int = 14, k_window: int = 14, d_window: int = 3) -> pd.DataFrame:
    rsi_series = rsi(series, rsi_window)
    min_rsi = rsi_series.rolling(window=k_window, min_periods=1).min()
    max_rsi = rsi_series.rolling(window=k_window, min_periods=1).max()
    stoch_rsi_k = 100 * (rsi_series - min_rsi) / (max_rsi - min_rsi).replace(0, np.nan)
    stoch_rsi_d = stoch_rsi_k.rolling(window=d_window, min_periods=1).mean()
    return pd.DataFrame({"stoch_rsi_k": stoch_rsi_k.fillna(50), "stoch_rsi_d": stoch_rsi_d.fillna(50)})

def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.ewm(alpha=1/window, adjust=False).mean()

def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum()

# ----------------- تجميع التحليل -----------------
def analyze_df(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute all indicators and return a report dictionary."""
    result: Dict[str, Any] = {}
    close = df["close"]

    # moving averages & EMAs
    result["sma20"] = sma(close, 20).iloc[-1]
    result["sma50"] = sma(close, 50).iloc[-1]
    result["ema9"] = ema(close, 9).iloc[-1]
    result["ema21"] = ema(close, 21).iloc[-1]

    # RSI
    result["rsi14"] = rsi(close, 14).iloc[-1]

    # MACD
    macd_df = macd(close)
    result["macd"] = macd_df["macd"].iloc[-1]
    result["macd_signal"] = macd_df["signal"].iloc[-1]
    result["macd_hist"] = macd_df["hist"].iloc[-1]

    # Bollinger
    bb = bollinger_bands(close)
    result["bb_upper"] = bb["bb_upper"].iloc[-1]
    result["bb_lower"] = bb["bb_lower"].iloc[-1]
    result["bb_mid"] = bb["bb_mid"].iloc[-1]

    # Stochastic
    st = stochastic(df)
    result["stoch_k"] = st["stoch_k"].iloc[-1]
    result["stoch_d"] = st["stoch_d"].iloc[-1]

    # Stochastic RSI
    sr = stochastic_rsi(close)
    result["stoch_rsi_k"] = sr["stoch_rsi_k"].iloc[-1]
    result["stoch_rsi_d"] = sr["stoch_rsi_d"].iloc[-1]

    # ATR & OBV
    result["atr14"] = atr(df).iloc[-1]
    result["obv"] = obv(df).iloc[-1]

    # Volume
    result["vol_ma20"] = sma(df["volume"], 20).iloc[-1]
    result["last_volume"] = df["volume"].iloc[-1]

    # generate simple signals
    signals = []
    last = close.iloc[-1]

    signals.append("price_above_sma50" if last > result["sma50"] else "price_below_sma50")
    signals.append("ema_bull" if result["ema9"] > result["ema21"] else "ema_bear")
    signals.append("macd_bull" if result["macd_hist"] > 0 else "macd_bear")

    if result["rsi14"] > 70:
        signals.append("rsi_overbought")
    elif result["rsi14"] < 30:
        signals.append("rsi_oversold")
    else:
        signals.append("rsi_neutral")

    if last > result["bb_upper"]:
        signals.append("bb_breakout_up")
    elif last < result["bb_lower"]:
        signals.append("bb_breakout_down")
    else:
        signals.append("bb_inside")

    if result["stoch_k"] > 80 and result["stoch_d"] > 80:
        signals.append("stoch_overbought")
    elif result["stoch_k"] < 20 and result["stoch_d"] < 20:
        signals.append("stoch_oversold")
    else:
        signals.append("stoch_neutral")

    if result["stoch_rsi_k"] > 80:
        signals.append("stochrsi_overbought")
    elif result["stoch_rsi_k"] < 20:
        signals.append("stochrsi_oversold")
    else:
        signals.append("stochrsi_neutral")

    signals.append("volume_confirm" if result["last_volume"] > result["vol_ma20"] else "volume_weak")

    result["signals"] = signals

    # aggregate score
    bull_keywords = {"price_above_sma50", "ema_bull", "macd_bull", "stoch_oversold", "stochrsi_oversold", "rsi_oversold", "bb_breakout_up", "volume_confirm"}
    bear_keywords = {"price_below_sma50", "ema_bear", "macd_bear", "stoch_overbought", "stochrsi_overbought", "rsi_overbought", "bb_breakout_down"}

    score = 0
    for s in signals:
        if s in bull_keywords:
            score += 1
        if s in bear_keywords:
            score -= 1

    if score >= 2:
        final_rec = "Bullish — bias to long (consider small position / use risk management)"
    elif score <= -2:
        final_rec = "Bearish — bias to avoid longs or consider shorts"
    else:
        final_rec = "Neutral — wait for clearer signals"

    result["score"] = score
    result["recommendation"] = final_rec
    return result

# ----------------- بناء رسالة موجزة من التقرير -----------------
def build_report_message(pair: str, df: pd.DataFrame, report: Dict[str, Any]) -> str:
    last_price = df["close"].iloc[-1]
    lines = []
    lines.append(f"📊 تحليل فني متقدم لـ {pair}")
    lines.append(f"آخر سعر: {last_price}")
    lines.append(f"SMA20: {report['sma20']:.8f} | SMA50: {report['sma50']:.8f}")
    lines.append(f"EMA9: {report['ema9']:.8f} | EMA21: {report['ema21']:.8f}")
    lines.append(f"RSI14: {report['rsi14']:.2f} | ATR14: {report['atr14']:.8f}")
    lines.append(f"MACD(hist): {report['macd_hist']:.8f} | BB upper/lower: {report['bb_upper']:.8f}/{report['bb_lower']:.8f}")
    lines.append(f"Stoch K/D: {report['stoch_k']:.1f}/{report['stoch_d']:.1f} | StochRSI K: {report['stoch_rsi_k']:.1f}")
    lines.append(f"حجم: {report['last_volume']:.6f} | Vol MA20: {report['vol_ma20']:.6f}")
    lines.append("")
    lines.append("⚡ إشارات: " + ", ".join(report["signals"]))
    lines.append(f"🔎 التقييم النهائي (score={report['score']}): {report['recommendation']}")
    lines.append("(ملاحظة: هذه مؤشرات تعليمية وليست نصيحة استثمارية)")
    return "\n".join(lines)

# ----------------- Telegram Handlers -----------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("👋 مرحبًا! أرسل /analyze <رمز> لتحصل على تحليل فني متقدم. مثال: /analyze BTC")

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("/price <coingecko_id_or_symbol> — جلب سعر فوري\n/analyze <symbol> [vs] — تحليل فني متقدم (مثال: /analyze BTC or /analyze bitcoin usdt)")

async def price_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Try CoinGecko (expects coin id like 'bitcoin'), else try Binance symbol
    if not context.args:
        await update.message.reply_text("استخدم: /price <coingecko_id_or_symbol>. مثال: /price bitcoin أو /price BTC")
        return
    arg = context.args[0]
    # first try coinGecko id
    data = fetch_price_coingecko(arg.lower())
    if data and "usd" in data:
        price = data["usd"]
        change = data.get("usd_24h_change", None)
        txt = f"{arg.upper()} = {price} USD"
        if change is not None:
            txt += f" (24h: {change:.2f}%)"
        await update.message.reply_text(txt)
        return
    # fallback to Binance pair
    pair = symbol_to_binance_pair(arg)
    df = fetch_ohlc_binance(pair, interval="1h", limit=2)
    if not df.empty:
        await update.message.reply_text(f"{pair} last price = {df['close'].iloc[-1]} USDT")
    else:
        await update.message.reply_text("لم أتمكن من جلب السعر؛ تأكد من الرمز أو جرّب اسم CoinGecko (مثل 'bitcoin').")

async def analyze_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("مثال: /analyze BTC أو /analyze bitcoin usdt")
        return
    symbol = context.args[0]
    vs = context.args[1].upper() if len(context.args) > 1 else "USDT"
    pair = symbol_to_binance_pair(symbol, vs)
    df = fetch_ohlc_binance(pair, interval="1h", limit=500)
    if df.empty or len(df) < 50:
        await update.message.reply_text("لا توجد بيانات كافية من Binance — تأكد من الرمز أو جرّب فترة أخرى.")
        return
    report = analyze_df(df)
    msg = build_report_message(pair, df, report)
    await update.message.reply_text(msg)

# ----------------- Start bot (polling) -----------------
def main():
    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("price", price_cmd))
    app.add_handler(CommandHandler("analyze", analyze_cmd))
    logger.info("Starting bot (polling)...")
    app.run_polling()

if __name__ == "__main__":
    main()
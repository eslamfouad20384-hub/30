from __future__ import annotations

import hashlib
import hmac
import time
import uuid
from decimal import Decimal, ROUND_DOWN
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ============================================================
# ADAPTIVE GRID TRADING PRO - BINANCE SPOT TESTNET ONLY
# This app is hard-locked to Binance Spot Testnet.
# It does not contain a production/live-trading switch.
# ============================================================

APP_VERSION = "1.0.0"
BASE_URL = "https://testnet.binance.vision"
API_PREFIX = "/api/v3"
QUOTE_ASSET = "USDT"
REQUEST_TIMEOUT = 12
DEFAULT_SCAN_LIMIT = 25

st.set_page_config(
    page_title="Adaptive Grid PRO | Binance Testnet",
    page_icon="📊",
    layout="wide",
)

http = requests.Session()
http.headers.update({"User-Agent": f"AdaptiveGridPRO/{APP_VERSION}"})


# ----------------------------- HTTP / SIGNING -----------------------------

def public_get(path: str, params: dict | None = None):
    response = http.get(
        BASE_URL + API_PREFIX + path,
        params=params or {},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def get_credentials():
    try:
        key = st.secrets.get("BINANCE_API_KEY", "")
        secret = st.secrets.get("BINANCE_API_SECRET", "")
    except Exception:
        key, secret = "", ""
    return str(key).strip(), str(secret).strip()


def signed_request(method: str, path: str, params: dict | None = None):
    api_key, api_secret = get_credentials()
    if not api_key or not api_secret:
        raise RuntimeError(
            "أضف BINANCE_API_KEY وBINANCE_API_SECRET في Streamlit Secrets."
        )

    payload = dict(params or {})
    payload["timestamp"] = int(time.time() * 1000)
    payload["recvWindow"] = 5000

    query = urlencode(payload, doseq=True)
    signature = hmac.new(
        api_secret.encode("utf-8"),
        query.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    url = BASE_URL + API_PREFIX + path + "?" + query + "&signature=" + signature
    headers = {"X-MBX-APIKEY": api_key}

    response = http.request(
        method.upper(),
        url,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )

    try:
        data = response.json()
    except ValueError:
        data = {"msg": response.text}

    if not response.ok:
        raise RuntimeError(
            f"Binance API {response.status_code}: "
            f"{data.get('msg', data) if isinstance(data, dict) else data}"
        )
    return data


# ----------------------------- MARKET DATA -----------------------------

@st.cache_data(ttl=900, show_spinner=False)
def get_exchange_info():
    return public_get("/exchangeInfo")


@st.cache_data(ttl=45, show_spinner=False)
def get_24h_tickers():
    return public_get("/ticker/24hr")


@st.cache_data(ttl=60, show_spinner=False)
def get_klines(symbol: str, interval: str = "1h", limit: int = 300):
    raw = public_get(
        "/klines",
        {"symbol": symbol, "interval": interval, "limit": limit},
    )
    if not isinstance(raw, list) or len(raw) < 100:
        return None

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)

    numeric = [
        "open", "high", "low", "close", "volume",
        "quote_volume", "taker_buy_base", "taker_buy_quote",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
    df = df.dropna(subset=numeric + ["open_time", "close_time"])
    df = df.sort_values("open_time").drop_duplicates("open_time")

    # Exclude the currently forming candle.
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms].reset_index(drop=True)

    invalid = (
        (df["open"] <= 0) | (df["high"] <= 0) |
        (df["low"] <= 0) | (df["close"] <= 0) |
        (df["volume"] < 0) | (df["high"] < df["low"]) |
        (df["high"] < df["open"]) | (df["high"] < df["close"]) |
        (df["low"] > df["open"]) | (df["low"] > df["close"])
    )
    df = df.loc[~invalid].reset_index(drop=True)

    if len(df) < 100:
        return None

    # Hourly data gap check. Do not synthesize missing candles.
    diffs = df["open_time"].diff().dropna()
    if not diffs.empty:
        expected_ms = 60 * 60 * 1000
        if (diffs > expected_ms * 3).any():
            return None

    return df


def add_indicators(df: pd.DataFrame):
    x = df.copy()
    close = x["close"]

    x["ema20"] = close.ewm(span=20, adjust=False).mean()
    x["ema50"] = close.ewm(span=50, adjust=False).mean()
    x["ema200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi"] = 100 - 100 / (1 + rs)
    x.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    x.loc[(avg_loss == 0) & (avg_gain == 0), "rsi"] = 50

    prev_close = close.shift()
    tr = pd.concat(
        [
            x["high"] - x["low"],
            (x["high"] - prev_close).abs(),
            (x["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    x["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    x["atr_pct"] = x["atr"] / close * 100

    x["vol_ma"] = x["quote_volume"].rolling(20).mean()
    x["quote_vol_ratio"] = x["quote_volume"] / x["vol_ma"].replace(0, np.nan)

    up = x["high"].diff()
    down = -x["low"].diff()
    plus_dm = pd.Series(
        np.where((up > down) & (up > 0), up, 0.0), index=x.index
    )
    minus_dm = pd.Series(
        np.where((down > up) & (down > 0), down, 0.0), index=x.index
    )
    atr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    x["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Use prior candles for levels; current candle is excluded.
    x["support"] = x["low"].shift(1).rolling(72).min()
    x["resistance"] = x["high"].shift(1).rolling(72).max()

    return x.replace([np.inf, -np.inf], np.nan)


# ----------------------------- SCANNER / REGIME -----------------------------

STABLES = {
    "USDC", "FDUSD", "TUSD", "USDP", "DAI", "USDE",
    "BUSD", "EUR", "AEUR", "USTC", "USDS",
}


def get_spot_usdt_symbols(exchange_info):
    symbols = []
    for item in exchange_info.get("symbols", []):
        if (
            item.get("status") == "TRADING"
            and item.get("quoteAsset") == QUOTE_ASSET
            and item.get("isSpotTradingAllowed", False)
            and item.get("baseAsset") not in STABLES
        ):
            symbols.append(item["symbol"])
    return symbols


def score_market(df: pd.DataFrame, quote_volume_24h: float):
    x = add_indicators(df).dropna()
    if len(x) < 80:
        return None

    last = x.iloc[-1]
    price = float(last["close"])
    atr_pct = float(last["atr_pct"])
    adx = float(last["adx"])
    rsi = float(last["rsi"])
    qvr = float(last["quote_vol_ratio"])

    if not all(np.isfinite(v) for v in [price, atr_pct, adx, rsi, qvr]):
        return None

    score = 0
    reasons = []

    # Grid suitability favors tradable movement without a persistent runaway trend.
    if 0.45 <= atr_pct <= 3.5:
        score += 25
        reasons.append("تقلب مناسب للشبكة")
    elif 0.25 <= atr_pct < 0.45 or 3.5 < atr_pct <= 5:
        score += 12
        reasons.append("تقلب مقبول بتحفظ")

    if 8 <= adx <= 28:
        score += 20
        reasons.append("قوة اتجاه غير مفرطة")
    elif adx < 8:
        score += 10
        reasons.append("سوق هادئ")

    if 38 <= rsi <= 62:
        score += 15
        reasons.append("RSI متوازن")
    elif 30 <= rsi < 38 or 62 < rsi <= 70:
        score += 8
        reasons.append("RSI مقبول")

    if price > float(last["ema200"]) * 0.94:
        score += 10
        reasons.append("السعر ليس في هبوط حاد")

    if float(last["ema50"]) >= float(last["ema200"]) * 0.97:
        score += 10
        reasons.append("الاتجاه المتوسط مقبول")

    if qvr >= 0.8:
        score += 10
        reasons.append("حجم تداول حديث جيد")

    if quote_volume_24h >= 10_000_000:
        score += 10
        reasons.append("سيولة يومية مرتفعة")
    elif quote_volume_24h >= 2_000_000:
        score += 6
        reasons.append("سيولة يومية مقبولة")

    # Penalize unsuitable extremes.
    if adx > 38:
        score -= 20
        reasons.append("خصم بسبب اتجاه قوي قد يهرب من نطاق الشبكة")
    if atr_pct > 6:
        score -= 20
        reasons.append("خصم بسبب تقلب مرتفع جدًا")
    if rsi < 25 or rsi > 78:
        score -= 15
        reasons.append("خصم بسبب RSI متطرف")

    return {
        "score": int(max(0, min(100, score))),
        "price": price,
        "atr": float(last["atr"]),
        "atr_pct": atr_pct,
        "adx": adx,
        "rsi": rsi,
        "quote_volume_24h": quote_volume_24h,
        "support": float(last["support"]),
        "resistance": float(last["resistance"]),
        "reasons": reasons,
        "data": x,
    }


def scan_best_coins(max_symbols: int, min_quote_volume: float):
    info = get_exchange_info()
    allowed = set(get_spot_usdt_symbols(info))
    tickers = get_24h_tickers()

    candidates = []
    for t in tickers:
        symbol = t.get("symbol")
        if symbol not in allowed:
            continue
        try:
            qv = float(t.get("quoteVolume", 0))
            if qv >= min_quote_volume:
                candidates.append((symbol, qv))
        except (TypeError, ValueError):
            continue

    candidates.sort(key=lambda z: z[1], reverse=True)
    candidates = candidates[:max_symbols]

    results = []
    progress = st.progress(0.0, text="فحص العملات المرشحة...")
    for i, (symbol, qv) in enumerate(candidates, start=1):
        try:
            candles = get_klines(symbol, "1h", 300)
            if candles is not None:
                analysis = score_market(candles, qv)
                if analysis is not None:
                    results.append({
                        "Symbol": symbol,
                        "Score": analysis["score"],
                        "24h Quote Volume": round(qv, 0),
                        "ATR %": round(analysis["atr_pct"], 2),
                        "ADX": round(analysis["adx"], 1),
                        "RSI": round(analysis["rsi"], 1),
                        "Price": analysis["price"],
                        "Reasons": "، ".join(analysis["reasons"]),
                    })
        except Exception:
            pass
        progress.progress(i / max(1, len(candidates)))
    progress.empty()

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values(
        ["Score", "24h Quote Volume"], ascending=[False, False]
    ).reset_index(drop=True)


# ----------------------------- SYMBOL FILTERS / GRID PLAN -----------------------------

def symbol_filters(symbol: str):
    info = get_exchange_info()
    for item in info.get("symbols", []):
        if item.get("symbol") == symbol:
            filters = {f["filterType"]: f for f in item.get("filters", [])}
            return item, filters
    raise RuntimeError(f"لم يتم العثور على قواعد الرمز {symbol}")


def floor_to_step(value: float, step: str) -> str:
    d_value = Decimal(str(value))
    d_step = Decimal(str(step))
    if d_step <= 0:
        raise ValueError("Invalid step size")
    rounded = (d_value / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step
    return format(rounded, "f")


def floor_price(value: float, tick: str) -> str:
    return floor_to_step(value, tick)


def build_grid_plan(
    symbol: str,
    capital: float,
    grid_count: int,
    buy_allocation_pct: float,
    reserve_pct: float,
    min_order_usdt: float,
):
    candles = get_klines(symbol, "1h", 300)
    if candles is None:
        raise RuntimeError("بيانات الشموع غير كافية أو بها فجوات.")

    analysis = score_market(candles, quote_volume_24h=1)
    if analysis is None:
        raise RuntimeError("تعذر حساب المؤشرات.")

    if analysis["score"] < 45:
        raise RuntimeError(
            f"العملة غير مناسبة حاليًا للشبكة. تقييم الملاءمة {analysis['score']}/100."
        )

    price = analysis["price"]
    atr = analysis["atr"]
    support = analysis["support"]
    resistance = analysis["resistance"]

    if not np.isfinite(support) or not np.isfinite(resistance):
        raise RuntimeError("الدعم والمقاومة غير متاحين.")

    # Range is anchored to recent structure and ATR, with price inside it.
    low = max(support - 0.35 * atr, price - 3.0 * atr)
    high = min(resistance + 0.35 * atr, price + 3.0 * atr)

    # Ensure the current price is inside the range with usable room on both sides.
    low = min(low, price - 1.0 * atr)
    high = max(high, price + 1.0 * atr)

    if low <= 0 or high <= low:
        raise RuntimeError("نطاق الشبكة غير صالح.")

    width_pct = (high - low) / price * 100
    if width_pct < 1.2:
        low = price - 1.0 * atr
        high = price + 1.0 * atr
        width_pct = (high - low) / price * 100

    if width_pct > 18:
        raise RuntimeError(
            f"النطاق واسع جدًا ({width_pct:.2f}%). تم رفض إنشاء الشبكة لحماية رأس المال."
        )

    step = (high - low) / grid_count
    if step / price < 0.0025:
        raise RuntimeError(
            "المسافة بين الشبكات أقل من 0.25% تقريبًا؛ الرسوم قد تلتهم الربح."
        )

    item, filters = symbol_filters(symbol)
    price_filter = filters.get("PRICE_FILTER", {})
    lot_filter = filters.get("LOT_SIZE", {})
    notional_filter = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}

    tick_size = price_filter.get("tickSize", "0.00000001")
    step_size = lot_filter.get("stepSize", "0.00000001")
    min_qty = float(lot_filter.get("minQty", 0))
    min_notional = float(
        notional_filter.get("minNotional", min_order_usdt)
    )
    min_notional = max(min_notional, min_order_usdt)

    buy_budget = capital * buy_allocation_pct / 100.0
    reserve_budget = capital * reserve_pct / 100.0
    # Only levels below current price are initially funded as BUY orders.
    buy_levels = [
        low + step * i
        for i in range(1, grid_count + 1)
        if low + step * i < price * 0.999
    ]

    if not buy_levels:
        raise RuntimeError("لا توجد مستويات شراء أسفل السعر الحالي.")

    per_order_budget = buy_budget / len(buy_levels)
    if per_order_budget < min_notional:
        raise RuntimeError(
            f"ميزانية الأمر الواحد {per_order_budget:.2f} USDT أقل من الحد الأدنى "
            f"المطلوب {min_notional:.2f} USDT. قلل عدد الشبكات أو زوّد رأس المال."
        )

    levels = []
    for level in buy_levels:
        p = float(floor_price(level, tick_size))
        qty = float(floor_to_step(per_order_budget / p, step_size))
        notional = qty * p
        if qty < min_qty or notional < min_notional:
            continue
        levels.append({
            "price": p,
            "quantity": qty,
            "notional": notional,
        })

    if not levels:
        raise RuntimeError(
            "بعد تطبيق قواعد PRICE_FILTER وLOT_SIZE والحد الأدنى للقيمة، "
            "لم يتبق أي أمر صالح."
        )

    actual_buy_budget = sum(x["notional"] for x in levels)
    if actual_buy_budget > buy_budget * 1.001:
        raise RuntimeError("تجاوزت الأوامر ميزانية الشراء المخصصة.")

    return {
        "symbol": symbol,
        "score": analysis["score"],
        "price": price,
        "low": low,
        "high": high,
        "grid_count": grid_count,
        "active_buy_levels": len(levels),
        "step": step,
        "step_pct": step / price * 100,
        "width_pct": width_pct,
        "atr_pct": analysis["atr_pct"],
        "adx": analysis["adx"],
        "rsi": analysis["rsi"],
        "buy_budget": buy_budget,
        "reserve_budget": reserve_budget,
        "actual_buy_budget": actual_buy_budget,
        "per_order_budget": per_order_budget,
        "levels": levels,
        "tick_size": tick_size,
        "step_size": step_size,
        "min_qty": min_qty,
        "min_notional": min_notional,
        "base_asset": item.get("baseAsset"),
        "quote_asset": item.get("quoteAsset"),
    }


# ----------------------------- ACCOUNT / ORDER HELPERS -----------------------------

def account_info():
    return signed_request("GET", "/account")


def get_free_balance(asset: str) -> float:
    account = account_info()
    for balance in account.get("balances", []):
        if balance.get("asset") == asset:
            return float(balance.get("free", 0))
    return 0.0


def place_limit_order(symbol: str, side: str, price: float, quantity: float,
                      tick_size: str, step_size: str):
    px = floor_price(price, tick_size)
    qty = floor_to_step(quantity, step_size)
    client_id = "AGP" + uuid.uuid4().hex[:20]

    return signed_request(
        "POST",
        "/order",
        {
            "symbol": symbol,
            "side": side,
            "type": "LIMIT",
            "timeInForce": "GTC",
            "quantity": qty,
            "price": px,
            "newClientOrderId": client_id,
            "newOrderRespType": "RESULT",
        },
    )


def query_order(symbol: str, order_id: int):
    return signed_request(
        "GET",
        "/order",
        {"symbol": symbol, "orderId": order_id},
    )


def cancel_order(symbol: str, order_id: int):
    return signed_request(
        "DELETE",
        "/order",
        {"symbol": symbol, "orderId": order_id},
    )


def list_open_orders(symbol: str):
    return signed_request("GET", "/openOrders", {"symbol": symbol})


# ----------------------------- SESSION STATE -----------------------------

def init_state():
    defaults = {
        "bot_running": False,
        "bot_symbol": None,
        "bot_plan": None,
        "bot_orders": [],
        "bot_events": [],
        "bot_started_at": None,
        "last_cycle": None,
        "last_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def log_event(message: str):
    events = st.session_state.bot_events
    events.insert(0, {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "event": message,
    })
    st.session_state.bot_events = events[:100]


def reserve_quote_for_open_buys(symbol: str) -> float:
    total = 0.0
    for record in st.session_state.bot_orders:
        if (
            record.get("symbol") == symbol
            and record.get("side") == "BUY"
            and record.get("status") == "NEW"
        ):
            total += float(record.get("price", 0)) * float(record.get("orig_qty", 0))
    return total


def reserve_base_for_open_sells(symbol: str) -> float:
    total = 0.0
    for record in st.session_state.bot_orders:
        if (
            record.get("symbol") == symbol
            and record.get("side") == "SELL"
            and record.get("status") == "NEW"
        ):
            total += float(record.get("orig_qty", 0))
    return total


def submit_initial_grid(plan: dict):
    symbol = plan["symbol"]
    quote_free = get_free_balance(plan["quote_asset"])
    needed = plan["actual_buy_budget"]

    if quote_free < needed:
        raise RuntimeError(
            f"رصيد {plan['quote_asset']} الحر {quote_free:.4f} أقل من "
            f"ميزانية أوامر الشراء {needed:.4f}."
        )

    submitted = []
    try:
        for level in plan["levels"]:
            result = place_limit_order(
                symbol=symbol,
                side="BUY",
                price=level["price"],
                quantity=level["quantity"],
                tick_size=plan["tick_size"],
                step_size=plan["step_size"],
            )
            record = {
                "symbol": symbol,
                "order_id": int(result["orderId"]),
                "client_order_id": result.get("clientOrderId"),
                "side": "BUY",
                "price": float(result.get("price", level["price"])),
                "orig_qty": float(result.get("origQty", level["quantity"])),
                "executed_qty": float(result.get("executedQty", 0)),
                "status": result.get("status", "NEW"),
                "handled": False,
                "created_at": int(time.time()),
            }
            st.session_state.bot_orders.append(record)
            submitted.append(record)
        log_event(f"تم إرسال {len(submitted)} أمر شراء أولي على {symbol}.")
    except Exception:
        # Best-effort rollback: cancel orders submitted in this batch.
        for record in submitted:
            try:
                cancel_order(symbol, record["order_id"])
                record["status"] = "CANCELED"
            except Exception:
                pass
        raise


def place_reinvestment_buy(plan: dict, price: float):
    symbol = plan["symbol"]
    quote_asset = plan["quote_asset"]
    quote_free = get_free_balance(quote_asset)
    # Binance free balance already excludes quote locked by open BUY orders.
    # Do not subtract locally tracked open orders a second time.
    available = max(0.0, quote_free)
    budget = min(plan["per_order_budget"], available * 0.98)

    if budget < plan["min_notional"]:
        log_event("لم يتم فتح شراء جديد: الرصيد الحر أقل من الحد الأدنى للأمر.")
        return

    qty = float(floor_to_step(budget / price, plan["step_size"]))
    if qty < plan["min_qty"] or qty * price < plan["min_notional"]:
        return

    result = place_limit_order(
        symbol, "BUY", price, qty, plan["tick_size"], plan["step_size"]
    )
    st.session_state.bot_orders.append({
        "symbol": symbol,
        "order_id": int(result["orderId"]),
        "client_order_id": result.get("clientOrderId"),
        "side": "BUY",
        "price": float(result.get("price", price)),
        "orig_qty": float(result.get("origQty", qty)),
        "executed_qty": float(result.get("executedQty", 0)),
        "status": result.get("status", "NEW"),
        "handled": False,
        "created_at": int(time.time()),
    })
    log_event(f"تم فتح BUY جديد عند {price:g}.")


def place_take_profit_after_buy(plan: dict, buy_record: dict, filled_qty: float):
    symbol = plan["symbol"]
    # One grid step above the buy price. A sell must be funded by free base balance.
    target = float(buy_record["price"]) + float(plan["step"])
    if target > float(plan["high"]):
        log_event("تم تجاهل بيع: الهدف أعلى من حد الشبكة.")
        return

    base_asset = plan["base_asset"]
    free_base = get_free_balance(base_asset)
    reserved_base = reserve_base_for_open_sells(symbol)
    available_base = max(0.0, free_base - reserved_base)

    # Keep a small quantity buffer for commission/rounding.
    qty = min(filled_qty, available_base)
    qty = float(floor_to_step(qty, plan["step_size"]))

    if qty < plan["min_qty"] or qty * target < plan["min_notional"]:
        log_event("شراء اتنفذ لكن الرصيد المتاح لا يكفي لفتح أمر البيع المقابل.")
        return

    result = place_limit_order(
        symbol, "SELL", target, qty, plan["tick_size"], plan["step_size"]
    )
    st.session_state.bot_orders.append({
        "symbol": symbol,
        "order_id": int(result["orderId"]),
        "client_order_id": result.get("clientOrderId"),
        "side": "SELL",
        "price": float(result.get("price", target)),
        "orig_qty": float(result.get("origQty", qty)),
        "executed_qty": float(result.get("executedQty", 0)),
        "status": result.get("status", "NEW"),
        "handled": False,
        "created_at": int(time.time()),
    })
    log_event(f"تم فتح SELL مقابل الشراء عند {target:g}.")


def reconcile_bot_orders():
    plan = st.session_state.bot_plan
    if not plan:
        return

    symbol = plan["symbol"]
    for record in list(st.session_state.bot_orders):
        if record.get("status") not in ("NEW", "PARTIALLY_FILLED"):
            continue

        try:
            live = query_order(symbol, int(record["order_id"]))
            record["status"] = live.get("status", record["status"])
            record["executed_qty"] = float(live.get("executedQty", 0))

            if record["status"] == "FILLED" and not record.get("handled", False):
                if record["side"] == "BUY":
                    filled = float(live.get("executedQty", 0))
                    place_take_profit_after_buy(plan, record, filled)

                elif record["side"] == "SELL":
                    # Re-enter one grid step below the filled sell.
                    next_buy = float(record["price"]) - float(plan["step"])
                    if next_buy >= float(plan["low"]):
                        place_reinvestment_buy(plan, next_buy)

                # Mark handled only after the follow-up action succeeds.
                record["handled"] = True
                log_event(
                    f"اكتمل أمر {record['side']} رقم {record['order_id']}."
                )

        except Exception as exc:
            st.session_state.last_error = str(exc)


def stop_bot(cancel_tracked_orders: bool = True):
    plan = st.session_state.bot_plan
    if cancel_tracked_orders and plan:
        symbol = plan["symbol"]
        for record in st.session_state.bot_orders:
            if record.get("status") in ("NEW", "PARTIALLY_FILLED"):
                try:
                    cancel_order(symbol, int(record["order_id"]))
                    record["status"] = "CANCELED"
                except Exception as exc:
                    log_event(f"تعذر إلغاء الأمر {record.get('order_id')}: {exc}")
    st.session_state.bot_running = False
    log_event("تم إيقاف مراقبة البوت.")


# ----------------------------- UI -----------------------------

init_state()

st.title("Adaptive Grid Trading PRO")
st.caption("Binance Spot Testnet فقط | Spot | Limit Orders | No Leverage")

st.warning(
    "وضع تجريبي فقط. التطبيق لا يتصل بعنوان Binance الحقيقي. "
    "قبل إغلاق التطبيق أوقف البوت وألغِ أوامره المفتوحة؛ "
    "أوامر Limit الموجودة على Testnet قد تظل قائمة على الخادم حتى بعد إغلاق صفحة Streamlit."
)

with st.sidebar:
    st.header("إعدادات الفحص")
    scan_limit = st.slider("عدد العملات المرشحة", 5, 60, DEFAULT_SCAN_LIMIT)
    min_quote_volume = st.number_input(
        "أقل حجم تداول يومي (USDT)",
        min_value=100_000.0,
        max_value=100_000_000.0,
        value=2_000_000.0,
        step=500_000.0,
        format="%.0f",
    )
    st.divider()
    st.header("إعدادات رأس المال")
    capital = st.number_input(
        "رأس المال المخصص للشبكة (USDT)",
        min_value=20.0,
        max_value=100_000.0,
        value=500.0,
        step=25.0,
    )
    buy_allocation_pct = st.slider("نسبة رأس المال لأوامر الشراء %", 20, 90, 75)
    reserve_pct = st.slider("احتياطي غير مستخدم %", 0, 50, 15)
    grid_count = st.slider("عدد مستويات الشبكة", 4, 20, 8)
    min_order_usdt = st.number_input(
        "أقل قيمة أمر داخل التطبيق (USDT)",
        min_value=5.0,
        max_value=100.0,
        value=10.0,
        step=1.0,
    )

    if buy_allocation_pct + reserve_pct > 100:
        st.error("مجموع نسبة الشراء والاحتياطي لا يمكن أن يتجاوز 100%.")

api_key, api_secret = get_credentials()
col_a, col_b, col_c = st.columns(3)
col_a.metric("Testnet API Key", "موجود" if api_key else "غير موجود")
col_b.metric("Testnet API Secret", "موجود" if api_secret else "غير موجود")
col_c.metric("وضع التداول", "TESTNET فقط")

st.caption(
    "أضف المفاتيح من Streamlit → App settings → Secrets. "
    "لا تضع المفاتيح داخل الكود أو في المحادثة."
)

if "scan_results" not in st.session_state:
    st.session_state.scan_results = pd.DataFrame()

scan_col, refresh_col = st.columns([1, 1])
with scan_col:
    if st.button("🔎 فحص السوق واختيار أفضل العملات", use_container_width=True):
        try:
            st.session_state.scan_results = scan_best_coins(
                scan_limit, float(min_quote_volume)
            )
        except Exception as exc:
            st.error(f"فشل الفحص: {exc}")

with refresh_col:
    if st.button("تحديث بيانات السوق", use_container_width=True):
        get_24h_tickers.clear()
        get_exchange_info.clear()
        get_klines.clear()
        st.rerun()

scan_df = st.session_state.scan_results
if not scan_df.empty:
    st.subheader("أفضل العملات المناسبة مبدئيًا للـ Grid")
    st.dataframe(scan_df, use_container_width=True, hide_index=True)
    suggested_symbol = str(scan_df.iloc[0]["Symbol"])
else:
    suggested_symbol = "BTCUSDT"
    st.info("شغّل فحص السوق لاختيار عملة من النتائج. يمكنك إدخال رمز يدويًا للتجربة.")

symbol_input = st.text_input(
    "زوج التداول على Binance Testnet",
    value=st.session_state.get("selected_symbol", suggested_symbol),
).strip().upper()

if symbol_input:
    st.session_state.selected_symbol = symbol_input

st.divider()
st.subheader("إنشاء خطة الشبكة")

if st.button("حساب النطاق وتوزيع رأس المال", use_container_width=True):
    try:
        if buy_allocation_pct + reserve_pct > 100:
            raise RuntimeError("نسب التوزيع تتجاوز 100%.")
        plan = build_grid_plan(
            symbol=symbol_input,
            capital=float(capital),
            grid_count=int(grid_count),
            buy_allocation_pct=float(buy_allocation_pct),
            reserve_pct=float(reserve_pct),
            min_order_usdt=float(min_order_usdt),
        )
        st.session_state.preview_plan = plan
        log_event(f"تم إنشاء خطة مبدئية للزوج {symbol_input}.")
    except Exception as exc:
        st.session_state.preview_plan = None
        st.error(f"تعذر إنشاء الخطة: {exc}")

plan = st.session_state.get("preview_plan")
if plan:
    st.success(f"خطة مبدئية: {plan['symbol']} | تقييم ملاءمة الشبكة {plan['score']}/100")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("السعر الحالي", f"{plan['price']:.8g}")
    m2.metric("حد الشبكة الأدنى", f"{plan['low']:.8g}")
    m3.metric("حد الشبكة الأعلى", f"{plan['high']:.8g}")
    m4.metric("المسافة بين الشبكات", f"{plan['step_pct']:.2f}%")

    st.write({
        "نطاق الشبكة %": round(plan["width_pct"], 2),
        "ATR %": round(plan["atr_pct"], 2),
        "ADX": round(plan["adx"], 1),
        "RSI": round(plan["rsi"], 1),
        "عدد أوامر الشراء الأولية": plan["active_buy_levels"],
        "ميزانية الشراء المخططة": round(plan["actual_buy_budget"], 4),
        "ميزانية الأمر التقريبية": round(plan["per_order_budget"], 4),
        "الاحتياطي المخطط": round(plan["reserve_budget"], 4),
        "الحد الأدنى للأمر": plan["min_notional"],
    })

    levels_df = pd.DataFrame(plan["levels"])
    levels_df.columns = ["سعر الشراء", "الكمية", "القيمة USDT"]
    st.dataframe(levels_df, use_container_width=True, hide_index=True)

    st.info(
        "الخطة لا تضمن الربح. الشبكة تشتري أسفل السعر الحالي فقط، "
        "ثم تضع أمر بيع أعلى من سعر الشراء بمقدار خطوة واحدة بعد تأكيد التنفيذ."
    )

    if not st.session_state.bot_running:
        if st.button(
            "🧪 تأكيد الخطة وإرسال أوامر BUY إلى Testnet",
            type="primary",
            use_container_width=True,
        ):
            try:
                # Verify signed access and quote balance before sending any order.
                acct = account_info()
                free_quote = 0.0
                for b in acct.get("balances", []):
                    if b.get("asset") == plan["quote_asset"]:
                        free_quote = float(b.get("free", 0))
                        break

                if free_quote < plan["actual_buy_budget"]:
                    raise RuntimeError(
                        f"رصيد Testnet الحر {free_quote:.4f} USDT لا يكفي "
                        f"للخطة التي تحتاج {plan['actual_buy_budget']:.4f} USDT."
                    )

                st.session_state.bot_symbol = plan["symbol"]
                st.session_state.bot_plan = plan
                st.session_state.bot_orders = []
                st.session_state.bot_events = []
                submit_initial_grid(plan)
                st.session_state.bot_running = True
                st.session_state.bot_started_at = time.time()
                st.session_state.last_error = None
                st.success("تم إرسال أوامر الشراء التجريبية. اترك التطبيق مفتوحًا للمراقبة.")
                st.rerun()
            except Exception as exc:
                st.error(f"لم يتم تشغيل الشبكة: {exc}")

# ----------------------------- RUNNING BOT PANEL -----------------------------

@st.fragment(run_every="5s")
def render_bot_monitor():
    st.subheader("مراقبة البوت")

    if st.session_state.bot_plan:
        active_plan = st.session_state.bot_plan

        # Automatic order reconciliation while this Streamlit page remains active.
        if st.session_state.bot_running:
            try:
                reconcile_bot_orders()
                st.session_state.last_cycle = time.time()
            except Exception as exc:
                st.session_state.last_error = str(exc)

        st.write(
            f"الزوج: **{active_plan['symbol']}** | "
            f"الحالة: **{'يعمل' if st.session_state.bot_running else 'متوقف'}**"
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("الأوامر المسجلة", len(st.session_state.bot_orders))
        c2.metric(
            "أوامر مفتوحة محليًا",
            sum(1 for x in st.session_state.bot_orders if x.get("status") in ("NEW", "PARTIALLY_FILLED")),
        )
        c3.metric(
            "أوامر مكتملة",
            sum(1 for x in st.session_state.bot_orders if x.get("status") == "FILLED"),
        )

        if st.session_state.last_cycle:
            st.caption(
                "آخر متابعة: " +
                time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(st.session_state.last_cycle)
                )
            )

        if st.button(
            "🛑 إيقاف البوت وإلغاء أوامره المفتوحة",
            use_container_width=True,
            disabled=not st.session_state.bot_running,
        ):
            stop_bot(cancel_tracked_orders=True)
            st.rerun()

        st.caption(
            "المتابعة التلقائية كل 5 ثوانٍ طالما صفحة Streamlit مفتوحة ومتصلّة. "
            "إغلاق الصفحة أو انقطاع الجلسة يوقف المراقبة، لكنه لا يضمن إلغاء أوامر Binance المفتوحة."
        )

        if st.session_state.last_error:
            st.error(st.session_state.last_error)

        orders_df = pd.DataFrame(st.session_state.bot_orders)
        if not orders_df.empty:
            display_cols = [
                c for c in [
                    "order_id", "side", "price", "orig_qty",
                    "executed_qty", "status", "handled"
                ] if c in orders_df.columns
            ]
            st.dataframe(
                orders_df[display_cols],
                use_container_width=True,
                hide_index=True,
            )

        if st.session_state.bot_events:
            st.markdown("**سجل الأحداث**")
            st.dataframe(
                pd.DataFrame(st.session_state.bot_events),
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.info("لم يتم تشغيل أي شبكة بعد.")


render_bot_monitor()

st.divider()
st.caption(
    f"Adaptive Grid Trading PRO v{APP_VERSION} | Binance Spot Testnet | "
    "No leverage | No withdrawals | Educational/testing software"
)

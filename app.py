from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_DOWN
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st

APP_VERSION = "2.2.0"
COINBASE_API = "https://api.exchange.coinbase.com"
QUOTE_CURRENCY = "USD"
TIMEOUT = 15
DEFAULT_SCAN_LIMIT = 25

st.set_page_config(page_title="Adaptive Grid PRO | Coinbase Data", page_icon="📊", layout="wide")
http = requests.Session()
http.headers.update({"User-Agent": f"AdaptiveGridManual/{APP_VERSION}", "Accept": "application/json"})


def api_get(path: str, params: dict | None = None):
    response = http.get(COINBASE_API + path, params=params or {}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=900, show_spinner=False)
def get_products() -> list[dict]:
    data = api_get("/products")
    return [p for p in data if p.get("quote_currency") == QUOTE_CURRENCY and p.get("status") == "online" and p.get("trading_disabled") is not True]


@st.cache_data(ttl=900, show_spinner=False)
def get_product_details(product_id: str) -> dict:
    return api_get(f"/products/{product_id}")


@st.cache_data(ttl=60, show_spinner=False)
def get_product_stats(product_id: str) -> dict:
    return api_get(f"/products/{product_id}/stats")


@st.cache_data(ttl=60, show_spinner=False)
def get_klines(product_id: str, granularity: int = 3600, limit: int = 300) -> pd.DataFrame | None:
    # Coinbase Exchange candles endpoint returns at most 300 candles per request.
    raw = api_get(f"/products/{product_id}/candles", {"granularity": granularity})
    if not isinstance(raw, list) or len(raw) < 100:
        return None
    raw = sorted(raw, key=lambda r: r[0])[-limit:]
    df = pd.DataFrame(raw, columns=["time", "low", "high", "open", "close", "volume"])
    for c in ["low", "high", "open", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna().sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["quote_volume"] = df["volume"] * df["close"]
    invalid = (df["low"] <= 0) | (df["open"] <= 0) | (df["high"] <= 0) | (df["close"] <= 0) | (df["volume"] < 0) | (df["high"] < df["low"])
    df = df.loc[~invalid].reset_index(drop=True)
    if len(df) < 100:
        return None
    diffs = df["time"].diff().dropna()
    if not diffs.empty and (diffs > granularity * 3).any():
        return None
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    close = x["close"]
    x["ema20"] = close.ewm(span=20, adjust=False).mean()
    x["ema50"] = close.ewm(span=50, adjust=False).mean()
    x["ema200"] = close.ewm(span=200, adjust=False).mean()
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi"] = 100 - 100 / (1 + rs)
    x.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    x.loc[(avg_loss == 0) & (avg_gain == 0), "rsi"] = 50
    prev = close.shift()
    tr = pd.concat([x["high"] - x["low"], (x["high"] - prev).abs(), (x["low"] - prev).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    x["atr_pct"] = x["atr"] / close * 100
    x["vol_ma"] = x["quote_volume"].rolling(20).mean()
    x["quote_vol_ratio"] = x["quote_volume"] / x["vol_ma"].replace(0, np.nan)
    up, down = x["high"].diff(), -x["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=x.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=x.index)
    atr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    x["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    x["support"] = x["low"].shift(1).rolling(72).min()
    x["resistance"] = x["high"].shift(1).rolling(72).max()
    return x.replace([np.inf, -np.inf], np.nan)


def score_market(df: pd.DataFrame, quote_volume_24h: float) -> dict | None:
    x = add_indicators(df).dropna()
    if len(x) < 80:
        return None
    last = x.iloc[-1]
    price, atr_pct, adx, rsi, qvr = [float(last[k]) for k in ["close", "atr_pct", "adx", "rsi", "quote_vol_ratio"]]
    if not all(np.isfinite(v) for v in [price, atr_pct, adx, rsi, qvr]):
        return None
    score, reasons = 0, []
    if 0.45 <= atr_pct <= 3.5:
        score += 25; reasons.append("تقلب مناسب للشبكة")
    elif 0.25 <= atr_pct < 0.45 or 3.5 < atr_pct <= 5:
        score += 12; reasons.append("تقلب مقبول بتحفظ")
    if 8 <= adx <= 28:
        score += 20; reasons.append("قوة اتجاه غير مفرطة")
    elif adx < 8:
        score += 10; reasons.append("سوق هادئ")
    if 38 <= rsi <= 62:
        score += 15; reasons.append("RSI متوازن")
    elif 30 <= rsi < 38 or 62 < rsi <= 70:
        score += 8; reasons.append("RSI مقبول")
    if price > float(last["ema200"]) * 0.94:
        score += 10; reasons.append("السعر ليس في هبوط حاد")
    if float(last["ema50"]) >= float(last["ema200"]) * 0.97:
        score += 10; reasons.append("الاتجاه المتوسط مقبول")
    if qvr >= 0.8:
        score += 10; reasons.append("حجم تداول حديث جيد")
    if quote_volume_24h >= 10_000_000:
        score += 10; reasons.append("سيولة يومية مرتفعة")
    elif quote_volume_24h >= 2_000_000:
        score += 6; reasons.append("سيولة يومية مقبولة")
    if adx > 38:
        score -= 20; reasons.append("خصم بسبب اتجاه قوي")
    if atr_pct > 6:
        score -= 20; reasons.append("خصم بسبب تقلب مرتفع جدًا")
    if rsi < 25 or rsi > 78:
        score -= 15; reasons.append("خصم بسبب RSI متطرف")
    return {"score": int(max(0, min(100, score))), "price": price, "atr": float(last["atr"]), "atr_pct": atr_pct,
            "adx": adx, "rsi": rsi, "quote_volume_24h": quote_volume_24h, "support": float(last["support"]),
            "resistance": float(last["resistance"]), "reasons": reasons, "data": x}


def scan_best_coins(max_symbols: int, min_quote_volume: float) -> pd.DataFrame:
    products = get_products()
    candidates = []
    progress = st.progress(0.0, text="تحميل أحجام التداول من Coinbase...")
    # A small worker pool keeps the scan responsive without flooding the public API.
    def read_volume(product):
        pid = product.get("id")
        stats = get_product_stats(pid)
        base_vol = float(stats.get("volume", 0))
        last = float(stats.get("last", 0))
        return pid, base_vol * last

    completed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(read_volume, p) for p in products]
        for future in as_completed(futures):
            completed += 1
            try:
                pid, qv = future.result()
                if qv >= min_quote_volume:
                    candidates.append((pid, qv))
            except Exception:
                pass
            progress.progress(completed / max(1, len(futures)))
    progress.empty()
    candidates.sort(key=lambda z: z[1], reverse=True)
    candidates = candidates[:max_symbols]
    results = []
    progress = st.progress(0.0, text="تحليل العملات الأعلى سيولة...")
    for i, (pid, qv) in enumerate(candidates, start=1):
        try:
            candles = get_klines(pid, 3600, 300)
            if candles is not None:
                a = score_market(candles, qv)
                if a:
                    results.append({"العملة": pid, "التقييم": a["score"], "حجم تداول 24س USD": round(qv, 0),
                                    "ATR %": round(a["atr_pct"], 2), "ADX": round(a["adx"], 1), "RSI": round(a["rsi"], 1),
                                    "السعر": a["price"], "الأسباب": "، ".join(a["reasons"])})
        except Exception:
            pass
        progress.progress(i / max(1, len(candidates)))
    progress.empty()
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values(["التقييم", "حجم تداول 24س USD"], ascending=[False, False]).reset_index(drop=True)


def round_down(value: float, decimals: int) -> float:
    quantum = Decimal("1").scaleb(-decimals)
    return float(Decimal(str(value)).quantize(quantum, rounding=ROUND_DOWN))


def floor_to_increment(value: float, increment: str) -> float:
    """Round a quantity down to an exchange-provided increment."""
    step = Decimal(str(increment or "0.00000001"))
    if step <= 0:
        step = Decimal("0.00000001")
    val = Decimal(str(value))
    return float((val / step).to_integral_value(rounding=ROUND_DOWN) * step)


def build_grid_plan(product_id: str, capital: float, buy_pct: float, reserve_pct: float,
                    min_order_usd: float, quantity_decimals: int, target_profit_pct: float, fee_pct: float) -> dict:
    """Build an automatic geometric grid with linked buy->sell targets."""
    if capital <= 0:
        raise RuntimeError("رأس المال لازم يكون أكبر من صفر.")
    if buy_pct <= 0 or reserve_pct < 0 or buy_pct + reserve_pct > 100:
        raise RuntimeError("راجع نسب الشراء والاحتياطي؛ مجموعهما لا يمكن أن يتجاوز 100%.")
    if fee_pct < 0 or target_profit_pct <= 0:
        raise RuntimeError("راجع الرسوم وهدف الربح.")

    candles = get_klines(product_id, 3600, 300)
    if candles is None:
        raise RuntimeError("بيانات الشموع غير كافية أو بها فجوات على فريم الساعة.")
    stats = get_product_stats(product_id)
    details = get_product_details(product_id)
    last_price = float(stats.get("last") or 0)
    if not np.isfinite(last_price) or last_price <= 0:
        raise RuntimeError("السعر الحالي من Coinbase غير صالح.")
    qv = float(stats.get("volume", 0)) * last_price
    a = score_market(candles, qv)
    if not a:
        raise RuntimeError("تعذر حساب المؤشرات الفنية.")
    if a["score"] < 40:
        raise RuntimeError(f"تقييم ملاءمة الشبكة منخفض ({a['score']}/100)، راجع عملة أخرى.")

    # Candle close is used for indicators; live ticker price anchors the grid.
    price, atr = last_price, a["atr"]
    support, resistance = a["support"], a["resistance"]
    if not np.isfinite(support) or not np.isfinite(resistance) or atr <= 0:
        raise RuntimeError("الدعم أو المقاومة أو ATR غير متاح.")

    low = max(support - 0.35 * atr, price - 3.0 * atr)
    high = min(resistance + 0.35 * atr, price + 3.0 * atr)
    low, high = min(low, price - atr), max(high, price + atr)
    if low <= 0 or high <= low:
        raise RuntimeError("لم يتمكن المحرك من تكوين نطاق سعري صالح.")
    width_pct = (high - low) / price * 100
    if width_pct < 1.2:
        low, high = max(price - atr, price * 0.995), price + atr
        width_pct = (high - low) / price * 100
    if width_pct > 18:
        raise RuntimeError(f"النطاق المحسوب واسع جدًا ({width_pct:.2f}%). تم رفض الخطة بدل إنشاء شبكة عالية المخاطر.")

    round_trip_fee_pct = 2.0 * fee_pct
    minimum_spacing_pct = round_trip_fee_pct + 0.20
    desired_spacing_pct = max(0.80, a["atr_pct"] * 0.65, minimum_spacing_pct)
    if desired_spacing_pct > 5.0:
        raise RuntimeError(f"التذبذب والرسوم يتطلبان مسافة شبكة {desired_spacing_pct:.2f}%، وهي أكبر من الحد المحافظ 5%.")

    ratio = high / low
    grid_count = min(30, int(np.floor(np.log(ratio) / np.log1p(desired_spacing_pct / 100.0))))
    if grid_count < 3:
        raise RuntimeError("النطاق الحالي لا يسمح بثلاث شبكات على الأقل مع تغطية الرسوم.")
    levels = [low * (ratio ** (i / grid_count)) for i in range(grid_count + 1)]
    gaps_pct = [(levels[i + 1] / levels[i] - 1) * 100 for i in range(grid_count)]
    step_pct = float(np.mean(gaps_pct))
    step = float(np.mean(np.diff(levels)))
    if step_pct + 1e-9 < minimum_spacing_pct:
        raise RuntimeError("المسافة الفعلية بين الشبكات لا تغطي الرسوم وهامش الأمان.")

    # Respect Coinbase quantity increment. These are reference rules only;
    # the user's execution venue may use different increments/minimums.
    base_increment = str(details.get("base_increment") or (10 ** -quantity_decimals))
    min_base_size = float(details.get("base_min_size") or 0)
    exchange_min_quote = float(details.get("min_market_funds") or 0)
    effective_min_order = max(float(min_order_usd), exchange_min_quote)

    buy_budget = capital * buy_pct / 100
    reserve_budget = capital * reserve_pct / 100
    buy_indices = [i for i in range(1, len(levels)) if levels[i] < price * 0.999]
    if not buy_indices:
        raise RuntimeError("لا توجد مستويات شراء أسفل السعر الحالي داخل النطاق.")
    per_order = buy_budget / len(buy_indices)
    if per_order < effective_min_order:
        raise RuntimeError(f"ميزانية كل أمر ({per_order:.2f} USD) أقل من الحد الأدنى ({effective_min_order:.2f} USD). زوّد رأس المال أو قلل عدد المستويات.")

    orders = []
    for idx, level_i in enumerate(buy_indices, 1):
        level = levels[level_i]
        # The linked take-profit is exactly the next grid level, not an unrelated target.
        target = levels[level_i + 1]
        gross = (target / level - 1) * 100
        net = gross - round_trip_fee_pct
        qty = floor_to_increment(per_order / level, base_increment)
        notional = qty * level
        if qty < min_base_size or notional < effective_min_order:
            continue
        orders.append({"#": len(orders) + 1, "النوع": "شراء معلّق", "السعر": level, "الكمية": qty,
                       "القيمة USD": notional, "هدف البيع المرتبط": target,
                       "ربح إجمالي %": gross, "صافي بعد رسوم الجهتين %": net,
                       "شرط التنفيذ": "عند وصول السعر للمستوى", "الحالة": "مقترح - غير منفذ"})
    if not orders:
        raise RuntimeError("لم يتبق أي مستوى شراء بعد تطبيق دقة الكمية والحد الأدنى للأمر.")
    actual = sum(o["القيمة USD"] for o in orders)
    if actual > buy_budget * 1.001:
        raise RuntimeError("تجاوزت الخطة ميزانية الشراء المحددة.")

    # Sell ladder above spot is shown as conditional inventory orders only.
    sell_levels = [v for v in levels if v > price * 1.001]
    sell_orders = [{"#": len(orders) + i, "النوع": "بيع مشروط بامتلاك العملة", "السعر": lv,
                    "الكمية": "تُحدد حسب الرصيد المتاح", "القيمة USD": "—", "هدف البيع المرتبط": "—",
                    "ربح إجمالي %": "—", "صافي بعد رسوم الجهتين %": "—",
                    "شرط التنفيذ": "لا يُرسل إلا مقابل رصيد مملوك", "الحالة": "مستوى مرجعي فقط"}
                   for i, lv in enumerate(sell_levels, 1)]
    all_orders = orders + sell_orders

    # Conservative historical cycle simulation: a buy touch must occur first;
    # its target is counted only on a later candle, avoiding same-candle optimism.
    sim = candles.tail(240).reset_index(drop=True)
    cycles, gross_pnl, net_pnl = 0, 0.0, 0.0
    per_trade_budget = actual / max(1, len(orders))
    for order in orders:
        entry, target = float(order["السعر"]), float(order["هدف البيع المرتبط"])
        holding = False
        for j in range(len(sim)):
            lo, hi = float(sim.iloc[j]["low"]), float(sim.iloc[j]["high"])
            if not holding and lo <= entry:
                holding = True
                continue
            if holding and hi >= target:
                qty_sim = per_trade_budget / entry
                g = qty_sim * (target - entry)
                fees = qty_sim * entry * fee_pct / 100 + qty_sim * target * fee_pct / 100
                gross_pnl += g
                net_pnl += g - fees
                cycles += 1
                holding = False
    sim_return_pct = net_pnl / max(actual, 1e-12) * 100

    return {"product_id": product_id, "score": a["score"], "price": price,
            "candle_close": float(candles.iloc[-1]["close"]), "last_candle_time": int(candles.iloc[-1]["time"]),
            "low": low, "high": high, "grid_count": grid_count, "active_buy_levels": len(orders),
            "active_sell_levels": len(sell_orders), "step": step, "step_pct": step_pct,
            "width_pct": width_pct, "atr_pct": a["atr_pct"], "adx": a["adx"], "rsi": a["rsi"],
            "support": support, "resistance": resistance, "buy_budget": buy_budget,
            "reserve_budget": reserve_budget, "actual_buy_budget": actual, "per_order_budget": per_order,
            "orders": all_orders, "buy_orders": orders, "sell_orders": sell_orders,
            "quantity_increment": base_increment, "min_base_size": min_base_size,
            "effective_min_order": effective_min_order, "target_profit_pct": step_pct,
            "fee_pct": fee_pct, "round_trip_fee_pct": round_trip_fee_pct,
            "minimum_spacing_pct": minimum_spacing_pct, "quote_volume_24h": qv,
            "backtest_cycles": cycles, "backtest_gross_pnl": gross_pnl,
            "backtest_net_pnl": net_pnl, "backtest_return_pct": sim_return_pct,
            "backtest_candles": len(sim)}


# ----------------------------- USER INTERFACE -----------------------------
st.title("Adaptive Grid PRO — Coinbase Data / Manual Execution")
st.caption("بيانات السوق من Coinbase فقط | تحليل مستقل | لا يوجد ربط بحساب تداول أو إرسال أوامر")
st.info("التطبيق يجلب الأسعار والشموع من Coinbase Exchange API العامة. كل أوامر الشراء والبيع مجرد مقترحات قابلة للتعديل والتصدير؛ التنفيذ يدوي بالكامل على المنصة التي تختارها.")

with st.sidebar:
    st.header("إعدادات فحص السوق")
    scan_limit = st.slider("عدد العملات الأعلى سيولة للتحليل", 5, 60, DEFAULT_SCAN_LIMIT)
    min_quote_volume = st.number_input("أقل حجم تداول يومي تقديري (USD)", min_value=100_000.0, max_value=100_000_000.0,
                                       value=1_000_000.0, step=250_000.0, format="%.0f")
    st.divider()
    st.header("إعدادات خطة الشبكة")
    capital = st.number_input("رأس المال الكلي (USD)", min_value=20.0, max_value=1_000_000.0, value=500.0, step=25.0)
    buy_pct = st.slider("النسبة المخصصة لمستويات الشراء %", 10, 95, 75)
    reserve_pct = st.slider("احتياطي نقدي %", 0, 70, 15)
    min_order_usd = st.number_input("الحد الأدنى لقيمة الأمر (USD)", min_value=1.0, max_value=500.0, value=10.0, step=1.0)
    target_profit_pct = st.number_input("هدف الربح الإجمالي لكل دورة % (والمحرك يرفعه عند الحاجة لتغطية الرسوم)", min_value=0.1, max_value=20.0, value=1.0, step=0.1)
    fee_pct = st.number_input("رسوم تقديرية لكل جهة % (عدّلها حسب منصتك)", min_value=0.0, max_value=2.0, value=0.2, step=0.01)
    if buy_pct + reserve_pct > 100:
        st.error("مجموع الشراء والاحتياطي لا يمكن أن يتجاوز 100%.")

if "scan_results" not in st.session_state:
    st.session_state.scan_results = pd.DataFrame()
if "preview_plan" not in st.session_state:
    st.session_state.preview_plan = None

c1, c2 = st.columns([1, 1])
with c1:
    if st.button("فحص السوق واختيار أفضل العملات", use_container_width=True):
        try:
            with st.spinner("جاري جلب البيانات وتحليل العملات..."):
                st.session_state.scan_results = scan_best_coins(scan_limit, float(min_quote_volume))
            if st.session_state.scan_results.empty:
                st.warning("لم يتم العثور على عملات مطابقة. قلل حد السيولة أو أعد المحاولة لاحقًا.")
        except Exception as exc:
            st.error(f"فشل الفحص: {exc}")
with c2:
    if st.button("تحديث بيانات Coinbase", use_container_width=True):
        get_products.clear(); get_product_details.clear(); get_product_stats.clear(); get_klines.clear()
        st.rerun()

scan_df = st.session_state.scan_results
if not scan_df.empty:
    st.subheader("أفضل العملات المرشحة لاستراتيجية Grid")
    st.dataframe(scan_df, use_container_width=True, hide_index=True)
    suggested = str(scan_df.iloc[0]["العملة"])
else:
    suggested = "BTC-USD"
    st.caption("ابدأ بفحص السوق لعرض قائمة العملات. ويمكنك إدخال زوج Coinbase يدويًا.")

product_id = st.text_input("زوج العملة على Coinbase (مثال: BTC-USD)", value=st.session_state.get("selected_product", suggested)).strip().upper()
st.session_state.selected_product = product_id
if product_id and "-" not in product_id:
    st.warning("اكتب الزوج بصيغة Coinbase مثل BTC-USD.")

if st.button("حلّل العملة وحدد النطاق وعدد الشبكات تلقائيًا", type="primary", use_container_width=True):
    try:
        if buy_pct + reserve_pct > 100:
            raise RuntimeError("نسب التوزيع تتجاوز 100%.")
        plan = build_grid_plan(product_id, float(capital), float(buy_pct), float(reserve_pct),
                               float(min_order_usd), 8, float(target_profit_pct), float(fee_pct))
        st.session_state.preview_plan = plan
    except Exception as exc:
        st.session_state.preview_plan = None
        st.error(f"تعذر إنشاء الخطة: {exc}")

plan = st.session_state.preview_plan
if plan:
    st.success(f"خطة تحليلية للزوج {plan['product_id']} — تقييم ملاءمة الشبكة {plan['score']}/100")
    cols = st.columns(4)
    cols[0].metric("السعر المرجعي الحالي", f"{plan['price']:.8g} USD")
    cols[1].metric("حد الشبكة الأدنى", f"{plan['low']:.8g}")
    cols[2].metric("حد الشبكة الأعلى", f"{plan['high']:.8g}")
    cols[3].metric("الشبكات / المسافة", f"{plan['grid_count']} · {plan['step_pct']:.2f}%")
    st.write({"حجم النطاق %": round(plan["width_pct"], 2), "ATR %": round(plan["atr_pct"], 2), "ADX": round(plan["adx"], 1),
              "RSI": round(plan["rsi"], 1), "الدعم": plan["support"], "المقاومة": plan["resistance"],
              "عدد الشبكات الكلي": plan["grid_count"], "مستويات الشراء": plan["active_buy_levels"],
              "مستويات البيع المشروطة برصيد": plan["active_sell_levels"],
              "إغلاق آخر شمعة (للمؤشرات)": plan["candle_close"],
              "أقل مسافة مطلوبة لتغطية الرسوم": round(plan["minimum_spacing_pct"], 3),
              "الرسوم التقديرية ذهاب وعودة %": round(plan["round_trip_fee_pct"], 3),
              "ميزانية الشراء المستخدمة": round(plan["actual_buy_budget"], 4),
              "الاحتياطي النقدي": round(plan["reserve_budget"], 4), "زيادة الكمية المعتمدة من Coinbase": plan["quantity_increment"],
              "الحد الأدنى للأمر USD": plan["effective_min_order"],
              "السيولة اليومية التقديرية USD": round(plan["quote_volume_24h"], 0)})
    st.subheader("جدول الأوامر المقترحة — قابل للتعديل")
    orders_df = pd.DataFrame(plan["orders"])
    edited = st.data_editor(orders_df, use_container_width=True, hide_index=True, num_rows="dynamic", key="manual_orders_editor",
                            column_config={"الحالة": st.column_config.SelectboxColumn(options=["مقترح - غير منفذ", "تم إدخال الأمر", "تم التنفيذ", "ملغي", "تجاهل"], required=True)})
    csv = edited.to_csv(index=False).encode("utf-8-sig")
    st.download_button("تحميل جدول الأوامر CSV", data=csv, file_name=f"{plan['product_id'].replace('-', '_')}_grid_orders.csv", mime="text/csv", use_container_width=True)
    st.info("أوامر الشراء لها هدف بيع مرتبط بالمستوى التالي. مستويات البيع الأعلى من السعر الحالي مرجعية ومشروطة بامتلاك العملة؛ لا تبيع رصيدًا غير موجود. قواعد Coinbase المعروضة مرجعية فقط وقد تختلف عن منصة التنفيذ اليدوي.")
    net_values = [float(o["صافي بعد رسوم الجهتين %"]) for o in plan["buy_orders"]]
    st.metric("صافي هامش الدورة النموذجي بعد الرسوم", f"{np.mean(net_values):.2f}%")
    st.subheader("اختبار تاريخي مبسط على آخر الشموع المتاحة")
    bt1, bt2, bt3 = st.columns(3)
    bt1.metric("دورات شراء ثم بيع مكتملة", plan["backtest_cycles"])
    bt2.metric("صافي ربح المحاكاة USD", f"{plan['backtest_net_pnl']:.4f}")
    bt3.metric("العائد على ميزانية الشراء %", f"{plan['backtest_return_pct']:.2f}%")
    st.caption(f"المحاكاة استخدمت {plan['backtest_candles']} شمعة ساعة، وتطلبت أن يحدث لمس الشراء قبل البيع في شمعة لاحقة. دي محاكاة مبسطة وليست ضمانًا أو اختبار تنفيذ واقعيًا.")
    st.warning("السعر المرجعي من آخر سعر متاح في Coinbase، بينما المؤشرات محسوبة من إغلاق آخر شمعة ساعة. راجع وقت التحديث وقواعد الزوج في منصة التنفيذ قبل أي أمر.")

st.divider()
st.caption(f"Adaptive Grid PRO v{APP_VERSION} | Coinbase public market data | Manual execution only | No exchange trading credentials")

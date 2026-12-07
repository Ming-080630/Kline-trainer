import base64
from io import BytesIO
from pathlib import Path
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
import streamlit as st
import yfinance as yf


APP_DIR = Path(__file__).resolve().parent

WINDOW_SIZE = 25
MAX_QUIZ_ATTEMPTS = 500
MAX_DECISION_ATTEMPTS_PER_TICKER = 300
OHLC_COLUMNS = ["Open", "High", "Low", "Close"]


PATTERN_DB = {
    "鎚子線 (Hammer / Pin Bar)": {
        "desc": "下影線至少為實體 2 倍，上影線不超過實體；實體須大於全日波幅 10%，以排除十字星。",
        "psychology": "空頭盤中打壓後買盤收復失土，下方出現承接；若位於跌勢末端，可能預示反轉，仍需後續確認。",
    },
    "流星線 (Shooting Star)": {
        "desc": "上影線至少為實體 2 倍，下影線不超過實體；實體須大於全日波幅 10%，以排除十字星。",
        "psychology": "多頭拉高後遭賣壓打回，上方供給強勁；若出現在漲勢末端，可能代表上攻動能轉弱。",
    },
    "看漲吞噬 (Bullish Engulfing)": {
        "desc": "前日陰 K、今日陽 K；今日開盤不高於前日收盤，收盤不低於前日開盤，實體完全吞噬前日。",
        "psychology": "買方收復前日賣方控制的整段實體，顯示多方取得主動權，跌勢可能轉折。",
    },
    "十字星 (Doji)": {
        "desc": "開收盤差距不超過當日高低波幅的 10%；零波幅或無效價格不列為型態。",
        "psychology": "多空拉鋸後價格回到開盤附近，顯示猶豫與動能暫停；方向需由趨勢與後續 K 棒確認。",
    },
    "看跌吞噬 (Bearish Engulfing)": {
        "desc": "前日陽 K、今日陰 K；今日開盤不低於前日收盤，收盤不高於前日開盤，實體完全吞噬前日。",
        "psychology": "賣方從高處全面壓回，吞沒前日買盤成果，顯示空方取得主導權。",
    },
    "倒鎚子線 (Inverted Hammer)": {
        "desc": "前三日收盤整體下降，當日實體中點位於前三日高低區間下半部；上影線至少為實體 2 倍，下影線不超過實體 0.5 倍。",
        "psychology": "下跌後買方開始試探上方價位，雖遭壓回仍顯示反攻意圖，需後續陽線確認。",
    },
    "上吊線 (Hanging Man)": {
        "desc": "前三日收盤整體上升，當日實體中點位於前三日高低區間上半部；下影線至少為實體 2 倍，上影線不超過實體 0.5 倍。",
        "psychology": "高檔曾出現明顯拋售，雖收復多數跌幅，仍暴露賣壓；後續跌破可確認轉弱。",
    },
    "大陽線 (Long Bullish)": {
        "desc": "收盤高於開盤，陽線實體佔當日高低波幅至少 80%。",
        "psychology": "買盤幾乎控制整個交易區間，顯示強勁上攻動能；高檔追價仍需考量位置。",
    },
    "大陰線 (Long Bearish)": {
        "desc": "收盤低於開盤，陰線實體佔當日高低波幅至少 80%。",
        "psychology": "賣盤控制大部分交易區間，反彈承接不足，顯示下行動能強勁。",
    },
    "看漲孕線 (Bullish Harami)": {
        "desc": "前日為實體大於波幅 50% 的陰 K，今日陽 K 實體完全包含於前日實體內。",
        "psychology": "強烈下跌後賣壓收斂，買方在前日實體內反攻，可能是跌勢休止或反轉前兆。",
    },
    "看跌孕線 (Bearish Harami)": {
        "desc": "前日為實體大於波幅 50% 的陽 K，今日陰 K 實體完全包含於前日實體內。",
        "psychology": "強烈上漲後買方後繼乏力，賣方開始反擊，可能是漲勢停頓或轉弱訊號。",
    },
    "刺透型態 (Piercing Line)": {
        "desc": "前日陰 K，今日陽 K 開盤低於前日低點或收盤；今日收盤高於前日實體中點。完全覆蓋者優先歸為看漲吞噬。",
        "psychology": "跳低開盤後買方反攻，收復前日實體過半，顯示低檔承接與空方動能衰退。",
    },
    "烏雲罩頂 (Dark Cloud Cover)": {
        "desc": "前日陽 K，今日陰 K 開盤高於前日高點或收盤；今日收盤低於前日實體中點。完全覆蓋者優先歸為看跌吞噬。",
        "psychology": "跳高開盤後賣壓湧現，侵蝕前日漲幅過半，顯示高檔供給開始壓倒買盤。",
    },
    "早晨之星 (Morning Star)": {
        "desc": "前兩日長陰 K（實體 > 波幅 50%）；前日小星線（實體 < 波幅 25%，開盤低於長陰 K 收盤）；今日長陽 K（實體 > 波幅 50%），收盤高於長陰 K 實體中點。",
        "psychology": "強烈賣壓後出現猶豫，接著買盤收復大半失地，呈現空方退潮、多方接手的三日轉折。",
    },
    "黃昏之星 (Evening Star)": {
        "desc": "前兩日長陽 K（實體 > 波幅 50%）；前日小星線（實體 < 波幅 25%，開盤高於長陽 K 收盤）；今日長陰 K（實體 > 波幅 50%），收盤低於長陽 K 實體中點。",
        "psychology": "強烈買盤後上攻停滯，接著賣盤壓回大半漲幅，呈現多方衰退、空方接手的三日轉折。",
    },
}


def _candle(row):
    """Normalize and validate one real OHLC bar without modifying the input."""
    if row is None:
        return None
    try:
        open_p, high_p, low_p, close_p = (
            float(row[column]) for column in OHLC_COLUMNS
        )
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None
    if not all(np.isfinite(v) for v in (open_p, high_p, low_p, close_p)):
        return None
    if high_p <= low_p or high_p < max(open_p, close_p) or low_p > min(open_p, close_p):
        return None
    return {
        "open": open_p, "high": high_p, "low": low_p, "close": close_p,
        "body": abs(close_p - open_p), "range": high_p - low_p,
        "upper": high_p - max(open_p, close_p),
        "lower": min(open_p, close_p) - low_p,
        "mid": (open_p + close_p) / 2,
    }


def identify_pattern(curr, prev=None, prev2=None, prev3=None):
    """Deterministic OHLC classifier; prev3 supplies three *preceding* days.

    Priority: Doji, three-bar reversals, engulfing, piercing/cloud,
    harami, contextual shadows, original shadows, long bodies.
    Overall three-day trend compares prev.Close with prev3.Close.
    High/low location compares the current body midpoint with the
    midpoint of the preceding three days' combined high-low range.
    Randomness is used only to select historical quiz windows.
    """
    c, p, p2, p3 = (_candle(row) for row in (curr, prev, prev2, prev3))
    if c is None:
        return None

    if c["body"] <= c["range"] * 0.1:
        return "十字星 (Doji)"

    bullish = c["close"] > c["open"]
    bearish = c["close"] < c["open"]
    if p is not None and p2 is not None:
        star = p["body"] < p["range"] * 0.25
        if star and p2["body"] > p2["range"] * 0.5 and c["body"] > c["range"] * 0.5:
            if (
                p2["close"] < p2["open"] and p["open"] < p2["close"]
                and bullish and c["close"] > p2["mid"]
            ):
                return "早晨之星 (Morning Star)"
            if (
                p2["close"] > p2["open"] and p["open"] > p2["close"]
                and bearish and c["close"] < p2["mid"]
            ):
                return "黃昏之星 (Evening Star)"

    if p is not None:
        prev_bullish = p["close"] > p["open"]
        prev_bearish = p["close"] < p["open"]
        if prev_bearish and bullish and c["open"] <= p["close"] and c["close"] >= p["open"]:
            return "看漲吞噬 (Bullish Engulfing)"
        if prev_bullish and bearish and c["open"] >= p["close"] and c["close"] <= p["open"]:
            return "看跌吞噬 (Bearish Engulfing)"
        if (
            prev_bearish and bullish
            and (c["open"] < p["low"] or c["open"] < p["close"])
            and c["close"] > p["mid"]
        ):
            return "刺透型態 (Piercing Line)"
        if (
            prev_bullish and bearish
            and (c["open"] > p["high"] or c["open"] > p["close"])
            and c["close"] < p["mid"]
        ):
            return "烏雲罩頂 (Dark Cloud Cover)"
        if p["body"] > p["range"] * 0.5:
            if prev_bearish and bullish and c["open"] >= p["close"] and c["close"] <= p["open"]:
                return "看漲孕線 (Bullish Harami)"
            if prev_bullish and bearish and c["open"] <= p["close"] and c["close"] >= p["open"]:
                return "看跌孕線 (Bearish Harami)"

    if p is not None and p2 is not None and p3 is not None:
        context_mid = (
            max(bar["high"] for bar in (p3, p2, p))
            + min(bar["low"] for bar in (p3, p2, p))
        ) / 2
        if (
            p["close"] > p3["close"] and c["mid"] >= context_mid
            and c["lower"] >= c["body"] * 2 and c["upper"] <= c["body"] * 0.5
        ):
            return "上吊線 (Hanging Man)"
        if (
            p["close"] < p3["close"] and c["mid"] <= context_mid
            and c["upper"] >= c["body"] * 2 and c["lower"] <= c["body"] * 0.5
        ):
            return "倒鎚子線 (Inverted Hammer)"

    if c["lower"] >= c["body"] * 2 and c["upper"] <= c["body"]:
        return "鎚子線 (Hammer / Pin Bar)"
    if c["upper"] >= c["body"] * 2 and c["lower"] <= c["body"]:
        return "流星線 (Shooting Star)"
    if c["body"] >= c["range"] * 0.8:
        if bullish:
            return "大陽線 (Long Bullish)"
        if bearish:
            return "大陰線 (Long Bearish)"
    return None


def detect_pattern(df, idx):
    """Compatibility wrapper that provides all needed preceding candles."""
    if not isinstance(idx, (int, np.integer)) or idx < 0 or idx >= len(df):
        return None
    return identify_pattern(
        df.iloc[idx],
        df.iloc[idx - 1] if idx >= 1 else None,
        df.iloc[idx - 2] if idx >= 2 else None,
        df.iloc[idx - 3] if idx >= 3 else None,
    )


@st.cache_resource(show_spinner=False)
def load_data():
    """Cache SPY, QQQ and GLD in server memory across reruns and sessions.

    This is not disk persistence: restart/clear requires another download.
    Network timeouts and unavailable responses are handled below.
    """
    data = {}
    for ticker in ("SPY", "QQQ", "GLD"):
        try:
            df = yf.download(
                ticker, period="5y", interval="1d", progress=False,
                auto_adjust=True, threads=False, timeout=15,
            )
            if df is None or df.empty:
                continue
            df = df.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if not set(OHLC_COLUMNS).issubset(df.columns):
                continue
            df = df.sort_index()
            df = df.loc[~df.index.duplicated(keep="last")]
            df[OHLC_COLUMNS] = df[OHLC_COLUMNS].apply(pd.to_numeric, errors="coerce")
            df = df.dropna(subset=OHLC_COLUMNS)
            finite = np.isfinite(df[OHLC_COLUMNS]).all(axis=1)
            valid = (
                finite & (df["High"] > df["Low"])
                & (df["High"] >= df[["Open", "Close"]].max(axis=1))
                & (df["Low"] <= df[["Open", "Close"]].min(axis=1))
            )
            df = df.loc[valid].copy()
            df.index.name = "Date"
            df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
            df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
            if len(df) >= WINDOW_SIZE:
                data[ticker] = df
        except Exception:
            # One failed provider response must not disable the other symbol.
            continue
    return data


def _quiz_slice(ticker, df, idx, pattern, fallback=False):
    sub_df = df.iloc[idx - WINDOW_SIZE + 1:idx + 1].copy()
    date = str(sub_df.index[-1])[:10]
    sub_df.index.name = "Date"
    options = []
    if pattern in PATTERN_DB:
        distractors = random.sample(
            [name for name in PATTERN_DB if name != pattern], 3
        )
        options = [pattern, *distractors]
        random.shuffle(options)
    return {
        "ticker": ticker,
        "df": sub_df.reset_index(),
        "correct": pattern,
        "options": options,
        "date": date,
        "fallback": fallback,
    }


def generate_quiz():
    """Inspect at most 500 randomly sampled historical bars; never invent labels."""
    eligible = {
        ticker: df for ticker, df in load_data().items()
        if len(df) >= WINDOW_SIZE and set(OHLC_COLUMNS).issubset(df.columns)
    }
    if not eligible:
        return None

    tickers = list(eligible)
    # Choose a desired category to improve exposure to rarer multi-bar patterns.
    desired = random.choice(list(PATTERN_DB))
    matches = {}
    for _ in range(MAX_QUIZ_ATTEMPTS):
        ticker = random.choice(tickers)
        df = eligible[ticker]
        idx = random.randrange(WINDOW_SIZE - 1, len(df))
        pattern = detect_pattern(df, idx)
        if pattern in PATTERN_DB:
            candidate = (ticker, idx)
            matches.setdefault(pattern, []).append(candidate)
            if pattern == desired:
                return _quiz_slice(ticker, df, idx, pattern)

    # After 500 attempts, choose a real observed category if possible.
    # No further scanning or retry loop is allowed.
    if matches:
        pattern = random.choice(list(matches))
        ticker, idx = random.choice(matches[pattern])
        return _quiz_slice(ticker, eligible[ticker], idx, pattern, fallback=True)

    # A random safe window with no label becomes ungraded observation practice.
    ticker = random.choice(tickers)
    df = eligible[ticker]
    idx = random.randrange(WINDOW_SIZE - 1, len(df))
    return _quiz_slice(ticker, df, idx, None, fallback=True)


@st.cache_resource(show_spinner=False)
def apple_touch_icon():
    icon = APP_DIR / "kline_trainer.ico"
    if not icon.is_file():
        return ""
    try:
        with Image.open(icon) as source:
            output = BytesIO()
            source.convert("RGBA").resize((180, 180)).save(output, format="PNG")
        return base64.b64encode(output.getvalue()).decode("ascii")
    except OSError:
        return ""


def draw_chart(quiz, marker="Signal Bar ⬆"):
    """Render both training tabs with a shared interactive Plotly chart."""
    df = quiz["df"]
    dates = pd.to_datetime(df["Date"])
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=dates, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        hoverinfo="skip",
        hoverlabel=dict(bgcolor="#000000", font=dict(color="#ffffff", size=15)),
    ))
    for column, label, color in (
        ("EMA20", "EMA 20", "#2962FF"),
        ("EMA50", "EMA 50", "#FF6D00"),
    ):
        fig.add_trace(go.Scatter(
            x=dates, y=df[column], mode="lines", name=label,
            line=dict(color=color, width=2),
            hoverlabel=dict(bgcolor="#000000", font=dict(color="#ffffff", size=15)),
            hovertemplate=label + ": %{y:.4f}<extra></extra>",
        ))
    # A transparent Scatter provides consistent OHLC hover templates across
    # Plotly versions, including versions without Candlestick.hovertemplate.
    fig.add_trace(go.Scatter(
        x=dates, y=df["Close"], mode="markers", name="OHLC",
        marker=dict(size=12, color="rgba(0,0,0,0)"), showlegend=False,
        customdata=df[OHLC_COLUMNS].to_numpy(),
        hoverlabel=dict(bgcolor="#000000", font=dict(color="#ffffff", size=15)),
        hovertemplate=(
            "Date: %{x|%Y-%m-%d}<br>"
            "Open: %{customdata[0]:.4f}<br>"
            "High: %{customdata[1]:.4f}<br>"
            "Low: %{customdata[2]:.4f}<br>"
            "Close: %{customdata[3]:.4f}<extra></extra>"
        ),
    ))
    fig.add_annotation(
        x=dates.iloc[-1], y=float(df.iloc[-1]["Low"]),
        text=f"<b>{marker}</b>", showarrow=True, arrowhead=2,
        arrowcolor="#00E676", arrowwidth=2, ax=0, ay=45,
        font=dict(color="#00E676", size=14),
        bgcolor="rgba(0, 0, 0, 0)", borderpad=3,
    )
    spike_style = dict(
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikedash="dash", spikecolor="#8b949e", spikethickness=1,
        gridcolor="#21262d", showgrid=False, zeroline=False,
    )
    fig.update_xaxes(
        **spike_style, rangeslider_visible=False,
        tickformat="%m/%d", hoverformat="%Y-%m-%d",
    )
    fig.update_yaxes(**spike_style, automargin=True)
    fig.update_layout(
        template="plotly_dark", title=f"{quiz['ticker']} - Daily Chart",
        plot_bgcolor="#161b22", paper_bgcolor="#161b22",
        font=dict(family="Arial, sans-serif", color="#c9d1d9"),
        hovermode="x unified", spikedistance=-1, hoverdistance=-1,
        hoverlabel=dict(
            bgcolor="#000000", bordercolor="#64748b",
            font=dict(color="#ffffff", size=15, family="Arial, sans-serif"),
        ),
        dragmode="pan", height=520,
        margin=dict(l=15, r=15, t=70, b=75),
        legend=dict(
            orientation="h", y=1.02, x=0,
            bgcolor="#0d1117",
            bordercolor="#30363d", borderwidth=1,
            font=dict(color="#ffffff", size=13),
        ),
    )
    st.plotly_chart(
        fig, use_container_width=True, theme=None,
        config={"displayModeBar": False, "scrollZoom": False, "responsive": True},
    )


def _decision_pattern_class(pattern):
    """Classify the existing candle labels by their directional character."""
    bullish = {
        "鎚子線 (Hammer / Pin Bar)", "看漲吞噬 (Bullish Engulfing)",
        "刺透型態 (Piercing Line)", "早晨之星 (Morning Star)",
        "看漲孕線 (Bullish Harami)", "倒鎚子線 (Inverted Hammer)",
    }
    bearish = {
        "流星線 (Shooting Star)", "看跌吞噬 (Bearish Engulfing)",
        "烏雲罩頂 (Dark Cloud Cover)", "黃昏之星 (Evening Star)",
        "看跌孕線 (Bearish Harami)", "上吊線 (Hanging Man)",
    }
    neutral = {
        "十字星 (Doji)", "大陽線 (Long Bullish)", "大陰線 (Long Bearish)",
    }
    if pattern in bullish:
        return "偏多"
    if pattern in bearish:
        return "偏空"
    if pattern in neutral:
        return "中性／力道"
    return "普通／無明確方向"


def _decision_checks(df):
    """Evaluate parallel long and short SOPs using trends, locations and patterns."""
    empty = {
        "buy": {"trend": False, "location": False, "signal": False, "risk": False},
        "short": {"trend": False, "location": False, "signal": False, "risk": False},
        "pattern": None,
        "pattern_class": "普通／無明確方向",
    }
    if len(df) < 6:
        return empty
    current = df.iloc[-1]
    close = float(current["Close"])
    high = float(current["High"])
    low = float(current["Low"])
    ema20 = float(current["EMA20"])
    ema50 = float(current["EMA50"])
    prior_ema20 = float(df.iloc[-6]["EMA20"])
    pattern = detect_pattern(df, len(df) - 1)
    pattern_class = _decision_pattern_class(pattern)

    buy_trend = close > ema20 > ema50 and ema20 > prior_ema20
    buy_location = bool(
        ema20 > 0 and abs(low - ema20) / ema20 <= 0.02
        and close / ema20 <= 1.03
    )
    short_trend = close < ema20 < ema50 and ema20 < prior_ema20
    # Require a rally into falling EMA resistance without an extended breakdown.
    resistance = [level for level in (ema20, ema50) if level > 0 and abs(high - level) / level <= 0.02]
    short_location = bool(
        resistance and close <= max(resistance) * 1.01
        and close / ema20 >= 0.97 if ema20 > 0 else False
    )

    buy_signals = {
        "鎚子線 (Hammer / Pin Bar)", "看漲吞噬 (Bullish Engulfing)",
        "刺透型態 (Piercing Line)", "早晨之星 (Morning Star)",
        "看漲孕線 (Bullish Harami)", "倒鎚子線 (Inverted Hammer)",
    }
    short_signals = {
        "流星線 (Shooting Star)", "看跌吞噬 (Bearish Engulfing)",
        "烏雲罩頂 (Dark Cloud Cover)", "黃昏之星 (Evening Star)",
        "看跌孕線 (Bearish Harami)", "上吊線 (Hanging Man)",
    }
    # Long/short force candles are usable only with matching trend and location.
    if pattern == "大陽線 (Long Bullish)" and buy_trend and buy_location:
        buy_signals.add(pattern)
    if pattern == "大陰線 (Long Bearish)" and short_trend and short_location:
        short_signals.add(pattern)
    risk = bool(high > low and np.isfinite([high, low, close]).all())
    return {
        "buy": {
            "trend": bool(buy_trend), "location": bool(buy_location),
            "signal": pattern in buy_signals, "risk": risk,
        },
        "short": {
            "trend": bool(short_trend), "location": bool(short_location),
            "signal": pattern in short_signals, "risk": risk,
        },
        "pattern": pattern,
        "pattern_class": pattern_class,
    }


def _decision_signal_explanation(df):
    """Return the actual candle classification and a specific long-side reason."""
    pattern = detect_pattern(df, len(df) - 1) if len(df) else None
    current = _candle(df.iloc[-1]) if len(df) else None
    previous = _candle(df.iloc[-2]) if len(df) > 1 else None
    # Give the decision report explicit bearish names even where the quiz
    # classifier's existing priority assigns an overlapping candle elsewhere.
    if current is not None and current["close"] < current["open"]:
        if (
            current["body"] >= current["range"] * 0.8
            and pattern not in {"看跌吞噬 (Bearish Engulfing)"}
        ):
            pattern = "大陰線 (Long Bearish)"
        if (
            previous is not None
            and previous["close"] > previous["open"]
            and current["open"] >= previous["close"]
            and current["close"] <= previous["open"]
        ):
            pattern = "看跌吞噬 (Bearish Engulfing)"
    name = pattern or "普通 K 棒 (無反轉特徵)"
    bearish_patterns = {
        "流星線 (Shooting Star)",
        "上吊線 (Hanging Man)",
        "大陰線 (Long Bearish)",
        "看跌吞噬 (Bearish Engulfing)",
        "看跌孕線 (Bearish Harami)",
        "烏雲罩頂 (Dark Cloud Cover)",
        "黃昏之星 (Evening Star)",
    }
    indecision_patterns = {
        "十字星 (Doji)",
        "看漲孕線 (Bullish Harami)",
        "看跌孕線 (Bearish Harami)",
    }
    if pattern in indecision_patterns:
        reason = "多空處於僵持猶豫，尚未出現多頭表態訊號。"
    elif pattern in bearish_patterns:
        reason = "當前出現明顯賣壓/空頭型態，此處做多極易遭摜壓。"
    elif pattern is None:
        reason = "下影線長度不足（未達實體 2 倍），亦非看漲吞噬，缺少多頭強勢拒絕破位的扳機訊號。"
    else:
        reason = "雖辨識到型態，但它不在本 SOP 允許的做多訊號清單內。"
    return name, reason


def generate_decision_quiz():
    """Select a balanced target and find a real matching three-way setup."""
    eligible = {
        ticker: df for ticker, df in load_data().items()
        if len(df) >= WINDOW_SIZE + 15
    }
    if not eligible:
        return None
    target_type = random.choice(("BUY_SETUP", "SHORT_SETUP", "PASS_SETUP"))
    tickers = list(eligible)
    random.shuffle(tickers)
    candidate = None

    def matches(checks):
        buy_ok = all(checks["buy"].values())
        short_ok = all(checks["short"].values())
        if target_type == "BUY_SETUP":
            return buy_ok
        if target_type == "SHORT_SETUP":
            return short_ok
        return not buy_ok and not short_ok

    for ticker in tickers:
        df = eligible[ticker]
        attempts = min(MAX_DECISION_ATTEMPTS_PER_TICKER, len(df) - WINDOW_SIZE - 14)
        for _ in range(attempts):
            idx = random.randrange(WINDOW_SIZE - 1, len(df) - 15)
            window = df.iloc[idx - WINDOW_SIZE + 1:idx + 1].copy()
            checks = _decision_checks(window)
            if matches(checks):
                candidate = (ticker, df, idx, window, checks)
                break
        if candidate is not None:
            break

    # A single bounded chronological fallback scan prevents unbounded retries.
    if candidate is None:
        fallback = []
        for ticker in tickers:
            df = eligible[ticker]
            for idx in range(WINDOW_SIZE - 1, len(df) - 15):
                window = df.iloc[idx - WINDOW_SIZE + 1:idx + 1]
                checks = _decision_checks(window)
                if matches(checks):
                    fallback.append((ticker, df, idx, window.copy(), checks))
                    if len(fallback) >= 100:
                        break
            if fallback:
                break
        if fallback:
            candidate = random.choice(fallback)
    if candidate is None:
        # Reclassify only if the requested class is absent from available data.
        target_type = "PASS_SETUP"
        for ticker in tickers:
            df = eligible[ticker]
            for idx in range(WINDOW_SIZE - 1, len(df) - 15):
                window = df.iloc[idx - WINDOW_SIZE + 1:idx + 1].copy()
                checks = _decision_checks(window)
                if not all(checks["buy"].values()) and not all(checks["short"].values()):
                    candidate = (ticker, df, idx, window, checks)
                    break
            if candidate is not None:
                break
    if candidate is None:
        return None

    ticker, df, idx, window, checks = candidate
    return {
        "ticker": ticker, "df": window.reset_index(),
        "future": df.iloc[idx + 1:idx + 16].copy(),
        "checks": checks, "target_type": target_type,
        "date": str(df.index[idx])[:10],
    }


def _settle_direction(decision, direction):
    """Simulate long or short OHLC exits; stop wins same-bar ambiguity."""
    current = decision["df"].iloc[-1]
    future = decision["future"]
    if direction == "short":
        entry = float(current["Low"])
        stop = float(current["High"]) * 1.003
        risk = stop - entry
        target = entry - 2.0 * risk
        details = {"entry": entry, "stop": stop, "target": target}
        if future.empty or risk <= 0 or target <= 0:
            return {**details, "r": 0.0, "label": "0.0 R (無有效後續區間)"}
        first = future.iloc[0]
        if float(first["Low"]) > entry and float(first["High"]) > float(current["High"]):
            return {**details, "r": 0.0, "label": "0.0 R (未觸發取消)"}
        for _, bar in future.iterrows():
            if float(bar["High"]) >= stop:
                return {**details, "r": -1.0, "label": "-1.0 R (觸發停損)"}
            if float(bar["Low"]) <= target:
                return {**details, "r": 2.0, "label": "+2.0 R (停利達標)"}
        final_r = (entry - float(future.iloc[-1]["Close"])) / risk
        return {**details, "r": final_r, "label": f"{final_r:+.2f} R (15 棒浮動結算)"}

    entry = float(current["High"])
    stop = float(current["Low"]) * 0.997
    risk = entry - stop
    target = entry + 2.0 * risk
    details = {"entry": entry, "stop": stop, "target": target}
    if future.empty or risk <= 0:
        return {**details, "r": 0.0, "label": "0.0 R (無後續資料)"}
    first = future.iloc[0]
    if float(first["High"]) < entry and float(first["Low"]) < float(current["Low"]):
        return {**details, "r": 0.0, "label": "0.0 R (未觸發取消)"}
    for _, bar in future.iterrows():
        if float(bar["Low"]) <= stop:
            return {**details, "r": -1.0, "label": "-1.0 R (觸發停損)"}
        if float(bar["High"]) >= target:
            return {**details, "r": 2.0, "label": "+2.0 R (停利達標)"}
    final_r = (float(future.iloc[-1]["Close"]) - entry) / risk
    return {**details, "r": final_r, "label": f"{final_r:+.2f} R (15 棒浮動結算)"}


def settle_long(decision):
    """Backward-compatible long settlement entry point."""
    return _settle_direction(decision, "buy")


def settle_short(decision):
    """Short settlement entry point."""
    return _settle_direction(decision, "short")


def _decision_feedback(decision, action):
    checks = decision["checks"]
    buy_ok = all(checks["buy"].values())
    short_ok = all(checks["short"].values())
    passed = {"buy": buy_ok, "short": short_ok, "pass": not buy_ok and not short_ok}
    valid = passed[action]
    score = 100 if valid else 0
    if action == "buy":
        message = ("多頭 SOP 完整通過；虧損仍是依規則承擔的正常成本。" if valid
                   else "違規做多：趨勢、位置或型態未完整符合 SOP，請避免硬做。")
        result = settle_long(decision) if valid else {"r": 0.0, "label": "違規模擬 (未計市場 R)", "entry": None, "stop": None, "target": None}
    elif action == "short":
        message = ("空頭 SOP 完整通過；虧損仍是依規則承擔的正常成本。" if valid
                   else "違規做空：不可在底部追空，趨勢、反彈阻力或型態未完整符合 SOP。")
        result = settle_short(decision) if valid else {"r": 0.0, "label": "違規模擬 (未計市場 R)", "entry": None, "stop": None, "target": None}
    elif valid:
        message = "自律觀望符合紀律：目前沒有完整通過的做多或做空機會。"
        result = {"r": 0.0, "label": "未進場 (觀望)", "entry": None, "stop": None, "target": None}
    else:
        missed = "做多" if buy_ok else "做空"
        message = f"❌ 錯失完整的{missed} SOP 機會！各項條件均已通過，應依規則執行。"
        result = {"r": 0.0, "label": f"錯失{missed}機會 (未進場)", "entry": None, "stop": None, "target": None}
    return {"score": score, "message": message, "result": result, "action": action}


def _render_pattern_tab():
    defaults = {
        "quiz": None, "submitted": False, "choice": None,
        "total": 0, "correct": 0, "streak": 0, "number": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(f"pattern_{key}", value)
    if st.session_state.pattern_quiz is None:
        st.session_state.pattern_quiz = generate_quiz()
    quiz = st.session_state.pattern_quiz
    if quiz is None:
        st.warning("暫時無法取得 SPY、QQQ、GLD 歷史資料。")
        return
    accuracy = 100 * st.session_state.pattern_correct / st.session_state.pattern_total if st.session_state.pattern_total else 0
    a, b, c = st.columns(3)
    a.metric("作答總數", f"{st.session_state.pattern_total} 題")
    b.metric("答對率", f"{accuracy:.1f}%")
    c.metric("連續答對 Streak", f"{st.session_state.pattern_streak} 題")
    left, right = st.columns([65, 35])
    with left:
        st.subheader(f"📊 {quiz['ticker']} 日 K 局部")
        draw_chart(quiz)
    with right:
        st.subheader("❓ 型態判斷題")
        if quiz["correct"] is None:
            st.info("本題為安全觀察切片，不計分。")
        else:
            st.markdown(f"**日期：** {quiz['date']}，請判斷最後一根 K 棒。")
            choice = st.radio(
                "請選擇答案：", quiz["options"], index=None,
                disabled=st.session_state.pattern_submitted,
                key=f"pattern_answer_{st.session_state.pattern_number}",
            )
            if not st.session_state.pattern_submitted and st.button(
                "確認提交答案", type="primary", use_container_width=True,
                key="pattern_submit",
            ):
                if choice is None:
                    st.warning("請先選取一個選項！")
                else:
                    st.session_state.pattern_submitted = True
                    st.session_state.pattern_choice = choice
                    st.session_state.pattern_total += 1
                    if choice == quiz["correct"]:
                        st.session_state.pattern_correct += 1
                        st.session_state.pattern_streak += 1
                    else:
                        st.session_state.pattern_streak = 0
                    st.rerun()
            if st.session_state.pattern_submitted:
                if st.session_state.pattern_choice == quiz["correct"]:
                    st.success("✅ 回答正確！")
                else:
                    st.error(f"❌ 正確答案：{quiz['correct']}")
                info = PATTERN_DB[quiz["correct"]]
                st.info(f"結構解析：{info['desc']}\n\n多空力道心理：{info['psychology']}")
        if quiz["correct"] is None or st.session_state.pattern_submitted:
            if st.button("下一題 ➔", key="pattern_next", use_container_width=True):
                st.session_state.pattern_quiz = None
                st.session_state.pattern_submitted = False
                st.session_state.pattern_choice = None
                st.session_state.pattern_number += 1
                st.rerun()
    with st.expander("📖 15 種經典 K 線型態學習庫"):
        for name, info in PATTERN_DB.items():
            st.markdown(f"**{name}**\n\n{info['desc']}\n\n多空心理：{info['psychology']}")


def _render_decision_tab():
    defaults = {
        "quiz": None, "feedback": None, "total": 0,
        "r": 0.0, "perfect": 0, "number": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(f"decision_{key}", value)
    if st.session_state.decision_quiz is None:
        st.session_state.decision_quiz = generate_decision_quiz()
    decision = st.session_state.decision_quiz
    if decision is None:
        st.warning("暫時無法取得足夠的歷史資料。")
        return
    rate = 100 * st.session_state.decision_perfect / st.session_state.decision_total if st.session_state.decision_total else 0
    a, b, c = st.columns(3)
    a.metric("模擬總筆數", st.session_state.decision_total)
    b.metric("累積 R 值", f"{st.session_state.decision_r:+.2f} R")
    c.metric("SOP 滿分執行率", f"{rate:.1f}%")
    left, right = st.columns([65, 35])
    with left:
        st.subheader(f"📊 {decision['ticker']} Decision Setup")
        draw_chart(
            {"df": decision["df"], "ticker": decision["ticker"], "date": decision["date"]},
            marker="Decision Bar ⬆",
        )
    with right:
        st.subheader("⚡ 做多 / 做空 / 觀望")
        if st.session_state.decision_feedback is None:
            buy_col, short_col, pass_col = st.columns(3)
            actions = (
                (buy_col, "🟢 進場做多 (Buy)", "buy", "decision_buy"),
                (short_col, "🔴 進場做空 (Short)", "short", "decision_short"),
                (pass_col, "⚪ 觀望略過 (Pass)", "pass", "decision_pass"),
            )
            for column, label, action, key in actions:
                if column.button(label, key=key, use_container_width=True):
                    feedback = _decision_feedback(decision, action)
                    st.session_state.decision_feedback = feedback
                    st.session_state.decision_total += 1
                    st.session_state.decision_r += feedback["result"]["r"]
                    st.session_state.decision_perfect += int(feedback["score"] == 100)
                    st.rerun()
        else:
            feedback = st.session_state.decision_feedback
            message = f"決策評分：{feedback['score']} 分\n\n{feedback['message']}"
            (st.success if feedback["score"] == 100 else st.error)(message)
            result = feedback["result"]
            st.metric("市場結果", result["label"])
            st.markdown("**SOP 檢核明細**")
            current = decision["df"].iloc[-1]
            checks = decision["checks"]
            pattern = checks["pattern"] or "普通 K 棒 (無反轉特徵)"
            st.write(f"訊號棒：{pattern}；型態屬性：{checks['pattern_class']}")
            prior_ema20 = float(decision["df"].iloc[-6]["EMA20"])
            trend_conditions = (
                ("多頭趨勢", checks["buy"]["trend"], f"Close {current['Close']:.2f} > EMA20 {current['EMA20']:.2f} > EMA50 {current['EMA50']:.2f}，EMA20 五日前 {prior_ema20:.2f}"),
                ("空頭趨勢", checks["short"]["trend"], f"Close {current['Close']:.2f} < EMA20 {current['EMA20']:.2f} < EMA50 {current['EMA50']:.2f}，EMA20 五日前 {prior_ema20:.2f}"),
            )
            for label, ok, detail in trend_conditions:
                st.write(f"{'✅' if ok else '❌'} {label}：{detail}")
            st.write(f"{'✅' if checks['buy']['location'] else '❌'} 做多位置：Low {float(current['Low']):.2f} 回踩 EMA20 {float(current['EMA20']):.2f}，收盤距 EMA20 {float(current['Close']) / float(current['EMA20']) - 1:.2%}" if current["EMA20"] else "❌ 做多位置：EMA20 無效")
            st.write(f"{'✅' if checks['short']['location'] else '❌'} 做空位置：High {float(current['High']):.2f} 測試 EMA20/EMA50 阻力；收盤 {float(current['Close']):.2f}")
            st.write(f"{'✅' if checks['buy']['signal'] else '❌'} 做多訊號：型態分類為 {checks['pattern_class']}；需偏多型態")
            st.write(f"{'✅' if checks['short']['signal'] else '❌'} 做空訊號：型態分類為 {checks['pattern_class']}；需偏空型態")
            st.write(f"{'✅' if checks['buy']['risk'] else '❌'} 風控設定：有效區間 {float(current['Low']):.2f}–{float(current['High']):.2f}；做多停損 {float(current['Low']) * 0.997:.2f}、做空停損 {float(current['High']) * 1.003:.2f}")
            if result["entry"] is not None:
                st.caption(f"進場 {result['entry']:.2f} | 停損 {result['stop']:.2f} | 停利 {result['target']:.2f}（1:2）")
            if st.button("下一局決策 ➔", key="decision_next", use_container_width=True):
                st.session_state.decision_quiz = None
                st.session_state.decision_feedback = None
                st.session_state.decision_number += 1
                st.rerun()


def main():
    st.set_page_config(page_title="Candle Lab", page_icon="📈", layout="wide")
    st.markdown(
        '<head><link rel="apple-touch-icon" '
        'href="https://img.icons8.com/fluency/180/candlestick-chart.png">'
        '<meta name="apple-mobile-web-app-capable" content="yes"></head>',
        unsafe_allow_html=True,
    )
    st.markdown("""
<style>
.stApp { background-color: #0e1117; color: #c9d1d9; font-size: 20px; }
.stApp p, .stApp label, .stApp li, .stApp input, .stApp button,
.stApp [data-testid="stMarkdownContainer"] { font-size: 20px !important; line-height: 1.55; }
.stApp h1 { font-size: 2.4rem; }
.stApp h2 { font-size: 2rem; }
.stApp h3 { font-size: 1.65rem; }
.stApp [data-testid="stMetricValue"] { font-size: 30px; }
.stApp [data-testid="stMetricLabel"] { font-size: 18px; }
.stApp [data-testid="stButton"] button { min-height: 52px; }
div[data-testid="metric-container"] {
    background-color: #161b22; border: 1px solid #30363d;
    padding: 16px 20px; border-radius: 8px;
}
/* Scope chart styling directly: Plotly's root can carry both classes. */
[data-testid="stPlotlyChart"] .js-plotly-plot,
[data-testid="stPlotlyChart"] .js-plotly-plot * {
    forced-color-adjust: none;
}
[data-testid="stPlotlyChart"] .bglayer > rect.bg { fill: #161b22 !important; }
[data-testid="stPlotlyChart"] .gridlayer { display: none !important; }
[data-testid="stPlotlyChart"] .hoverlayer .hovertext path,
[data-testid="stPlotlyChart"] .hoverlayer .legend .bg {
    fill: #000000 !important;
    fill-opacity: 1 !important;
    stroke: #64748b !important;
    filter: drop-shadow(0 4px 8px rgba(0,0,0,0.35));
}
[data-testid="stPlotlyChart"] .hoverlayer text,
[data-testid="stPlotlyChart"] .hoverlayer text tspan {
    fill: #ffffff !important;
    fill-opacity: 1 !important;
    font-family: Arial, sans-serif !important;
    font-size: 15px !important;
}
[data-testid="stPlotlyChart"] .infolayer > .legend .bg {
    fill: transparent !important;
    stroke: transparent !important;
}
[data-testid="stPlotlyChart"] .infolayer > .legend text,
[data-testid="stPlotlyChart"] .infolayer > .legend text tspan {
    fill: #f0f6fc !important;
}
/* Preserve the tooltip colors even when Dark Reader rewrites SVG fills.
   Lock its inline custom properties as well as the SVG presentation colors. */
[data-testid="stPlotlyChart"] .hoverlayer .legend > rect.bg,
[data-testid="stPlotlyChart"] .hoverlayer .hovertext > path {
    --darkreader-inline-fill: #000000 !important;
    --darkreader-text-000000: #000000 !important;
    --darkreader-inline-stroke: #64748b !important;
    fill: #000000 !important;
    stroke: #64748b !important;
}
[data-testid="stPlotlyChart"] .hoverlayer text,
[data-testid="stPlotlyChart"] .hoverlayer text tspan {
    --darkreader-inline-fill: #ffffff !important;
    --darkreader-text-ffffff: #ffffff !important;
    fill: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)
    st.markdown("## ⚡ CANDLE LAB | 金融訓練中心")
    pattern_tab, decision_tab = st.tabs([
        "🎯 K 線型態辨識 (認型態)",
        "⚡ 實戰決策模擬 (練 SOP)",
    ])
    with pattern_tab:
        _render_pattern_tab()
    with decision_tab:
        _render_decision_tab()


if __name__ == "__main__":
    main()

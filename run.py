import os
import json
import datetime
import pandas as pd
import yfinance as yf
from google import genai

LOG_FILE = "history_log.json"
STATE_FILE = "strategy_state.json"
REPORT_FILE = "README.md"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def call_gemini_json(prompt):
    """自动探测当前账号可用的免费 Flash 模型并带重试调用，防止模型改名失效"""
    candidate_models = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "").replace("models/", "")
            actions = getattr(m, "supported_actions", []) or []
            if "flash" in name and "lite" not in name and "image" not in name and "audio" not in name:
                if not actions or "generateContent" in actions:
                    candidate_models.append(name)
    except Exception:
        pass

    fallback_order = [
        "gemini-3-flash-preview",
        "gemini-flash-latest",
        "gemini-3.0-flash",
        "gemini-2.5-flash-preview-09-2025",
    ]
    ordered_models = []
    for m in fallback_order + candidate_models:
        if m and m not in ordered_models:
            ordered_models.append(m)

    last_err = None
    for model_name in ordered_models:
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            raw = resp.text.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw.rsplit("```", 1)[0]
            return json.loads(raw.strip())
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"所有候选模型均调用失败，最后一次错误: {last_err}")


def fetch_ashare_data():
    """
    纯以 A 股数据为核心：
    - 000300.SS: 沪深300指数（核心标的）
    - 000001.SS: 上证指数（大盘权重风向）
    - 399006.SZ: 创业板指（A股成长与风险偏好风向）
    - CNY=X / CNH=X: 在岸/离岸人民币汇率（A股外资与流动性核心指标）
    """
    tickers = ["000300.SS", "000001.SS", "399006.SZ", "CNH=X"]
    raw = yf.download(tickers, period="10y", interval="1d", progress=False)
    close_df = raw["Close"]
    high_df = raw["High"]
    low_df = raw["Low"]
    vol_df = raw["Volume"]

    df = pd.DataFrame(index=close_df.index)
    df["Close"] = close_df["000300.SS"]
    df["High"] = high_df["000300.SS"]
    df["Low"] = low_df["000300.SS"]
    df["Volume"] = vol_df["000300.SS"]
    df = df.dropna(subset=["Close"])

    # A 股多周期未来收益率（1日、5日=1周、21日=1月、63日=1季）
    df["Ret_1D"] = df["Close"].pct_change()
    df["Next_1D"] = df["Close"].pct_change(1).shift(-1)
    df["Next_1W"] = df["Close"].pct_change(5).shift(-5)
    df["Next_1M"] = df["Close"].pct_change(21).shift(-21)
    df["Next_1Q"] = df["Close"].pct_change(63).shift(-63)

    # 核心均线与布林带（A股技术支撑与压力核心标尺）
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()   # 季线（A股生命线）
    df["MA120"] = df["Close"].rolling(120).mean() # 半年线
    df["MA200"] = df["Close"].rolling(200).mean() # 年线（牛熊分界）
    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["MA20"] + 2 * std20
    df["BB_Lower"] = df["MA20"] - 2 * std20

    # RSI(14)、MACD 与成交量量比
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI14"] = 100 - (100 / (1 + gain / loss))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_Hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    latest = df.iloc[-1]
    rsi_now = latest["RSI14"]
    above_ma20 = latest["Close"] > latest["MA20"]

    # 10年 A 股历史同形态多周期上涨概率统计
    hist = df.dropna(subset=["RSI14", "MA20"])
    similar = hist[
        (hist["RSI14"].between(rsi_now - 6, rsi_now + 6))
        & ((hist["Close"] > hist["MA20"]) == above_ma20)
    ]

    def calc_prob(col, default_val):
        s = similar[col].dropna()
        return round(float((s > 0).mean() * 100), 1) if len(s) > 15 else default_val

    recent_60d_high = round(float(df["High"].tail(60).max()), 2)
    recent_60d_low = round(float(df["Low"].tail(60).min()), 2)

    sh_s = close_df["000001.SS"].dropna()
    cyb_s = close_df["399006.SZ"].dropna()
    cnh_s = close_df["CNH=X"].dropna()

    # 大小盘风格分化度（沪深300当日涨跌幅 - 创业板指当日涨跌幅）
    csi_ret = float(latest["Ret_1D"] * 100)
    cyb_ret = float(cyb_s.pct_change().iloc[-1] * 100)
    style_spread = round(csi_ret - cyb_ret, 2)

    return {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "csi300_close": round(float(latest["Close"]), 2),
        "csi300_change_pct": round(csi_ret, 2),
        "vol_ratio_20d": round(float(latest["Vol_Ratio"]), 2) if pd.notna(latest["Vol_Ratio"]) else 1.0,
        "sh_index_close": round(float(sh_s.iloc[-1]), 2),
        "sh_index_change_pct": round(float(sh_s.pct_change().iloc[-1] * 100), 2),
        "chinext_close": round(float(cyb_s.iloc[-1]), 2),
        "chinext_change_pct": round(cyb_ret, 2),
        "large_vs_growth_spread": style_spread,
        "levels": {
            "ma20": round(float(latest["MA20"]), 2),
            "ma60": round(float(latest["MA60"]), 2),
            "ma120": round(float(latest["MA120"]), 2),
            "ma200": round(float(latest["MA200"]), 2),
            "bb_upper": round(float(latest["BB_Upper"]), 2),
            "bb_lower": round(float(latest["BB_Lower"]), 2),
            "recent_60d_high": recent_60d_high,
            "recent_60d_low": recent_60d_low,
        },
        "rsi14": round(float(latest["RSI14"]), 2),
        "macd_hist": round(float(latest["MACD_Hist"]), 3),
        "usdcnh_rate": round(float(cnh_s.iloc[-1]), 4),
        "usdcnh_change_pct": round(float(cnh_s.pct_change().iloc[-1] * 100), 2),
        "hist_probs": {
            "sample_count": int(len(similar)),
            "prob_1d": calc_prob("Next_1D", 51.5),
            "prob_1w": calc_prob("Next_1W", 53.0),
            "prob_1m": calc_prob("Next_1M", 55.5),
            "prob_1q": calc_prob("Next_1Q", 58.0),
        },
    }


def review_yesterday(snapshot, logs, state):
    """每个 A 股交易日收盘后自动检讨昨日预测对错，并调整权重与经验库"""
    if not logs:
        return "首次运行，已建立沪深300多周期分析基准。", state

    last_pred = logs[-1]
    if last_pred.get("reviewed_for_date") == snapshot["date"]:
        return last_pred.get("review_summary", "今日已完成复盘。"), state
    if last_pred["predict_based_on_date"] == snapshot["date"]:
        return "A股尚未开启新交易日（周末或节假日休市），沿用最新分析。", state

    actual_up = snapshot["csi300_change_pct"] > 0
    pred_up = last_pred["forecast"]["1d"]["up_prob"] >= 50
    is_correct = actual_up == pred_up

    prompt = f"""
你是专注中国 A 股与沪深300的量化策略复盘专家。对比昨日预测与今日 A 股实际收盘结果，更新策略权重与经验库。
【昨日预测】：{json.dumps(last_pred["forecast"]["1d"], ensure_ascii=False)}
【今日 A 股实际结果({snapshot['date']})】：沪深300涨跌幅 {snapshot['csi300_change_pct']}%，量比 {snapshot['vol_ratio_20d']}，上证涨跌幅 {snapshot['sh_index_change_pct']}%，创业板涨跌幅 {snapshot['chinext_change_pct']}%，人民币汇率变化 {snapshot['usdcnh_change_pct']}%
【当前策略状态】：{json.dumps(state, ensure_ascii=False)}

严格返回纯 JSON（不要包含 Markdown 标记），包含字段：
- "review_summary": "一句话总结昨日预测对错及A股盘面核心原因（45字以内）"
- "updated_weights": 权重字典（总和为1.0，键为 trend_ma, momentum_rsi_macd, volume_liquidity, style_rotation, rmb_liquidity, hist_base_rate）
- "new_lessons": 精简经验列表（最多保留最近5条针对A股与沪深300的核心规律）
"""
    res = call_gemini_json(prompt)

    last_pred["reviewed_for_date"] = snapshot["date"]
    last_pred["actual_change_pct"] = snapshot["csi300_change_pct"]
    last_pred["is_correct"] = is_correct
    last_pred["review_summary"] = res["review_summary"]

    state["weights"] = res.get("updated_weights", state["weights"])
    state["lessons"] = res.get("new_lessons", state["lessons"])
    state["total_predictions"] = state.get("total_predictions", 0) + 1
    if is_correct:
        state["correct_predictions"] = state.get("correct_predictions", 0) + 1

    return res["review_summary"], state


def predict_multi_horizon(snapshot, state):
    """生成日/周/月/季四周期涨跌概率 + A股支撑位与压力位通俗简析"""
    prompt = f"""
你是服务于【长期定投沪深300】投资者的量化策略分析师。请完全基于 A 股自身量价技术面、均线结构、大小盘分化情绪、人民币汇率流动性及10年历史统计，给出短中长期结合的分析。
【最新 A 股数据与关键点位】：{json.dumps(snapshot, ensure_ascii=False)}
【进化后的权重与历史教训】：{json.dumps(state, ensure_ascii=False)}

严格返回纯 JSON（不要包含 Markdown 标记），包含以下结构：
{{
  "forecast": {{
    "1d": {{"up_prob": 整数, "reason": "下一交易日A股核心逻辑（35字以内）"}},
    "1w": {{"up_prob": 整数, "reason": "下一周波段趋势逻辑（35字以内）"}},
    "1m": {{"up_prob": 整数, "reason": "下个月定投周期逻辑（35字以内）"}},
    "1q": {{"up_prob": 整数, "reason": "下个季度A股估值与趋势逻辑（35字以内）"}}
  }},
  "support_resistance": {{
    "stance": "用一句话通俗概括当前沪深300所处位置（如：站稳20日线与60日季线上方、接近布林上轨压力区，或回踩年线支撑区）",
    "resistance_desc": "简述上方压力/阻力位大致区间及含义（45字以内，结合MA20/布林上轨/近60日高点，不需要死板精确到小数点）",
    "support_desc": "简述下方支撑位大致区间及含义（45字以内，结合MA20/MA60季线/MA200年线/近60日低点）"
  }},
  "dca_action": "针对每月定投沪深300（如510300/3188）的简短操作建议（45字以内）"
}}
"""
    return call_gemini_json(prompt)


def render_webpage_markdown(snapshot, pred_data, review_summary, state):
    """生成专为手机竖屏优化的 A 股报告网页"""
    hk_now = (datetime.datetime.utcnow() + datetime.timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
    acc_str = (
        f"{state['correct_predictions']}/{state['total_predictions']} "
        f"({round(state['correct_predictions']/state['total_predictions']*100, 1)}%)"
        if state["total_predictions"] > 0
        else "累计验证中"
    )

    f = pred_data["forecast"]
    sr = pred_data["support_resistance"]
    lv = snapshot["levels"]
    hp = snapshot["hist_probs"]

    md = f"""# 🇨🇳 沪深300 定投多周期晴雨表
> **A股数据基准日**：{snapshot['date']}（15:00收盘）  
> **报告更新时间**：{hk_now}

---

### 一、 短中长期涨跌概率预测

- **下一交易日 (1D)**：看涨 **{f['1d']['up_prob']}%** / 看跌 {100 - f['1d']['up_prob']}% *(历史同形态 {hp['prob_1d']}%)*  
  ↳ 逻辑：{f['1d']['reason']}
- **下一周 (1W)**：看涨 **{f['1w']['up_prob']}%** / 看跌 {100 - f['1w']['up_prob']}% *(历史同形态 {hp['prob_1w']}%)*  
  ↳ 逻辑：{f['1w']['reason']}
- **下个月 (1M)**：看涨 **{f['1m']['up_prob']}%** / 看跌 {100 - f['1m']['up_prob']}% *(历史同形态 {hp['prob_1m']}%)*  
  ↳ 逻辑：{f['1m']['reason']}
- **下个季度 (1Q)**：看涨 **{f['1q']['up_prob']}%** / 看跌 {100 - f['1q']['up_prob']}% *(历史同形态 {hp['prob_1q']}%)*  
  ↳ 逻辑：{f['1q']['reason']}

> 💡 **本月定投参考**：{pred_data['dca_action']}

---

### 二、 支撑位与阻力位（压力位）简析

- **当前位置定性**：{sr['stance']}
- **🔴 上方阻力位（压力位）**：{sr['resistance_desc']}
- **🟢 下方支撑位**：{sr['support_desc']}
- **技术标尺参考**：当前沪深300 **`{snapshot['csi300_close']}`** ｜ 20日线 `{lv['ma20']}` ｜ 60日季线 `{lv['ma60']}` ｜ 200日年线 `{lv['ma200']}` ｜ 近60日区间 `{lv['recent_60d_low']} ~ {lv['recent_60d_high']}`

---

### 三、 A股量价与资金情绪快照

- **沪深 300 指数**：`{snapshot['csi300_close']}` (**{snapshot['csi300_change_pct']:+.2f}%**) ｜ 20日量比：`{snapshot['vol_ratio_20d']}`
- **A股大盘风向**：上证指数 `{snapshot['sh_index_close']}` (**{snapshot['sh_index_change_pct']:+.2f}%**) ｜ 创业板指 `{snapshot['chinext_close']}` (**{snapshot['chinext_change_pct']:+.2f}%**)
- **动量与强弱**：RSI(14) = `{snapshot['rsi14']}`（>70偏热，<30超卖） ｜ MACD柱 = `{snapshot['macd_hist']}` ｜ 大盘/成长强弱差 `{snapshot['large_vs_growth_spread']:+.2f}%`
- **汇率流动性**：离岸人民币 `{snapshot['usdcnh_rate']}` (**{snapshot['usdcnh_change_pct']:+.2f}%**，下跌代表人民币升值利好A股)

---

### 四、 系统自我检讨与模型进化（日线累计胜率：{acc_str}）

- **最新复盘结论**：{review_summary}
- **当前累计经验规则**：
"""
    for lesson in state.get("lessons", []):
        md += f"  - {lesson}\n"

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(md)


def main():
    default_state = {
        "total_predictions": 0,
        "correct_predictions": 0,
        "weights": {
            "trend_ma": 0.25,
            "momentum_rsi_macd": 0.20,
            "volume_liquidity": 0.20,
            "style_rotation": 0.10,
            "rmb_liquidity": 0.10,
            "hist_base_rate": 0.15,
        },
        "lessons": ["沪深300对成交量放大（量比>1.1）与60日季线支撑反应敏感，缩量下跌时不宜盲目抄底，放量站稳均线胜率更高。"],
    }

    logs = load_json(LOG_FILE, [])
    state = load_json(STATE_FILE, default_state)
    snapshot = fetch_ashare_data()

    review_summary, state = review_yesterday(snapshot, logs, state)

    if logs and logs[-1]["predict_based_on_date"] == snapshot["date"]:
        pred_data = logs[-1]
    else:
        pred_data = predict_multi_horizon(snapshot, state)
        pred_data["predict_based_on_date"] = snapshot["date"]
        logs.append(pred_data)
        logs = logs[-180:]

    save_json(LOG_FILE, logs)
    save_json(STATE_FILE, state)
    render_webpage_markdown(snapshot, pred_data, review_summary, state)


if __name__ == "__main__":
    main()

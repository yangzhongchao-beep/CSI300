import os
import json
import datetime
import pandas as pd
import yfinance as yf
import akshare as ak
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
    """自动探测当前账号可用的免费 Flash 模型并带重试调用，彻底防止模型改名导致 404"""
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


def fetch_csi300_valuation():
    """获取沪深300官方 PE-TTM、PB 市净率、股息率及其近10年历史百分位"""
    val_info = {
        "pe_ttm": None,
        "pe_10y_percentile": None,
        "pb": None,
        "pb_10y_percentile": None,
        "dividend_yield": None,
        "valuation_summary": "暂未获取到最新估值快照（按常规估值评估）",
    }
    try:
        val_df = ak.stock_zh_index_value_csindex(symbol="000300")
        if val_df is not None and len(val_df) >= 20:
            recent_10y = val_df.tail(2430).copy()
            pe_col = [c for c in val_df.columns if "市盈率" in c][0]
            pb_col = [c for c in val_df.columns if "市净率" in c]
            dy_col = [c for c in val_df.columns if "股息率" in c]

            pe_series = pd.to_numeric(recent_10y[pe_col], errors="coerce").dropna()
            pe_now = round(float(pe_series.iloc[-1]), 2)
            pe_pct = round(float((pe_series <= pe_now).mean() * 100), 1)
            val_info["pe_ttm"] = pe_now
            val_info["pe_10y_percentile"] = pe_pct

            summary_parts = [f"PE-TTM {pe_now}倍（近10年 {pe_pct}% 分位）"]

            if pb_col:
                pb_series = pd.to_numeric(recent_10y[pb_col[0]], errors="coerce").dropna()
                if len(pb_series) > 10:
                    pb_now = round(float(pb_series.iloc[-1]), 2)
                    pb_pct = round(float((pb_series <= pb_now).mean() * 100), 1)
                    val_info["pb"] = pb_now
                    val_info["pb_10y_percentile"] = pb_pct
                    summary_parts.append(f"PB {pb_now}倍（近10年 {pb_pct}% 分位）")

            if dy_col:
                dy_series = pd.to_numeric(recent_10y[dy_col[0]], errors="coerce").dropna()
                if len(dy_series) > 0:
                    dy_now = round(float(dy_series.iloc[-1]), 2)
                    val_info["dividend_yield"] = dy_now
                    summary_parts.append(f"股息率 {dy_now}%")

            val_info["valuation_summary"] = " ｜ ".join(summary_parts)
    except Exception:
        pass
    return val_info


def fetch_china_macro_and_etf():
    """获取社融增量、M1/M2增速、核心300ETF(510300)国家队护盘量能信号"""
    macro_info = {
        "social_financing_summary": "暂未获取到最新月度社融更新",
        "m1_m2_summary": "暂无最新M1/M2数据",
        "etf_510300_vol_ratio": 1.0,
        "national_team_signal": "正常交易量能，无明显国家队护盘放量异动",
    }

    try:
        shrz_df = ak.macro_china_shrzgm()
        if shrz_df is not None and len(shrz_df) >= 2:
            latest_sf = shrz_df.iloc[-1]
            prev_sf = shrz_df.iloc[-2]
            macro_info["social_financing_summary"] = (
                f"{latest_sf.iloc[0]}社融增量 {float(latest_sf.iloc[1]):.0f}亿元（前值 {float(prev_sf.iloc[1]):.0f}亿元）"
            )
    except Exception:
        pass

    try:
        ms_df = ak.macro_china_money_supply()
        if ms_df is not None and len(ms_df) >= 1:
            row = ms_df.iloc[0] if "202" in str(ms_df.iloc[0, 0]) else ms_df.iloc[-1]
            macro_info["m1_m2_summary"] = f"统计期 {row.iloc[0]} | M2同比 {row.iloc[2]}% | M1同比 {row.iloc[5]}%"
    except Exception:
        pass

    try:
        etf_df = ak.fund_etf_hist_em(symbol="510300", period="daily", adjust="")
        if etf_df is not None and len(etf_df) >= 20:
            vol_now = float(etf_df["成交额"].iloc[-1])
            vol_ma20 = float(etf_df["成交额"].tail(20).mean())
            etf_ret = float(etf_df["涨跌幅"].iloc[-1])
            ratio = round(vol_now / vol_ma20, 2) if vol_ma20 > 0 else 1.0
            macro_info["etf_510300_vol_ratio"] = ratio
            if ratio >= 1.8 and etf_ret >= -0.5:
                macro_info["national_team_signal"] = f"核心300ETF放量至20日均量 {ratio} 倍且抗跌，疑似存在国家队/大资金护盘承接"
            elif ratio >= 1.5:
                macro_info["national_team_signal"] = f"核心300ETF明显放量（量比 {ratio}），机构大资金换手活跃"
            else:
                macro_info["national_team_signal"] = f"核心300ETF量比 {ratio}，大资金运行平稳"
    except Exception:
        pass

    return macro_info


def fetch_ashare_data():
    """整合 A 股行情技术面 + PE/PB估值分位 + 社融宏观 + 国家队ETF资金信号 + 离岸人民币汇率"""
    tickers = ["000300.SS", "000001.SS", "399006.SZ", "CNH=X"]
    raw = yf.download(tickers, period="10y", interval="1d", progress=False)
    close_df, high_df, low_df, vol_df = raw["Close"], raw["High"], raw["Low"], raw["Volume"]

    df = pd.DataFrame(index=close_df.index)
    df["Close"] = close_df["000300.SS"]
    df["High"] = high_df["000300.SS"]
    df["Low"] = low_df["000300.SS"]
    df["Volume"] = vol_df["000300.SS"]
    df = df.dropna(subset=["Close"])

    df["Ret_1D"] = df["Close"].pct_change()
    df["Next_1D"] = df["Close"].pct_change(1).shift(-1)
    df["Next_1W"] = df["Close"].pct_change(5).shift(-5)
    df["Next_1M"] = df["Close"].pct_change(21).shift(-21)
    df["Next_1Q"] = df["Close"].pct_change(63).shift(-63)

    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()
    df["MA120"] = df["Close"].rolling(120).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["MA20"] + 2 * std20
    df["BB_Lower"] = df["MA20"] - 2 * std20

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

    hist = df.dropna(subset=["RSI14", "MA20"])
    similar = hist[
        (hist["RSI14"].between(rsi_now - 6, rsi_now + 6))
        & ((hist["Close"] > hist["MA20"]) == above_ma20)
    ]

    def calc_prob(col, default_val):
        s = similar[col].dropna()
        return round(float((s > 0).mean() * 100), 1) if len(s) > 15 else default_val

    sh_s = close_df["000001.SS"].dropna()
    cyb_s = close_df["399006.SZ"].dropna()
    cnh_s = close_df["CNH=X"].dropna()

    csi_ret = float(latest["Ret_1D"] * 100)
    cyb_ret = float(cyb_s.pct_change().iloc[-1] * 100)

    return {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "csi300_close": round(float(latest["Close"]), 2),
        "csi300_change_pct": round(csi_ret, 2),
        "vol_ratio_20d": round(float(latest["Vol_Ratio"]), 2) if pd.notna(latest["Vol_Ratio"]) else 1.0,
        "sh_index_close": round(float(sh_s.iloc[-1]), 2),
        "sh_index_change_pct": round(float(sh_s.pct_change().iloc[-1] * 100), 2),
        "chinext_close": round(float(cyb_s.iloc[-1]), 2),
        "chinext_change_pct": round(cyb_ret, 2),
        "valuation": fetch_csi300_valuation(),
        "levels": {
            "ma20": round(float(latest["MA20"]), 2),
            "ma60": round(float(latest["MA60"]), 2),
            "ma120": round(float(latest["MA120"]), 2),
            "ma200": round(float(latest["MA200"]), 2),
            "bb_upper": round(float(latest["BB_Upper"]), 2),
            "bb_lower": round(float(latest["BB_Lower"]), 2),
            "recent_60d_high": round(float(df["High"].tail(60).max()), 2),
            "recent_60d_low": round(float(df["Low"].tail(60).min()), 2),
        },
        "rsi14": round(float(latest["RSI14"]), 2),
        "macd_hist": round(float(latest["MACD_Hist"]), 3),
        "usdcnh_rate": round(float(cnh_s.iloc[-1]), 4),
        "usdcnh_change_pct": round(float(cnh_s.pct_change().iloc[-1] * 100), 2),
        "macro_and_national_team": fetch_china_macro_and_etf(),
        "hist_probs": {
            "sample_count": int(len(similar)),
            "prob_1d": calc_prob("Next_1D", 51.5),
            "prob_1w": calc_prob("Next_1W", 53.0),
            "prob_1m": calc_prob("Next_1M", 55.5),
            "prob_1q": calc_prob("Next_1Q", 58.0),
        },
    }


def review_yesterday(snapshot, logs, state):
    if not logs:
        return "首次运行，已建立包含PE/PB历史分位、社融与国家队ETF信号的沪深300分析基准。", state

    last_pred = logs[-1]
    if last_pred.get("reviewed_for_date") == snapshot["date"]:
        return last_pred.get("review_summary", "今日已完成复盘。"), state
    if last_pred["predict_based_on_date"] == snapshot["date"]:
        return "A股尚未开启新交易日（周末或休市期间），沿用最新分析。", state

    actual_up = snapshot["csi300_change_pct"] > 0
    pred_up = last_pred["forecast"]["1d"]["up_prob"] >= 50
    is_correct = actual_up == pred_up

    prompt = f"""
你是专注中国 A 股与沪深300的量化策略复盘专家。对比昨日预测与今日 A 股实际收盘结果，更新策略权重与经验库。
【昨日预测】：{json.dumps(last_pred["forecast"]["1d"], ensure_ascii=False)}
【今日 A 股实际结果({snapshot['date']})】：沪深300涨跌幅 {snapshot['csi300_change_pct']}%，国家队ETF信号：{snapshot['macro_and_national_team']['national_team_signal']}，人民币变化 {snapshot['usdcnh_change_pct']}%，当前估值：{snapshot['valuation']['valuation_summary']}
【当前策略状态】：{json.dumps(state, ensure_ascii=False)}

严格返回纯 JSON（不要包含 Markdown 标记），包含字段：
- "review_summary": "一句话总结昨日预测对错及A股盘面核心原因（45字以内）"
- "updated_weights": 权重字典（总和为1.0，键为 trend_ma, momentum_rsi_macd, valuation_pe_pb, national_team_etf, social_financing_macro, rmb_liquidity）
- "new_lessons": 精简经验列表（最多保留最近5条针对沪深300的核心规律）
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
    prompt = f"""
你是服务于【长期定投沪深300】投资者的量化策略分析师。请结合 A 股量价技术面、PE-TTM与PB市净率历史百分位、社融信贷周期、核心300ETF（国家队风向标）资金异动及人民币汇率，给出短中长期结合的分析。
注意：PE/PB历史分位与股息率主要决定 1M（下月）和 1Q（下季）定投安全垫与加减码策略；1D和1W主要看量能与资金信号。
【最新 A 股与估值数据】：{json.dumps(snapshot, ensure_ascii=False)}
【进化后的权重与历史教训】：{json.dumps(state, ensure_ascii=False)}

严格返回纯 JSON（不要包含 Markdown 标记），包含以下结构：
{{
  "forecast": {{
    "1d": {{"up_prob": 整数, "reason": "下一交易日A股核心逻辑（结合量能与ETF护盘信号，35字以内）"}},
    "1w": {{"up_prob": 整数, "reason": "下一周波段趋势逻辑（35字以内）"}},
    "1m": {{"up_prob": 整数, "reason": "下个月定投周期逻辑（结合社融与PE/PB分位，35字以内）"}},
    "1q": {{"up_prob": 整数, "reason": "下个季度A股宏观信用与估值修复逻辑（35字以内）"}}
  }},
  "support_resistance": {{
    "stance": "用一句话通俗概括当前沪深300所处位置",
    "resistance_desc": "简述上方压力/阻力位大致区间及含义（45字以内）",
    "support_desc": "简述下方支撑位大致区间及含义（45字以内）"
  }},
  "dca_action": "结合当前PE/PB历史百分位与技术位置，给出本月定投沪深300的简短建议（45字以内）"
}}
"""
    return call_gemini_json(prompt)


def render_webpage_markdown(snapshot, pred_data, review_summary, state):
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
    mc = snapshot["macro_and_national_team"]
    val = snapshot["valuation"]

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

### 三、 估值分位、社融宏观与资金快照

- **沪深300 核心估值**：{val['valuation_summary']}
- **社融与信贷周期**：{mc['social_financing_summary']} ｜ {mc['m1_m2_summary']}
- **国家队/核心ETF动向 (510300)**：{mc['national_team_signal']}
- **沪深 300 指数**：`{snapshot['csi300_close']}` (**{snapshot['csi300_change_pct']:+.2f}%**) ｜ 20日量比：`{snapshot['vol_ratio_20d']}`
- **动量与汇率**：RSI(14) = `{snapshot['rsi14']}` ｜ MACD柱 = `{snapshot['macd_hist']}` ｜ 离岸人民币 `{snapshot['usdcnh_rate']}` ({snapshot['usdcnh_change_pct']:+.2f}%)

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
            "trend_ma": 0.20,
            "momentum_rsi_macd": 0.15,
            "valuation_pe_pb": 0.20,
            "national_team_etf": 0.20,
            "social_financing_macro": 0.15,
            "rmb_liquidity": 0.10,
        },
        "lessons": [
            "沪深300的PE与PB历史百分位决定了中长期安全垫，当估值处于近10年30%分位以下且伴随510300放量护盘时，月度与季度定投胜率显著提升。"
        ],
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

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
趋势共振突破量化选股App · 策略全自定义版
手机端一键部署，支持自选股管理、批量扫描、单股检测、指标参数自由调整
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple
import json

import akshare as ak
import pandas_ta as ta
import streamlit as st

# ---------- 页面设置（手机优化）----------
st.set_page_config(
    page_title="量化选股Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown("""
<style>
    .main .block-container {padding: 1rem 0.5rem;}
    .stButton>button {width:100%; background:#f63366; color:white; font-weight:bold; border-radius:8px;}
    .stButton>button:hover {background:#e62e5c;}
    div[data-testid="stExpander"] details summary p {font-size:1rem;}
    .stTabs [data-baseweb="tab"] {font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

# ---------- 默认策略配置 ----------
DEFAULT_CONFIG = {
    "trend": {
        "ema": {
            "enabled": True,
            "fast": 8, "slow": 21,
            "score_ema_fast_above_slow": 0.4,
            "score_price_above_fast": 0.3,
            "score_macd_hist_positive": 0.3
        }
    },
    "momentum": {
        "rsi": {
            "enabled": True,
            "lower": 40, "upper": 65,
            "score_in_range_min": 0.3,
            "score_in_range_max": 0.6,
            "score_30_40": 0.2
        },
        "kdj": {
            "enabled": True,
            "score_k_above_d": 0.2,
            "score_j_above_k": 0.1
        }
    },
    "volume": {
        "enabled": True,
        "ma_period": 20,
        "ratio_2_0": 1.0,
        "ratio_1_5": 0.8,
        "ratio_1_2": 0.6,
        "ratio_1_0": 0.3,
        "ratio_below": 0.1
    },
    "risk": {
        "atr": {
            "enabled": True,
            "period": 14,
            "penalty_5pct": 0.3,
            "penalty_3pct": 0.15
        }
    },
    "extra": {
        "wr": {"enabled": False, "threshold": -80, "score": 0.15},
        "bollinger": {"enabled": False, "score": 0.2},
        "ema55_bullish": {"enabled": False, "score": 0.1}
    },
    "weights": {
        "trend": 0.35,
        "momentum": 0.30,
        "volume": 0.25,
        "risk": 0.10
    },
    "buy_threshold": 0.65
}

# ---------- 指标计算 ----------
class IndicatorCalculator:
    @staticmethod
    def calc_all(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # 基础趋势
        df['ema8'] = ta.ema(df['close'], length=8)
        df['ema21'] = ta.ema(df['close'], length=21)
        df['ema55'] = ta.ema(df['close'], length=55)
        macd = ta.macd(df['close'], fast=12, slow=26, signal=9)
        if isinstance(macd, pd.DataFrame):
            df['macd'] = macd.iloc[:, 0]
            df['macd_signal'] = macd.iloc[:, 2] if macd.shape[1] > 2 else macd.iloc[:, 1]
            df['macd_hist'] = df['macd'] - df['macd_signal']
        else:
            df['macd'] = macd
        # 动量
        df['rsi'] = ta.rsi(df['close'], length=14)
        low_min = df['low'].rolling(9).min()
        high_max = df['high'].rolling(9).max()
        rsv = (df['close'] - low_min) / (high_max - low_min + 1e-9) * 100
        df['kdj_k'] = rsv.ewm(com=2, adjust=False).mean()
        df['kdj_d'] = df['kdj_k'].ewm(com=2, adjust=False).mean()
        df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']
        # 波动
        tr = np.maximum(df['high'] - df['low'],
                        np.maximum(abs(df['high'] - df['close'].shift(1)),
                                   abs(df['low'] - df['close'].shift(1))))
        df['atr'] = tr.rolling(14).mean()
        # 量能
        df['vol_ma20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['vol_ma20'].replace(0, np.nan)
        # 额外指标
        df['wr'] = ta.willr(df['high'], df['low'], df['close'], length=14)
        bbands = ta.bbands(df['close'], length=20, std=2)
        if isinstance(bbands, pd.DataFrame):
            # 列名通常为 BBL_20_2.0, BBM_20_2.0, BBU_20_2.0
            for col in bbands.columns:
                df[col] = bbands[col]
        return df.dropna()

# ---------- 动态评分引擎 ----------
class SignalEngine:
    @staticmethod
    def score(row: pd.Series, config: Dict) -> Dict[str, Any]:
        # 趋势得分
        trend_enabled = config['trend']['ema']['enabled']
        trend_score = 0.0
        if trend_enabled:
            ema = config['trend']['ema']
            if row['ema8'] > row['ema21']:
                trend_score += ema['score_ema_fast_above_slow']
            if row['close'] > row['ema8']:
                trend_score += ema['score_price_above_fast']
            if row['macd_hist'] > 0:
                trend_score += ema['score_macd_hist_positive']
        trend_score = min(trend_score, 1.0)

        # 动量得分
        momentum_score = 0.0
        # RSI
        rsi_cfg = config['momentum']['rsi']
        if rsi_cfg['enabled']:
            rsi = row['rsi']
            if rsi_cfg['lower'] <= rsi <= rsi_cfg['upper']:
                position = (rsi - rsi_cfg['lower']) / (rsi_cfg['upper'] - rsi_cfg['lower'])
                momentum_score += rsi_cfg['score_in_range_min'] + position * (rsi_cfg['score_in_range_max'] - rsi_cfg['score_in_range_min'])
            elif 30 <= rsi < rsi_cfg['lower']:
                momentum_score += rsi_cfg['score_30_40']
        # KDJ
        kdj_cfg = config['momentum']['kdj']
        if kdj_cfg['enabled']:
            if row['kdj_k'] > row['kdj_d']:
                momentum_score += kdj_cfg['score_k_above_d']
                if row['kdj_j'] > row['kdj_k']:
                    momentum_score += kdj_cfg['score_j_above_k']
        momentum_score = min(momentum_score, 1.0)

        # 量能得分
        vol_cfg = config['volume']
        volume_score = 0.0
        if vol_cfg['enabled']:
            vr = row['volume_ratio']
            if vr >= 2.0:
                volume_score = vol_cfg['ratio_2_0']
            elif vr >= 1.5:
                volume_score = vol_cfg['ratio_1_5']
            elif vr >= 1.2:
                volume_score = vol_cfg['ratio_1_2']
            elif vr >= 1.0:
                volume_score = vol_cfg['ratio_1_0']
            else:
                volume_score = vol_cfg['ratio_below']

        # 风险惩罚
        risk_penalty = 0.0
        atr_cfg = config['risk']['atr']
        if atr_cfg['enabled']:
            atr = row['atr']
            close = row['close']
            if close > 0:
                atr_pct = atr / close
                if atr_pct > 0.05:
                    risk_penalty += atr_cfg['penalty_5pct']
                elif atr_pct > 0.03:
                    risk_penalty += atr_cfg['penalty_3pct']
        risk_penalty = min(risk_penalty, 1.0)

        # 额外指标加分
        extra_score = 0.0
        extra = config.get('extra', {})
        if extra.get('wr', {}).get('enabled', False):
            if row['wr'] <= extra['wr']['threshold']:  # WR负值，超卖
                extra_score += extra['wr']['score']
        if extra.get('bollinger', {}).get('enabled', False):
            # 突破上轨
            bbu_col = [c for c in row.index if c.startswith('BBU')]
            if bbu_col and row['close'] > row[bbu_col[0]]:
                extra_score += extra['bollinger']['score']
        if extra.get('ema55_bullish', {}).get('enabled', False):
            if row['ema8'] > row['ema21'] > row['ema55']:
                extra_score += extra['ema55_bullish']['score']

        # 加权综合
        w = config['weights']
        tfbi = (w['trend'] * trend_score +
                w['momentum'] * momentum_score +
                w['volume'] * volume_score -
                w['risk'] * risk_penalty) + extra_score
        tfbi = round(max(0.0, min(tfbi, 1.0)), 3)

        buy = tfbi >= config['buy_threshold']
        return {
            'TFBI': tfbi,
            'trend': round(trend_score, 2),
            'momentum': round(momentum_score, 2),
            'volume': round(volume_score, 2),
            'risk': round(risk_penalty, 2),
            'extra': round(extra_score, 2),
            'buy': buy,
            'close': row['close']
        }

# ---------- 数据获取 ----------
@st.cache_data(ttl=600, show_spinner=False)
def get_hot_stocks(n=100):
    try:
        df = ak.stock_zh_a_spot_em()
        df = df.sort_values('总市值', ascending=False).head(n)
        return list(zip(df['代码'], df['名称']))
    except:
        return [
            ('000001','平安银行'),('000002','万科A'),('000858','五粮液'),
            ('002415','海康威视'),('300750','宁德时代'),('600036','招商银行'),
            ('600519','贵州茅台'),('601318','中国平安'),('000333','美的集团'),
            ('601012','隆基绿能'),('002594','比亚迪'),('300059','东方财富')
        ]

@st.cache_data(ttl=300, show_spinner=False)
def fetch_indicators(code):
    """仅获取指标数据（不评分），支持缓存"""
    try:
        end = datetime.now().strftime('%Y%m%d')
        start = (datetime.now() - timedelta(days=120)).strftime('%Y%m%d')
        df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                start_date=start, end_date=end, adjust="qfq")
        if df.empty: return None
        df = df.rename(columns={'日期':'date','开盘':'open','收盘':'close',
                                '最高':'high','最低':'low','成交量':'volume'})
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        df = IndicatorCalculator.calc_all(df)
        if len(df) < 30: return None
        return df.iloc[-1]  # 返回最新一行（Series）
    except:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def get_stock_name(code):
    try:
        df = ak.stock_info_a_code_name()
        match = df[df['code'] == code]
        if not match.empty:
            return match.iloc[0]['name']
    except:
        pass
    return ""

# ---------- Session State 初始化 ----------
if 'custom_stocks' not in st.session_state:
    st.session_state.custom_stocks = []
if 'config' not in st.session_state:
    st.session_state.config = DEFAULT_CONFIG.copy()
if 'saved_configs' not in st.session_state:
    st.session_state.saved_configs = {"默认": DEFAULT_CONFIG.copy()}

# ---------- UI 界面 ----------
st.title("📈 量化选股Pro")
st.caption("趋势共振突破 · 策略指标全自定义")

tab1, tab2, tab3, tab4 = st.tabs(["📋 我的股票池", "⚡ 批量扫描", "🔍 单股检测", "⚙️ 策略配置"])

# ================== Tab1: 股票池管理 ==================
with tab1:
    st.subheader("管理你的监控股票")
    col1, col2 = st.columns([3, 1])
    with col1:
        new_code = st.text_input("股票代码", "", key="new_code_input", placeholder="例如 600519")
    with col2:
        st.write("")
        if st.button("➕ 添加", key="add_btn"):
            code = new_code.strip().zfill(6)
            if code in [c for c,n in st.session_state.custom_stocks]:
                st.warning(f"{code} 已在股票池中")
            else:
                name = get_stock_name(code)
                if not name:
                    manual_name = st.text_input("未获取到名称，请手动输入", key="manual_name")
                    if manual_name:
                        name = manual_name
                if name:
                    st.session_state.custom_stocks.append((code, name))
                    st.success(f"已添加 {code} {name}")
                    st.rerun()
                else:
                    st.error("请输入股票名称")
    if st.session_state.custom_stocks:
        st.write("---")
        st.subheader(f"当前监控 {len(st.session_state.custom_stocks)} 只股票")
        stocks_sorted = sorted(st.session_state.custom_stocks, key=lambda x: x[0])
        for i, (code, name) in enumerate(stocks_sorted):
            c1, c2, c3 = st.columns([2, 3, 1])
            c1.write(f"**{code}**")
            c2.write(name)
            if c3.button("🗑️", key=f"del_{code}_{i}"):
                st.session_state.custom_stocks.remove((code, name))
                st.rerun()
        if st.button("🗑️ 清空全部", key="clear_all"):
            st.session_state.custom_stocks.clear()
            st.rerun()
    else:
        st.info("股票池为空，请添加关注的股票")

# ================== Tab2: 批量扫描 ==================
with tab2:
    st.subheader("选择扫描池")
    scan_source = st.radio("数据源", ["📁 我的股票池", "🔥 热门股 Top N"], horizontal=True)
    target_stocks = []
    if scan_source == "🔥 热门股 Top N":
        num = st.slider("扫描前 N 只", 20, 200, 80, step=10)
        target_stocks = get_hot_stocks(num)
        source_label = f"热门股 Top{len(target_stocks)}"
    else:
        target_stocks = st.session_state.custom_stocks.copy()
        source_label = f"我的股票池({len(target_stocks)}只)"
        if not target_stocks:
            st.warning("股票池为空，请先添加或切换热门股")
    if st.button("🔍 开始扫描", key="start_scan", use_container_width=True):
        if not target_stocks:
            st.error("没有可扫描的股票")
        else:
            progress = st.progress(0)
            status_text = st.empty()
            results = []
            total = len(target_stocks)
            cfg = st.session_state.config  # 使用当前配置
            for i, (code, name) in enumerate(target_stocks):
                status_text.text(f"正在分析 {code} {name} ({i+1}/{total})")
                row = fetch_indicators(code)
                if row is not None:
                    res = SignalEngine.score(row, cfg)
                    if res['buy']:
                        results.append((code, name, res))
                progress.progress((i+1)/total)
            progress.empty()
            status_text.empty()
            if results:
                st.success(f"✅ 在{source_label}中发现 {len(results)} 个买入信号")
                results.sort(key=lambda x: x[2]['TFBI'], reverse=True)
                for code, name, r in results:
                    with st.expander(f"✅ {code} {name}", expanded=True):
                        c1, c2, c3 = st.columns(3)
                        c1.metric("TFBI评分", r['TFBI'])
                        c2.metric("趋势", f"{r['trend']:.0%}")
                        c3.metric("动量", f"{r['momentum']:.0%}")
                        st.write(f"量能: {r['volume']:.0%} | 风险: {r['risk']:.0%} | 额外: {r['extra']:.0%}")
                        st.write(f"当前价: {r['close']:.2f}")
            else:
                st.info(f"在{source_label}中未发现买入信号，可尝试调整策略配置")

# ================== Tab3: 单股检测 ==================
with tab3:
    st.subheader("快速检测任意股票")
    code_detect = st.text_input("输入股票代码", "000001")
    if st.button("检测", key="detect_single", use_container_width=True):
        row = fetch_indicators(code_detect.strip().zfill(6))
        if row is None:
            st.error(f"无法获取 {code_detect} 的数据")
        else:
            res = SignalEngine.score(row, st.session_state.config)
            st.header(f"检测结果：{code_detect}")
            c1, c2, c3 = st.columns(3)
            c1.metric("TFBI评分", res['TFBI'])
            c2.metric("价格", f"{res['close']:.2f}")
            c3.metric("额外加分", f"{res['extra']:.2f}")
            st.subheader("四维得分")
            t_col, m_col, v_col, r_col = st.columns(4)
            t_col.metric("趋势", f"{res['trend']:.0%}")
            m_col.metric("动量", f"{res['momentum']:.0%}")
            v_col.metric("量能", f"{res['volume']:.0%}")
            r_col.metric("风险", f"{res['risk']:.0%}", delta="-", delta_color="inverse")
            if res['buy']:
                st.success("🎯 **触发买入信号！**")
            else:
                st.info("当前不构成买入条件")

# ================== Tab4: 策略配置 ==================
with tab4:
    st.subheader("📐 策略指标参数配置")
    st.caption("调整后点击“保存当前配置”生效，可保存多套方案")

    # 配置管理
    saved_names = list(st.session_state.saved_configs.keys())
    col_mgmt1, col_mgmt2 = st.columns([3, 1])
    with col_mgmt1:
        selected_saved = st.selectbox("加载已保存方案", saved_names, index=saved_names.index("默认") if "默认" in saved_names else 0)
    with col_mgmt2:
        if st.button("加载"):
            if selected_saved in st.session_state.saved_configs:
                st.session_state.config = st.session_state.saved_configs[selected_saved].copy()
                st.success(f"已加载方案：{selected_saved}")
                st.rerun()

    # 使用当前配置的可编辑副本
    cfg = st.session_state.config

    with st.expander("📈 趋势指标 (EMA/MACD)", expanded=True):
        trend_ema = cfg['trend']['ema']
        trend_ema['enabled'] = st.checkbox("启用趋势模块", value=trend_ema['enabled'])
        if trend_ema['enabled']:
            trend_ema['fast'] = st.number_input("EMA快线周期", 3, 50, trend_ema['fast'])
            trend_ema['slow'] = st.number_input("EMA慢线周期", 5, 100, trend_ema['slow'])
            trend_ema['score_ema_fast_above_slow'] = st.slider("快线>慢线 得分", 0.0, 1.0, trend_ema['score_ema_fast_above_slow'], 0.05)
            trend_ema['score_price_above_fast'] = st.slider("价格>快线 得分", 0.0, 1.0, trend_ema['score_price_above_fast'], 0.05)
            trend_ema['score_macd_hist_positive'] = st.slider("MACD柱>0 得分", 0.0, 1.0, trend_ema['score_macd_hist_positive'], 0.05)

    with st.expander("🚀 动量指标 (RSI/KDJ)", expanded=True):
        rsi_cfg = cfg['momentum']['rsi']
        rsi_cfg['enabled'] = st.checkbox("启用RSI", value=rsi_cfg['enabled'])
        if rsi_cfg['enabled']:
            rsi_cfg['lower'] = st.slider("RSI理想区间下限", 10, 50, rsi_cfg['lower'])
            rsi_cfg['upper'] = st.slider("RSI理想区间上限", 50, 90, rsi_cfg['upper'])
            rsi_cfg['score_in_range_min'] = st.slider("区间内最低得分", 0.0, 0.8, rsi_cfg['score_in_range_min'], 0.05)
            rsi_cfg['score_in_range_max'] = st.slider("区间内最高得分", 0.0, 0.8, rsi_cfg['score_in_range_max'], 0.05)
            rsi_cfg['score_30_40'] = st.slider("30-40区间得分", 0.0, 0.5, rsi_cfg['score_30_40'], 0.05)
        kdj_cfg = cfg['momentum']['kdj']
        kdj_cfg['enabled'] = st.checkbox("启用KDJ", value=kdj_cfg['enabled'])
        if kdj_cfg['enabled']:
            kdj_cfg['score_k_above_d'] = st.slider("K>D得分", 0.0, 0.5, kdj_cfg['score_k_above_d'], 0.05)
            kdj_cfg['score_j_above_k'] = st.slider("J>K额外加分", 0.0, 0.3, kdj_cfg['score_j_above_k'], 0.05)

    with st.expander("📊 成交量指标", expanded=True):
        vol_cfg = cfg['volume']
        vol_cfg['enabled'] = st.checkbox("启用成交量", value=vol_cfg['enabled'])
        if vol_cfg['enabled']:
            st.write("量比阈值及对应得分：")
            vol_cfg['ratio_2_0'] = st.slider("量比≥2.0得分", 0.0, 1.0, vol_cfg['ratio_2_0'], 0.05)
            vol_cfg['ratio_1_5'] = st.slider("量比≥1.5得分", 0.0, 1.0, vol_cfg['ratio_1_5'], 0.05)
            vol_cfg['ratio_1_2'] = st.slider("量比≥1.2得分", 0.0, 1.0, vol_cfg['ratio_1_2'], 0.05)
            vol_cfg['ratio_1_0'] = st.slider("量比≥1.0得分", 0.0, 1.0, vol_cfg['ratio_1_0'], 0.05)
            vol_cfg['ratio_below'] = st.slider("量比<1.0得分", 0.0, 0.5, vol_cfg['ratio_below'], 0.05)

    with st.expander("⚠️ 风险控制 (ATR)", expanded=True):
        atr_cfg = cfg['risk']['atr']
        atr_cfg['enabled'] = st.checkbox("启用波动率惩罚", value=atr_cfg['enabled'])
        if atr_cfg['enabled']:
            atr_cfg['penalty_5pct'] = st.slider("ATR>5% 惩罚", 0.0, 1.0, atr_cfg['penalty_5pct'], 0.05)
            atr_cfg['penalty_3pct'] = st.slider("ATR>3% 惩罚", 0.0, 1.0, atr_cfg['penalty_3pct'], 0.05)

    with st.expander("✨ 额外增强指标", expanded=False):
        extra = cfg.setdefault('extra', {})
        # 威廉指标
        wr = extra.setdefault('wr', {'enabled': False, 'threshold': -80, 'score': 0.15})
        wr['enabled'] = st.checkbox("启用威廉WR超卖", value=wr['enabled'])
        if wr['enabled']:
            wr['threshold'] = st.slider("WR阈值(低于此值加分)", -100, -20, wr['threshold'])
            wr['score'] = st.slider("WR加分", 0.0, 0.3, wr['score'], 0.05)
        # 布林带突破
        bb = extra.setdefault('bollinger', {'enabled': False, 'score': 0.2})
        bb['enabled'] = st.checkbox("启用布林带上轨突破", value=bb['enabled'])
        if bb['enabled']:
            bb['score'] = st.slider("布林突破加分", 0.0, 0.3, bb['score'], 0.05)
        # 均线多头排列
        ema55 = extra.setdefault('ema55_bullish', {'enabled': False, 'score': 0.1})
        ema55['enabled'] = st.checkbox("启用EMA多头排列(8>21>55)", value=ema55['enabled'])
        if ema55['enabled']:
            ema55['score'] = st.slider("多头排列加分", 0.0, 0.25, ema55['score'], 0.05)

    with st.expander("⚖️ 权重 & 买入阈值", expanded=True):
        w = cfg['weights']
        w['trend'] = st.slider("趋势权重", 0.0, 1.0, w['trend'], 0.05)
        w['momentum'] = st.slider("动量权重", 0.0, 1.0, w['momentum'], 0.05)
        w['volume'] = st.slider("成交量权重", 0.0, 1.0, w['volume'], 0.05)
        w['risk'] = st.slider("风险惩罚权重", 0.0, 1.0, w['risk'], 0.05)
        cfg['buy_threshold'] = st.slider("买入信号阈值 (TFBI≥)", 0.3, 0.9, cfg['buy_threshold'], 0.01)

    # 保存/重置按钮
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        save_name = st.text_input("方案名称", "自定义1")
        if st.button("💾 保存当前配置为新方案"):
            st.session_state.saved_configs[save_name] = cfg.copy()
            st.success(f"方案“{save_name}”已保存")
    with col_btn2:
        if st.button("🔄 重置为默认配置"):
            st.session_state.config = DEFAULT_CONFIG.copy()
            st.session_state.saved_configs["默认"] = DEFAULT_CONFIG.copy()
            st.success("已重置为默认配置")
            st.rerun()
    if st.button("💾 保存当前配置（覆盖当前加载的方案）"):
        # 覆盖当前选择加载的方案
        if selected_saved in st.session_state.saved_configs:
            st.session_state.saved_configs[selected_saved] = cfg.copy()
            st.success(f"已更新方案“{selected_saved}”")
        else:
            st.warning("请先选择一个方案或输入新名称保存")

st.divider()
st.caption("⚠️ 免责声明：本App仅供学习研究，不构成投资建议。投资有风险，入市需谨慎。")
st.write(f"🕒 数据更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
```

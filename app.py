import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- 頁面設定 ---
st.set_page_config(layout="wide", page_title="史丹．溫斯坦 股票分析工具")

# --- 自定義 CSS ---
st.markdown("""
<style>
    .report-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        border-left: 5px solid #4e8cff;
        margin-bottom: 20px;
    }
    .bullish { color: #007041; font-weight: bold; }
    .bearish { color: #d93025; font-weight: bold; }
    .neutral { color: #5f6368; font-weight: bold; }
    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# --- 核心函數：計算加權移動平均 (WMA) ---
def calculate_wma(series, window=30):
    """
    計算加權移動平均線 (Weighted Moving Average)
    權重隨時間線性增加：1, 2, 3, ..., window
    這符合溫斯坦書中 p.39 的要求，對近期價格更敏感。
    """
    weights = np.arange(1, window + 1)
    wma = series.rolling(window).apply(
        lambda prices: np.dot(prices, weights) / weights.sum(),
        raw=True
    )
    return wma

# --- 核心函數：數據抓取與處理 ---
@st.cache_data(ttl=3600)  # 快取 1 小時以優化效能
def get_data(ticker, benchmark, period="5y"):
    try:
        # 1. 抓取個股數據 (週線)
        stock = yf.Ticker(ticker)
        # auto_adjust=True 會自動處理除權息，讓技術指標更準確
        df_stock = stock.history(period=period, interval="1wk", auto_adjust=True)
        
        # 2. 抓取大盤數據 (週線)
        index = yf.Ticker(benchmark)
        df_index = index.history(period=period, interval="1wk", auto_adjust=True)
        
        if df_stock.empty:
            return None, None, f"找不到股票代碼 {ticker} 的數據，請確認代碼是否正確。"
            
        # 3. 數據對齊 (以個股索引為準，確保時間軸一致)
        df = df_stock.copy()
        # 移除時區資訊以便對齊
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df_index.index = pd.to_datetime(df_index.index).tz_localize(None)
        
        # 合併大盤收盤價用於計算 RS
        # 使用 reindex 確保大盤數據對應到個股的週次
        df['Index_Close'] = df_index['Close'].reindex(df.index, method='ffill')
        
        # 移除沒有數據的行
        df = df.dropna(subset=['Close', 'Index_Close']) 

        # --- 計算溫斯坦關鍵指標 ---
        
        # A. 30週 WMA (加權移動平均)
        df['30W_WMA'] = calculate_wma(df['Close'], window=30)
        
        # B. WMA 趨勢 (斜率)
        # 判斷方式：本週 WMA > 上週 WMA 為上升
        df['WMA_Trend'] = np.where(df['30W_WMA'] > df['30W_WMA'].shift(1), 1, -1)
        
        # C. 相對強度 (RS)
        # 原始 RS = 個股收盤價 / 大盤收盤價
        df['RS_Raw'] = df['Close'] / df['Index_Close']
        # 為了更清楚顯示 RS 的長期趨勢，通常會計算 RS 的移動平均 (例如 52週)
        # 溫斯坦的 Mansfield RS 本質上是 (RS_Raw / RS_MA52) - 1，這裡我們直接畫出 RS 和它的均線
        df['RS_MA52'] = df['RS_Raw'].rolling(window=52).mean()
        
        # D. 成交量突破
        # 計算過去 4 週的平均成交量 (不含本週，shift(1))
        df['Vol_MA4'] = df['Volume'].rolling(window=4).mean().shift(1)
        # 判斷是否大於 2 倍 (書中 p.25)
        df['Vol_Breakout'] = df['Volume'] > (2 * df['Vol_MA4'])
        
        # E. 52週高點 (用於判斷是否進入處女地/阻力最小路徑)
        df['52W_High'] = df['Close'].rolling(window=52).max().shift(1)
        
        return df, stock.info, None
        
    except Exception as e:
        return None, None, f"發生錯誤: {str(e)}"

# --- 側邊欄 UI ---
with st.sidebar:
    st.header("⚙️ 分析設定")
    
    st.markdown("---")
    st.subheader("1. 輸入股票")
    ticker_input = st.text_input("股票代碼 (Yahoo Finance)", value="AAPL", help="美股輸入代碼即可 (如 NVDA)，台股請加 .TW (如 2330.TW)")
    
    st.subheader("2. 選擇比較基準 (大盤)")
    benchmark_options = {
        "^GSPC": "S&P 500 (美股標準)",
        "^TWII": "台灣加權指數 (台股標準)",
        "^IXIC": "NASDAQ 指數",
        "^DJI": "道瓊工業指數",
        "^SOX": "費城半導體指數"
    }
    benchmark_input = st.selectbox(
        "用於計算相對強度 (RS)",
        options=list(benchmark_options.keys()),
        format_func=lambda x: benchmark_options[x]
    )
    
    st.markdown("---")
    analyze_btn = st.button("🚀 開始分析", type="primary", use_container_width=True)
    
    st.markdown("### 📚 關於溫斯坦法則")
    st.info(
        "**核心觀念：**\n"
        "1. **週線分析**：濾除日線雜訊。\n"
        "2. **30週 WMA**：判斷長期多空分界。\n"
        "3. **四階段**：\n"
        "   - 第一階段：打底 (觀望)\n"
        "   - 第二階段：上升 (買進/持有)\n"
        "   - 第三階段：做頭 (賣出/減碼)\n"
        "   - 第四階段：下跌 (放空/避開)"
    )

# --- 主程式邏輯 ---
if analyze_btn:
    with st.spinner(f'正在分析 {ticker_input} 的週線數據...'):
        df, info, error = get_data(ticker_input.upper(), benchmark_input)
        
    if error:
        st.error(error)
    else:
        # 取得最新數據
        last_row = df.iloc[-1]
        prev_row = df.iloc[-2]
        
        # 公司資訊
        company_name = info.get('longName', ticker_input.upper())
        currency = info.get('currency', 'USD')
        current_price = last_row['Close']
        price_change = current_price - prev_row['Close']
        pct_change = (price_change / prev_row['Close']) * 100
        
        # --- 顯示標題區 ---
        st.title(f"{company_name}")
        st.markdown(f"**代碼:** {ticker_input.upper()} | **貨幣:** {currency}")
        
        # 頂部指標卡片
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("本週收盤價", f"{current_price:,.2f}", f"{pct_change:+.2f}%")
        with col2:
            trend_icon = "↗️" if last_row['WMA_Trend'] == 1 else "↘️"
            st.metric("30週 WMA (加權)", f"{last_row['30W_WMA']:,.2f}", 
                      f"{trend_icon} {'上升' if last_row['WMA_Trend'] == 1 else '下降'}",
                      delta_color="normal")
        with col3:
            # 確保分母不為0
            vol_ratio = last_row['Volume'] / last_row['Vol_MA4'] if (pd.notna(last_row['Vol_MA4']) and last_row['Vol_MA4'] > 0) else 0
            is_vol_breakout = last_row['Vol_Breakout']
            st.metric("成交量倍數 (vs 4週均量)", f"{vol_ratio:.1f}x", 
                      "🔥 爆量突破" if is_vol_breakout else "一般",
                      delta_color="off")
        with col4:
            rs_val = last_row['RS_Raw']
            rs_prev = prev_row['RS_Raw']
            rs_delta = (rs_val - rs_prev) / rs_prev * 100
            st.metric("相對強度 (RS)", f"{rs_val:.4f}", f"{rs_delta:+.2f}%")

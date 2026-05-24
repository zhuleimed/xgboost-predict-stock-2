#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征工程模块
包含原有的约93个特征 + 新增的财务指标特征+ 新增的个股衍生特征
支持多进程处理和数据缓存
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 多进程库
import multiprocessing
from multiprocessing import cpu_count
import math
import time

# 工具函数
from utils import log_message, get_stock_codes, get_stock_type, is_limit_up
from config import config

# 导入并行计算模块
from market_feature_parallel import (
    precompute_market_features_parallel,
    calculate_optimal_batch_size
)

# ============================================================================
# 基础工具函数
# ============================================================================

def load_and_preprocess_stock_data(file_path, min_days=720):
    """
    加载并预处理单支股票的日线数据，计算丰富的技术指标和财务指标
    新增：更多个股衍生特征，增强个股特征表达
    
    返回：包含技术特征 + 财务特征 + 新增衍生特征的DataFrame，或None（如果数据无效）
    """
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
        
        # 1. 转换数值类型
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'turn', 'pctChg', 'amount', 'isST']
        # 添加财务指标列
        financial_cols = config.FINANCIAL_COLS
        numeric_cols.extend([col for col in financial_cols if col in df.columns])
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        if 'date' not in df.columns:
            return None
        df['date'] = df['date'].astype(str)
        
        # 2. 过滤ST股（根据最新一日状态）
        if 'isST' in df.columns and len(df) > 0:
            if pd.notna(df.iloc[-1]['isST']) and float(df.iloc[-1]['isST']) == 1:
                return None
        
        # 3. 检查数据长度和质量
        if len(df) < min_days:
            return None
        df = df.sort_values('date').reset_index(drop=True)
        df = df.iloc[-min_days:].copy().reset_index(drop=True)
        
        # 检查关键列的数据缺失率
        required_cols = ['open', 'high', 'low', 'close', 'volume', 'pctChg']
        for col in required_cols:
            if col in df.columns:
                if df[col].isna().sum() / len(df) > 0.2:
                    return None
        
        # ========== 开始计算技术指标特征 ==========
        
        # A. 基础量价特征
        df['MA5'] = df['close'].rolling(window=5, min_periods=5).mean()
        df['MA10'] = df['close'].rolling(window=10, min_periods=10).mean()
        df['MA20'] = df['close'].rolling(window=20, min_periods=20).mean()
        df['MA30'] = df['close'].rolling(window=30, min_periods=30).mean()
        df['MA60'] = df['close'].rolling(window=60, min_periods=60).mean()
        df['MA120'] = df['close'].rolling(window=120, min_periods=120).mean()
        
        # 成交量特征
        df['VOLUME_MA5'] = df['volume'].rolling(window=5, min_periods=5).mean()
        df['VOLUME_MA20'] = df['volume'].rolling(window=20, min_periods=20).mean()
        df['VOLUME_RATIO_5'] = df['volume'] / (df['VOLUME_MA5'] + 1e-8)
        df['VOLUME_RATIO_20'] = df['volume'] / (df['VOLUME_MA20'] + 1e-8)
        
        # B. 动量与趋势指标
        # 收益率
        df['RETURN_1'] = df['close'].pct_change(1)
        df['RETURN_3'] = df['close'].pct_change(3)
        df['RETURN_5'] = df['close'].pct_change(5)
        df['RETURN_10'] = df['close'].pct_change(10)
        df['RETURN_20'] = df['close'].pct_change(20)
        df['RETURN_60'] = df['close'].pct_change(60)
        
        # RSI（相对强弱指数）
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-8)
        df['RSI_14'] = 100 - (100 / (1 + rs))
        
        # 新增：RSI衍生特征
        df['RSI_OVERBOUGHT'] = (df['RSI_14'] > 70).astype(int)
        df['RSI_OVERSOLD'] = (df['RSI_14'] < 30).astype(int)
        df['RSI_TREND'] = df['RSI_14'].rolling(window=5).mean() - df['RSI_14'].rolling(window=20).mean()
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD_DIF'] = exp1 - exp2
        df['MACD_DEA'] = df['MACD_DIF'].ewm(span=9, adjust=False).mean()
        df['MACD_HIST'] = df['MACD_DIF'] - df['MACD_DEA']
        
        # 新增：MACD衍生特征
        df['MACD_CROSS'] = ((df['MACD_DIF'] > df['MACD_DEA']) & (df['MACD_DIF'].shift(1) <= df['MACD_DEA'].shift(1))).astype(int)
        df['MACD_TREND'] = df['MACD_HIST'].rolling(window=5).mean()
        
        # C. 波动率与通道指标
        # 真实波幅（ATR）
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR_14'] = true_range.rolling(window=14).mean()
        
        # 布林带
        df['BOLL_MID'] = df['close'].rolling(window=20).mean()
        rolling_std = df['close'].rolling(window=20).std()
        df['BOLL_UPPER'] = df['BOLL_MID'] + 2 * rolling_std
        df['BOLL_LOWER'] = df['BOLL_MID'] - 2 * rolling_std
        df['BOLL_POSITION'] = (df['close'] - df['BOLL_LOWER']) / (df['BOLL_UPPER'] - df['BOLL_LOWER'] + 1e-8)
        
        # 新增：布林带衍生特征
        df['BOLL_WIDTH'] = (df['BOLL_UPPER'] - df['BOLL_LOWER']) / df['BOLL_MID']
        df['BOLL_SQUEEZE'] = (df['BOLL_WIDTH'] < df['BOLL_WIDTH'].rolling(window=20).mean() * 0.8).astype(int)
        
        # 振幅
        df['AMPLITUDE'] = (df['high'] - df['low']) / df['close'].shift(1) * 100
        
        # D. 价格位置与突破特征
        # 相对均线位置
        df['PRICE_MA5_RATIO'] = df['close'] / df['MA5'] - 1
        df['PRICE_MA20_RATIO'] = df['close'] / df['MA20'] - 1
        df['PRICE_MA60_RATIO'] = df['close'] / df['MA60'] - 1
        
        # 新增：均线排列特征
        df['MA_ARRANGEMENT_5_20'] = (df['MA5'] > df['MA20']).astype(int)
        df['MA_ARRANGEMENT_10_30'] = (df['MA10'] > df['MA30']).astype(int)
        df['MA_GOLDEN_CROSS'] = ((df['MA5'] > df['MA20']) & (df['MA5'].shift(1) <= df['MA20'].shift(1))).astype(int)
        
        # 突破N日高点
        df['HIGH_20'] = df['high'].rolling(window=20, min_periods=20).max().shift(1)
        df['HIGH_60'] = df['high'].rolling(window=60, min_periods=60).max().shift(1)
        df['IS_BREAK_HIGH_20'] = (df['close'] > df['HIGH_20']).astype(int)
        df['IS_BREAK_HIGH_60'] = (df['close'] > df['HIGH_60']).astype(int)
        
        # E. 资金与成本特征
        # 换手率特征
        if 'turn' in df.columns:
            df['TURN_MA5'] = df['turn'].rolling(window=5, min_periods=5).mean()
            df['TURN_RATIO'] = df['turn'] / (df['TURN_MA5'] + 1e-8)
            df['TURN_TREND'] = df['turn'].rolling(window=5).mean() - df['turn'].rolling(window=20).mean()
        
        # 价格在近期K线中的位置（用于判断日内强度）
        df['CLOSE_POSITION'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8)
        
        # 新增：价格强度特征
        df['PRICE_STRENGTH'] = ((df['close'] > df['open']).astype(int) * 0.5 + 
                               (df['close'] > df['close'].shift(1)).astype(int) * 0.3 + 
                               (df['close'] > df['MA20']).astype(int) * 0.2)
        
        # ========== 新增30个个股特征（增强个股特征表达） ==========
        
        # 1. 动量特征（新增8个）
        df['MOMENTUM_5'] = df['close'] / df['close'].shift(5) - 1
        df['MOMENTUM_10'] = df['close'] / df['close'].shift(10) - 1
        df['MOMENTUM_20'] = df['close'] / df['close'].shift(20) - 1
        df['MOMENTUM_60'] = df['close'] / df['close'].shift(60) - 1
        df['PRICE_CHANGE_RATE_5'] = df['close'].pct_change(5)
        df['PRICE_CHANGE_RATE_10'] = df['close'].pct_change(10)
        df['PRICE_CHANGE_RATE_20'] = df['close'].pct_change(20)
        df['PRICE_CHANGE_RATE_60'] = df['close'].pct_change(60)
        
        # 动量趋势
        df['MOMENTUM_TREND_5_20'] = df['MOMENTUM_5'] - df['MOMENTUM_20']
        df['MOMENTUM_ACCELERATION'] = df['MOMENTUM_5'] - df['MOMENTUM_5'].shift(5)
        
        # 2. 波动率特征（新增6个）
        df['VOLATILITY_5'] = df['close'].rolling(window=5).std()
        df['VOLATILITY_10'] = df['close'].rolling(window=10).std()
        df['VOLATILITY_20'] = df['close'].rolling(window=20).std()
        df['VOLATILITY_60'] = df['close'].rolling(window=60).std()
        df['HIGH_LOW_RATIO'] = df['high'] / df['low']
        df['VOLATILITY_RATIO'] = df['VOLATILITY_5'] / (df['VOLATILITY_20'] + 1e-8)
        
        # 波动率趋势
        df['VOLATILITY_TREND'] = df['VOLATILITY_5'] - df['VOLATILITY_20']
        
        # 3. 价格位置特征（新增8个）
        df['PRICE_MA10_RATIO'] = df['close'] / df['MA10'] - 1
        df['PRICE_MA30_RATIO'] = df['close'] / df['MA30'] - 1
        df['PRICE_MA120_RATIO'] = df['close'] / df['MA120'] - 1
        df['HIGH_250'] = df['high'].rolling(window=250, min_periods=250).max().shift(1)
        df['LOW_250'] = df['low'].rolling(window=250, min_periods=250).min().shift(1)
        df['WEEK52_POSITION'] = (df['close'] - df['LOW_250']) / (df['HIGH_250'] - df['LOW_250'] + 1e-8)
        df['PRICE_MA_DISTANCE'] = (df['close'] - df['MA20']) / (df['VOLATILITY_20'] + 1e-8)
        
        # 价格相对强度（相对于自身历史）
        df['PRICE_RELATIVE_STRENGTH'] = df['close'] / df['close'].rolling(window=60).mean() - 1
        
        # 4. 成交量特征（新增6个）
        df['VOLUME_CHANGE_RATE'] = df['volume'].pct_change()
        df['VOLUME_CHANGE_RATE_5'] = df['volume'].pct_change(5)
        df['VOLUME_CHANGE_RATE_20'] = df['volume'].pct_change(20)
        
        # OBV（能量潮）
        df['OBV'] = 0
        for i in range(1, len(df)):
            if df['close'].iloc[i] > df['close'].iloc[i-1]:
                df.loc[df.index[i], 'OBV'] = df['OBV'].iloc[i-1] + df['volume'].iloc[i]
            elif df['close'].iloc[i] < df['close'].iloc[i-1]:
                df.loc[df.index[i], 'OBV'] = df['OBV'].iloc[i-1] - df['volume'].iloc[i]
            else:
                df.loc[df.index[i], 'OBV'] = df['OBV'].iloc[i-1]
        
        df['MF_MULTIPLIER'] = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'] + 1e-8)
        df['MF_VOLUME'] = df['MF_MULTIPLIER'] * df['volume']
        df['ADL'] = df['MF_VOLUME'].cumsum()
        df['TP'] = (df['high'] + df['low'] + df['close']) / 3
        df['VWAP'] = (df['TP'] * df['volume']).cumsum() / df['volume'].cumsum()
        
        # 成交量趋势
        df['VOLUME_TREND'] = df['volume'].rolling(window=5).mean() - df['volume'].rolling(window=20).mean()
        
        # 5. 技术指标（新增8个）
        df['WILLIAMS_R'] = (df['high'].rolling(window=14).max() - df['close']) / (df['high'].rolling(window=14).max() - df['low'].rolling(window=14).min() + 1e-8) * -100
        df['BIAS_5'] = (df['close'] - df['MA5']) / df['MA5'] * 100
        df['BIAS_20'] = (df['close'] - df['MA20']) / df['MA20'] * 100
        df['ROC_5'] = (df['close'] / df['close'].shift(5) - 1) * 100
        df['ROC_10'] = (df['close'] / df['close'].shift(10) - 1) * 100
        df['ROC_20'] = (df['close'] / df['close'].shift(20) - 1) * 100
        
        # KD指标
        low_9 = df['low'].rolling(window=9).min()
        high_9 = df['high'].rolling(window=9).max()
        df['RSV'] = (df['close'] - low_9) / (high_9 - low_9 + 1e-8) * 100
        df['K'] = df['RSV'].ewm(com=2).mean()
        df['D'] = df['K'].ewm(com=2).mean()
        df['J'] = 3 * df['K'] - 2 * df['D']
        
        # 6. 突破特征（新增6个）
        df['LOW_20'] = df['low'].rolling(window=20, min_periods=20).min().shift(1)
        df['LOW_60'] = df['low'].rolling(window=60, min_periods=60).min().shift(1)
        df['IS_BREAK_LOW_20'] = (df['close'] < df['LOW_20']).astype(int)
        df['IS_BREAK_LOW_60'] = (df['close'] < df['LOW_60']).astype(int)
        df['NEAR_HIGH_20'] = (df['close'] / df['HIGH_20'] - 1) * 100
        df['NEAR_LOW_20'] = (df['close'] / df['LOW_20'] - 1) * 100
        
        # 突破强度
        df['BREAK_STRENGTH'] = df['IS_BREAK_HIGH_20'] * 0.5 + df['IS_BREAK_HIGH_60'] * 0.3 + df['IS_BREAK_LOW_20'] * (-0.3) + df['IS_BREAK_LOW_60'] * (-0.5)
        
        # 7. 价格形态（新增4个）
        df['GAP_UP'] = ((df['open'] > df['high'].shift(1)) & (df['open'] > df['close'].shift(1))).astype(int)
        df['GAP_DOWN'] = ((df['open'] < df['low'].shift(1)) & (df['open'] < df['close'].shift(1))).astype(int)
        
        # 价格模式识别
        df['HIGHER_HIGH'] = (df['high'] > df['high'].shift(1)).astype(int)
        df['HIGHER_LOW'] = (df['low'] > df['low'].shift(1)).astype(int)
        df['UPTREND'] = (df['HIGHER_HIGH'] & df['HIGHER_LOW']).astype(int)
        
        # 8. 相对强度特征（新增4个）- 相对于自身历史，不是相对于大盘
        df['RELATIVE_STRENGTH_5'] = df['RETURN_5'] - df['RETURN_5'].rolling(window=20).mean()
        df['RELATIVE_STRENGTH_10'] = df['RETURN_10'] - df['RETURN_10'].rolling(window=20).mean()
        df['RELATIVE_STRENGTH_20'] = df['RETURN_20'] - df['RETURN_20'].rolling(window=20).mean()
        df['RELATIVE_STRENGTH_60'] = df['RETURN_60'] - df['RETURN_60'].rolling(window=20).mean()
        
        # ========== 新增：高级个股特征（进一步强化个股特征） ==========
    
        # 1. 价格动量加速特征
        df['MOMENTUM_ACCEL_5'] = df['MOMENTUM_5'] - df['MOMENTUM_5'].shift(5)
        df['MOMENTUM_ACCEL_10'] = df['MOMENTUM_10'] - df['MOMENTUM_10'].shift(10)
        
        # 2. 相对强弱特征（相对于自身历史，不同时间尺度）
        df['RS_5_20'] = df['RETURN_5'] / (df['RETURN_20'].abs() + 1e-8)
        df['RS_10_60'] = df['RETURN_10'] / (df['RETURN_60'].abs() + 1e-8)
        
        # 3. 价格效率特征（涨跌幅/波动率）
        df['PRICE_EFFICIENCY_5'] = df['RETURN_5'] / (df['VOLATILITY_5'] + 1e-8)
        df['PRICE_EFFICIENCY_20'] = df['RETURN_20'] / (df['VOLATILITY_20'] + 1e-8)
        
        # 4. 成交量效率特征（成交量变化/价格变化）
        df['VOLUME_EFFICIENCY'] = df['VOLUME_CHANGE_RATE'] / (df['RETURN_1'].abs() + 1e-8)
        
        # 5. 价格稳定性特征（价格在均线附近的稳定性）
        df['PRICE_STABILITY_5'] = 1.0 / (df['close'].rolling(window=5).std() / df['close'].rolling(window=5).mean() + 1e-8)
        df['PRICE_STABILITY_20'] = 1.0 / (df['close'].rolling(window=20).std() / df['close'].rolling(window=20).mean() + 1e-8)
        
        # 6. 趋势一致性特征（短期趋势与长期趋势的一致性）
        df['TREND_CONSISTENCY_5_20'] = np.sign(df['MOMENTUM_5']) * np.sign(df['MOMENTUM_20'])
        df['TREND_CONSISTENCY_10_60'] = np.sign(df['MOMENTUM_10']) * np.sign(df['MOMENTUM_60'])
        
        # 7. 价格反转特征（超买超卖后的反转概率）
        df['REVERSAL_PROB_RSI'] = (df['RSI_14'].shift(1) > 70).astype(int) - (df['RSI_14'].shift(1) < 30).astype(int)
        df['REVERSAL_PROB_BOLL'] = (df['BOLL_POSITION'].shift(1) > 0.9).astype(int) - (df['BOLL_POSITION'].shift(1) < 0.1).astype(int)
        
        # 8. 成交量聚集特征（连续放量或缩量）
        df['VOLUME_CLUSTER_UP'] = ((df['volume'] > df['VOLUME_MA5']) & 
                                   (df['volume'].shift(1) > df['VOLUME_MA5'].shift(1)) &
                                   (df['volume'].shift(2) > df['VOLUME_MA5'].shift(2))).astype(int)
        df['VOLUME_CLUSTER_DOWN'] = ((df['volume'] < df['VOLUME_MA5']) & 
                                     (df['volume'].shift(1) < df['VOLUME_MA5'].shift(1)) &
                                     (df['volume'].shift(2) < df['VOLUME_MA5'].shift(2))).astype(int)
        
        # 9. 价格突破强度特征（突破的幅度和成交量配合）
        df['BREAKOUT_STRENGTH'] = df['IS_BREAK_HIGH_20'] * (df['PRICE_MA20_RATIO'] * df['VOLUME_RATIO_5'])
        
        # 10. 技术指标共振特征（多个技术指标同时发出信号）
        df['TECH_CONFIRMATION'] = ((df['RSI_14'] > 50).astype(int) + 
                                   (df['MACD_DIF'] > df['MACD_DEA']).astype(int) + 
                                   (df['close'] > df['MA20']).astype(int)) / 3.0
        
        # 11. 波动率聚集特征（波动率的自相关性）
        df['VOLATILITY_CLUSTER'] = ((df['VOLATILITY_5'] > df['VOLATILITY_5'].rolling(window=20).mean()) &
                                   (df['VOLATILITY_5'].shift(1) > df['VOLATILITY_5'].rolling(window=20).mean().shift(1))).astype(int)
        
        # 12. 价格路径特征（价格达到当前位置的路径效率）
        df['PRICE_PATH_EFFICIENCY'] = (df['close'] - df['close'].shift(20)).abs() / df['ATR_14'].rolling(window=20).sum()
        
        # 13. 成交量分布特征（成交量在价格区间内的分布）
        df['VOLUME_DISTRIBUTION'] = df['CLOSE_POSITION'] * df['VOLUME_RATIO_5']
        
        # 14. 时间序列特征（季节性、周期性）
        # 将日期转换为数值特征（月份、星期等）
        if 'date' in df.columns:
            df['date_dt'] = pd.to_datetime(df['date'])
            df['MONTH'] = df['date_dt'].dt.month
            df['DAY_OF_MONTH'] = df['date_dt'].dt.day
            df['DAY_OF_WEEK'] = df['date_dt'].dt.dayofweek
            df['IS_MONTH_END'] = (df['date_dt'].dt.is_month_end).astype(int)
            df['IS_QUARTER_END'] = (df['date_dt'].dt.is_quarter_end).astype(int)
            df.drop('date_dt', axis=1, inplace=True)
        
        # 15. 价格动量与成交量动量的相关性
        df['PRICE_VOLUME_CORR_5'] = df['close'].rolling(window=5).corr(df['volume'])
        df['PRICE_VOLUME_CORR_20'] = df['close'].rolling(window=20).corr(df['volume'])

        # ========== 新增财务指标特征 ==========
        
        # 检查财务指标列是否存在
        for financial_col in financial_cols:
            if financial_col in df.columns:
                # 1. 原始财务指标
                df[f'{financial_col}_RAW'] = df[financial_col]
                
                # 2. 财务指标变化率
                for window in [5, 10, 20, 60]:
                    if len(df) >= window:
                        df[f'{financial_col}_CHANGE_{window}'] = df[financial_col].pct_change(window)
                
                # 3. 财务指标移动平均
                for window in config.FINANCIAL_WINDOWS:
                    if len(df) >= window:
                        df[f'{financial_col}_MA{window}'] = df[financial_col].rolling(window=window, min_periods=window).mean()
                
                # 4. 财务指标与价格比率
                df[f'{financial_col}_PRICE_RATIO'] = df[financial_col] / (df['close'] + 1e-8)
                
                # 5. 财务指标分位数（相对历史位置）
                if len(df) >= 60:
                    df[f'{financial_col}_PERCENTILE_60'] = df[financial_col].rolling(window=60, min_periods=60).apply(
                        lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-8) if x.max() > x.min() else 0.5
                    )
        
        # 6. 复合财务指标
        if all(col in df.columns for col in ['peTTM', 'pbMRQ']):
            df['PE_PB_RATIO'] = df['peTTM'] / (df['pbMRQ'] + 1e-8)
        
        if all(col in df.columns for col in ['psTTM', 'pcfNcfTTM']):
            df['PS_PCF_RATIO'] = df['psTTM'] / (df['pcfNcfTTM'] + 1e-8)
        
        # 7. 财务指标波动率
        for financial_col in financial_cols:
            if financial_col in df.columns:
                for window in [20, 60]:
                    if len(df) >= window:
                        df[f'{financial_col}_VOLATILITY_{window}'] = df[financial_col].rolling(window=window).std() / (
                            df[financial_col].rolling(window=window).mean() + 1e-8)
        
        # 8. 财务指标异常检测（Z-score）
        for financial_col in financial_cols:
            if financial_col in df.columns:
                if len(df) >= 60:
                    rolling_mean = df[financial_col].rolling(window=60, min_periods=60).mean()
                    rolling_std = df[financial_col].rolling(window=60, min_periods=60).std()
                    df[f'{financial_col}_ZSCORE'] = (df[financial_col] - rolling_mean) / (rolling_std + 1e-8)
        
        # 替换无穷大值和NaN值
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        return df
        
    except Exception as e:
        log_message(f"加载或处理股票数据失败 {file_path}: {str(e)}", "ERROR", "feature_engineer")
        import traceback
        traceback.print_exc()
        return None

def load_and_preprocess_stock_data_wrapper(args):
    """包装函数，用于多进程调用load_and_preprocess_stock_data"""
    file_path, min_days = args
    stock_code = os.path.basename(file_path).replace('.csv', '')
    result = load_and_preprocess_stock_data(file_path, min_days)
    return stock_code, result

# ============================================================================
# 市场特征计算器（修改版，使用并行计算）
# ============================================================================

class EnhancedMarketFeatureCalculator:
    """
    增强版市场特征计算器（包含原有市场特征和指数特征）
    现在使用并行计算加速市场特征计算
    """
    
    # 定义核心指数映射（拼音文件名 -> 中文描述）
    CORE_INDICES = {
        'shangzhengzhishu': '上证指数',
        'hushen300': '沪深300',
        'zhongzheng500': '中证500',
        'shenzhengchengzhi': '深证成指',
        'shangzheng50': '上证50',
        'shenzhengzongzhi': '深证综指'
    }
    
    # 修订：添加索引映射，用于保持特征名称的一致性
    INDEX_FEATURE_MAP = {
        'shangzhengzhishu': 'sh.000001',
        'hushen300': 'sh.000300',
        'zhongzheng500': 'sh.000905',
        'shenzhengchengzhi': 'sz.399001',
        'shangzheng50': 'sh.000016',
        'shenzhengzongzhi': 'sz.399106'
    }
    
    def __init__(self, data_dir, recent_days=720, use_multiprocessing=True, n_processes=None):
        """
        初始化市场特征计算器
        """
        self.data_dir = data_dir
        self.index_data_dir = os.path.join(data_dir, "index_k_data")
        self.recent_days = recent_days
        self.market_features_cache = {}
        self.stock_data_cache = {}
        self.index_data_cache = {}
        self.common_dates = None
        
        # 多进程配置
        self.use_multiprocessing = use_multiprocessing
        if n_processes is None:
            self.n_processes = max(1, cpu_count() - 3)
        else:
            self.n_processes = max(1, min(n_processes, cpu_count()))
        
        log_message(f"多进程配置: 使用{self.n_processes}个进程" if self.use_multiprocessing else "使用单进程", 
                   "INFO", "feature_engineer")
        
        # 预加载所有数据
        self._preload_all_data()
    
    def _preload_all_data(self):
        """预加载股票数据和指数数据"""
        log_message(f"预加载数据，要求最近{self.recent_days}个交易日...", "INFO", "feature_engineer")
        
        # 1. 加载指数数据
        log_message("开始加载指数数据...", "INFO", "feature_engineer")
        self._load_index_data()
        
        # 2. 多进程加载股票数据
        log_message("开始多进程加载股票数据...", "INFO", "feature_engineer")
        self._multiprocess_load_stock_data()
        
        # 3. 确定所有股票和指数共有的日期
        self._determine_common_dates()
    
    def _load_index_data(self):
        """加载指数数据"""
        index_loaded = 0
        
        if not os.path.exists(self.index_data_dir):
            log_message(f"警告：指数数据目录不存在 {self.index_data_dir}", "WARNING", "feature_engineer")
            log_message("请确保指数数据文件存放在data/input/index_k_data/目录下", "WARNING", "feature_engineer")
        else:
            for index_pinyin, index_name in self.CORE_INDICES.items():
                file_path = os.path.join(self.index_data_dir, f"{index_pinyin}.csv")
                try:
                    if os.path.exists(file_path):
                        index_df = pd.read_csv(file_path)
                        # 基本清洗和处理
                        for col in ['open', 'high', 'low', 'close', 'volume', 'pctChg']:
                            if col in index_df.columns:
                                index_df[col] = pd.to_numeric(index_df[col], errors='coerce')
                        if 'date' in index_df.columns:
                            index_df['date'] = index_df['date'].astype(str)
                            index_df = index_df.sort_values('date').reset_index(drop=True)
                            
                            # 计算指数特征
                            self._calculate_index_features_in_place(index_df)
                            
                            self.index_data_cache[index_pinyin] = index_df
                            index_loaded += 1
                            log_message(f"已加载: {index_name} ({index_pinyin}.csv) - 包含增强特征", 
                                       "INFO", "feature_engineer")
                    else:
                        log_message(f"警告：指数文件不存在 {file_path}", "WARNING", "feature_engineer")
                except Exception as e:
                    log_message(f"加载指数 {index_name} 失败: {str(e)}", "ERROR", "feature_engineer")
                    continue
        
        log_message(f"指数数据加载完成: {index_loaded} 个指数（含增强特征）", "INFO", "feature_engineer")
    
    def _calculate_index_features_in_place(self, index_df):
        """为指数数据计算新增的18个特征"""
        try:
            # 1. 动量特征（新增3个）
            index_df['INDEX_RETURN_5'] = index_df['close'].pct_change(5) * 100
            index_df['INDEX_RETURN_10'] = index_df['close'].pct_change(10) * 100
            index_df['INDEX_RETURN_20'] = index_df['close'].pct_change(20) * 100
            
            # 2. 波动特征（新增1个）
            index_df['INDEX_VOLATILITY_20'] = index_df['close'].rolling(window=20).std() / index_df['close'].rolling(window=20).mean() * 100
            
            # 3. 成交量特征（新增1个）
            if 'volume' in index_df.columns:
                index_df['INDEX_VOLUME_MA20'] = index_df['volume'].rolling(window=20).mean()
                index_df['INDEX_VOLUME_RATIO'] = index_df['volume'] / (index_df['INDEX_VOLUME_MA20'] + 1e-8)
            
            # 4. 趋势特征（新增2个）
            index_df['INDEX_MA5'] = index_df['close'].rolling(window=5).mean()
            index_df['INDEX_MA20'] = index_df['close'].rolling(window=20).mean()
            index_df['INDEX_GOLDEN_CROSS'] = ((index_df['INDEX_MA5'] > index_df['INDEX_MA20']) & 
                                             (index_df['INDEX_MA5'].shift(1) <= index_df['INDEX_MA20'].shift(1))).astype(int)
            
            index_df['INDEX_ABOVE_MA20'] = (index_df['close'] > index_df['INDEX_MA20']).astype(int)
            index_df['INDEX_TREND_STRENGTH'] = index_df['INDEX_ABOVE_MA20'].rolling(window=20).mean()
            
            # 5. 突破特征（新增2个）
            index_df['INDEX_HIGH_20'] = index_df['high'].rolling(window=20).max().shift(1)
            index_df['INDEX_LOW_20'] = index_df['low'].rolling(window=20).min().shift(1)
            index_df['INDEX_BREAK_HIGH_20'] = (index_df['close'] > index_df['INDEX_HIGH_20']).astype(int)
            index_df['INDEX_BREAK_LOW_20'] = (index_df['close'] < index_df['INDEX_LOW_20']).astype(int)
            
        except Exception as e:
            log_message(f"计算指数特征失败: {str(e)}", "ERROR", "feature_engineer")
    
    def _multiprocess_load_stock_data(self):
        """多进程加载股票数据"""
        stock_codes = get_stock_codes(self.data_dir)
        
        if not stock_codes:
            log_message("警告：未找到任何股票代码", "WARNING", "feature_engineer")
            return
        
        log_message(f"开始并行处理 {len(stock_codes)} 支股票...", "INFO", "feature_engineer")
        
        if self.use_multiprocessing and self.n_processes > 1:
            try:
                # 准备任务列表
                tasks = []
                for stock_code in stock_codes:
                    file_path = os.path.join(self.data_dir, f"{stock_code}.csv")
                    tasks.append((file_path, self.recent_days))
                
                with multiprocessing.Pool(processes=self.n_processes) as pool:
                    try:
                        from tqdm import tqdm
                        results = []
                        batch_size = config.MULTIPROCESS_BATCH_SIZE
                        for i in range(0, len(tasks), batch_size):
                            batch_tasks = tasks[i:i+batch_size]
                            batch_results = list(tqdm(
                                pool.imap_unordered(load_and_preprocess_stock_data_wrapper, batch_tasks),
                                total=len(batch_tasks),
                                desc=f"处理股票批次 {i//batch_size + 1}/{(len(tasks)+batch_size-1)//batch_size}"
                            ))
                            results.extend(batch_results)
                    except ImportError:
                        # 如果没有tqdm，使用普通方式
                        results = pool.map(load_and_preprocess_stock_data_wrapper, tasks)
                
                stock_loaded = 0
                for stock_code, stock_df in results:
                    if stock_df is not None and len(stock_df) >= self.recent_days:
                        self.stock_data_cache[stock_code] = stock_df
                        stock_loaded += 1
                
                log_message(f"股票数据加载完成: {stock_loaded} 支股票（多进程模式）", "INFO", "feature_engineer")
                
            except Exception as e:
                log_message(f"多进程加载失败，回退到单进程: {str(e)}", "ERROR", "feature_engineer")
                self._single_process_load_stock_data(stock_codes)
        else:
            self._single_process_load_stock_data(stock_codes)
    
    def _single_process_load_stock_data(self, stock_codes):
        """单进程加载股票数据"""
        stock_loaded = 0
        
        for stock_code in stock_codes:
            file_path = os.path.join(self.data_dir, f"{stock_code}.csv")
            stock_df = load_and_preprocess_stock_data(file_path, self.recent_days)
            if stock_df is not None and len(stock_df) >= self.recent_days:
                self.stock_data_cache[stock_code] = stock_df
                stock_loaded += 1
        
        log_message(f"股票数据加载完成: {stock_loaded} 支股票（单进程模式）", "INFO", "feature_engineer")
    
    def _determine_common_dates(self):
        """确定所有股票和指数共有的交易日"""
        all_dates_sets = []
        
        for df in self.stock_data_cache.values():
            if 'date' in df.columns:
                all_dates_sets.append(set(df['date'].tolist()))
        
        for df in self.index_data_cache.values():
            if 'date' in df.columns:
                all_dates_sets.append(set(df['date'].tolist()))
        
        if not all_dates_sets:
            self.common_dates = []
            return
        
        common_dates_set = set.intersection(*all_dates_sets)
        self.common_dates = sorted(common_dates_set)
        
        if len(self.common_dates) >= self.recent_days:
            self.common_dates = self.common_dates[-self.recent_days:]
        
        log_message(f"确定共同日期: {len(self.common_dates)} 个交易日", "INFO", "feature_engineer")
        if self.common_dates:
            log_message(f"日期范围: {self.common_dates[0]} 至 {self.common_dates[-1]}", "INFO", "feature_engineer")
    
    def precompute_market_features(self, target_dates):
        """
        预计算指定日期的市场特征（使用并行计算）
        """
        log_message(f"预计算 {len(target_dates)} 个交易日的市场特征...", "INFO", "feature_engineer")
        start_time = time.time()
        
        # 筛选需要计算的日期
        tasks_to_compute = [date_str for date_str in target_dates 
                           if date_str not in self.market_features_cache]
        
        if not tasks_to_compute:
            log_message("所有日期的市场特征已缓存，无需重新计算", "INFO", "feature_engineer")
            return
        
        log_message(f"需要计算 {len(tasks_to_compute)} 个日期的市场特征", "INFO", "feature_engineer")
        
        # 使用并行计算
        if len(tasks_to_compute) > 50 and self.use_multiprocessing:
            try:
                # 计算最优批处理大小
                batch_size = calculate_optimal_batch_size(len(tasks_to_compute), self.n_processes)
                
                # 使用并行计算模块
                parallel_results = precompute_market_features_parallel(
                    stock_data_cache=self.stock_data_cache,
                    index_data_cache=self.index_data_cache,
                    common_dates=self.common_dates,
                    core_indices=self.CORE_INDICES,
                    index_feature_map=self.INDEX_FEATURE_MAP,
                    target_dates=tasks_to_compute,
                    n_workers=self.n_processes,
                    batch_size=batch_size
                )
                
                # 合并结果
                self.market_features_cache.update(parallel_results)
                
                elapsed_time = time.time() - start_time
                log_message(f"市场特征并行预计算完成，总用时: {elapsed_time:.1f}秒", 
                          "INFO", "feature_engineer")
                
            except Exception as e:
                log_message(f"并行计算失败，回退到串行计算: {str(e)}", "ERROR", "feature_engineer")
                import traceback
                traceback.print_exc()
                # 回退到串行计算
                self._fallback_serial_precompute(tasks_to_compute, start_time)
        else:
            # 少量日期或禁用多进程，使用串行计算
            self._fallback_serial_precompute(tasks_to_compute, start_time)
    
    def _fallback_serial_precompute(self, tasks_to_compute, start_time=None):
        """
        回退到串行计算
        """
        if start_time is None:
            start_time = time.time()
        
        log_message(f"使用串行计算 {len(tasks_to_compute)} 个日期的市场特征", 
                   "INFO", "feature_engineer")
        
        for i, date_str in enumerate(tasks_to_compute, 1):
            self.market_features_cache[date_str] = self._calculate_all_market_features(date_str)
            
            # 进度显示
            if i % max(1, len(tasks_to_compute) // 10) == 0 or i % 100 == 0:
                elapsed = time.time() - start_time
                log_message(f"进度: {i}/{len(tasks_to_compute)} ({i/len(tasks_to_compute):.1%}) - "
                          f"已用时: {elapsed:.1f}秒", "INFO", "feature_engineer")
        
        elapsed_time = time.time() - start_time
        log_message(f"市场特征计算完成，总用时: {elapsed_time:.1f}秒", 
                   "INFO", "feature_engineer")
    
    def _calculate_all_market_features(self, target_date_str):
        """
        计算指定日期综合市场特征（串行版本，保留用于兼容性）
        包含原有的12个市场特征 + 新增的12个市场特征 = 24个市场特征
        """
        if target_date_str not in self.common_dates:
            return self._get_default_market_features()
        
        features = {}
        
        # 1. 市场广度指标（原有的6个）
        breadth_features = self._calculate_market_breadth(target_date_str)
        features.update(breadth_features)
        
        # 2. 市场强度指标（原有的4个）
        strength_features = self._calculate_market_strength(target_date_str)
        features.update(strength_features)
        
        # 3. 多指数指标（原有的约8个）
        index_features = self._calculate_index_features(target_date_str)
        features.update(index_features)
        
        # 4. 新增的12个市场特征
        enhanced_market_features = self._calculate_enhanced_market_features(target_date_str)
        features.update(enhanced_market_features)
        
        return features
    
    def _calculate_market_breadth(self, date_str):
        """计算市场广度特征（原有的6个）"""
        # 调用静态版本，保持代码简洁
        from market_feature_parallel import calculate_market_breadth_static
        return calculate_market_breadth_static(self.stock_data_cache, date_str)
    
    def _calculate_market_strength(self, date_str):
        """计算市场强度特征（原有的4个）"""
        # 调用静态版本，保持代码简洁
        from market_feature_parallel import calculate_market_strength_static
        return calculate_market_strength_static(self.stock_data_cache, date_str)
    
    def _calculate_index_features(self, date_str):
        """计算多维度指数特征"""
        # 调用静态版本，保持代码简洁
        from market_feature_parallel import calculate_index_features_static
        return calculate_index_features_static(
            self.index_data_cache, 
            date_str, 
            self.CORE_INDICES, 
            self.INDEX_FEATURE_MAP
        )
    
    def _calculate_enhanced_market_features(self, date_str):
        """计算新增的12个市场特征"""
        # 调用静态版本，保持代码简洁
        from market_feature_parallel import calculate_enhanced_market_features_static
        return calculate_enhanced_market_features_static(self.stock_data_cache, date_str)
    
    def _get_default_market_features(self):
        """获取默认市场特征"""
        # 调用静态版本，保持代码简洁
        from market_feature_parallel import get_default_market_features_static
        return get_default_market_features_static(self.CORE_INDICES, self.INDEX_FEATURE_MAP)
    
    def calculate_market_features_for_date(self, target_date_str):
        """计算指定日期综合市场特征（带缓存）"""
        if target_date_str in self.market_features_cache:
            return self.market_features_cache[target_date_str]
        
        features = self._calculate_all_market_features(target_date_str)
        self.market_features_cache[target_date_str] = features
        return features

    def get_stock_data(self, stock_code):
        """获取股票数据"""
        return self.stock_data_cache.get(stock_code)
    
    def get_all_stock_codes(self):
        """获取所有股票代码"""
        return list(self.stock_data_cache.keys())

# ============================================================================
# 特征提取器（保持不变）
# ============================================================================

class EnhancedFeatureExtractor:
    """
    增强版特征提取器
    现在提取约93个特征 + 财务指标特征
    """
    
    def __init__(self, lookback_days=60, market_calculator=None, market_features_dict=None):
        self.lookback_days = lookback_days
        self.market_calculator = market_calculator
        self.market_features_dict = market_features_dict  # 预计算的市场特征字典
    
    def extract_features_wrapper(self, args):
        """包装函数，用于多进程调用extract_features"""
        df, target_idx, stock_code, date_str, market_features = args
        features = self.extract_features(df, target_idx, stock_code, date_str, market_features)
        return stock_code, target_idx, date_str, features
    
    def extract_features(self, df, target_idx, stock_code, date_str=None, market_features=None):
        """
        从股票数据中提取完整的特征集
        
        特征类别：
        1. 量价特征
        2. 动量特征
        3. 波动率特征
        4. 价格位置特征
        5. 成交量特征
        6. 技术指标
        7. 突破特征
        8. 价格形态
        9. 股票类型特征
        10. 市场特征
        11. 指数特征
        12. 财务指标特征
        """
        if df is None or target_idx < self.lookback_days or target_idx >= len(df):
            return None
        
        features = {}
        
        # ===== 1. 量价特征 =====
        price_volume_features = [
            'turn', 'pctChg', 'volume_ratio_5', 'volume_ratio_20',
            'CLOSE_POSITION'
        ]
        for f in price_volume_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = val if pd.notna(val) else 0
        
        # ===== 2. 动量特征 =====
        momentum_features = [
            'RETURN_1', 'RETURN_3', 'RETURN_5', 'RETURN_10', 'RETURN_20',
            'RSI_14', 'MACD_DIF', 'MACD_DEA', 'MACD_HIST',
            'MOMENTUM_5', 'MOMENTUM_10', 'MOMENTUM_20',
            'PRICE_CHANGE_RATE_5', 'PRICE_CHANGE_RATE_10'
        ]
        for f in momentum_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = val if pd.notna(val) else 0
        
        # ===== 3. 波动率特征 =====
        volatility_features = [
            'ATR_14', 'BOLL_POSITION', 'AMPLITUDE',
            'VOLATILITY_5', 'VOLATILITY_10', 'VOLATILITY_20',
            'HIGH_LOW_RATIO', 'VOLATILITY_RATIO'
        ]
        for f in volatility_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = val if pd.notna(val) else 0
        
        # ===== 4. 价格位置特征 =====
        price_position_features = [
            'PRICE_MA5_RATIO', 'PRICE_MA20_RATIO', 'PRICE_MA60_RATIO',
            'PRICE_MA10_RATIO', 'PRICE_MA30_RATIO', 'PRICE_MA120_RATIO',
            'WEEK52_POSITION', 'PRICE_MA_DISTANCE'
        ]
        for f in price_position_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = val if pd.notna(val) else 0
        
        # ===== 5. 成交量特征 =====
        if 'TURN_RATIO' in df.columns:
            val = df.iloc[target_idx]['TURN_RATIO']
            features['TURN_RATIO'] = val if pd.notna(val) else 0
        
        new_volume_features = [
            'VOLUME_CHANGE_RATE', 'OBV', 'ADL', 'VWAP'
        ]
        for f in new_volume_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = val if pd.notna(val) else 0
        
        # ===== 6. 技术指标 =====
        new_technical_features = [
            'WILLIAMS_R', 'BIAS_5', 'BIAS_20', 'ROC_5', 'ROC_10'
        ]
        for f in new_technical_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = val if pd.notna(val) else 0
        
        # ===== 7. 突破特征 =====
        breakout_features = [
            'IS_BREAK_HIGH_20', 'IS_BREAK_HIGH_60',
            'IS_BREAK_LOW_20', 'IS_BREAK_LOW_60', 'NEAR_HIGH_20'
        ]
        for f in breakout_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = int(val) if pd.notna(val) else 0
        
        # ===== 8. 价格形态 =====
        new_pattern_features = ['GAP_UP', 'GAP_DOWN']
        for f in new_pattern_features:
            if f in df.columns:
                val = df.iloc[target_idx][f]
                features[f] = int(val) if pd.notna(val) else 0
        
        # ===== 9. 历史涨停特征 =====
        start_idx = max(0, target_idx - 20)
        limit_up_count = 0
        for i in range(start_idx, target_idx):
            if 'pctChg' in df.columns:
                pctchg = df.iloc[i]['pctChg']
                if pd.notna(pctchg) and is_limit_up(pctchg, stock_code):
                    limit_up_count += 1
        features['recent_20d_limit_up'] = limit_up_count
        
        # ===== 10. 股票类型特征 =====
        stock_type = get_stock_type(stock_code)
        features['is_gem'] = 1 if stock_type == 'gem' else 0
        features['is_star'] = 1 if stock_type == 'star' else 0
        features['is_main'] = 1 if stock_type == 'main' else 0
        
        # ===== 11. 财务指标特征 =====
        financial_cols = config.FINANCIAL_COLS
        for financial_col in financial_cols:
            if financial_col in df.columns:
                # 原始财务指标
                features[f'{financial_col}_RAW'] = df.iloc[target_idx][financial_col] if pd.notna(df.iloc[target_idx][financial_col]) else 0
                
                # 财务指标变化率
                for window in [5, 10, 20, 60]:
                    col_name = f'{financial_col}_CHANGE_{window}'
                    if col_name in df.columns:
                        features[col_name] = df.iloc[target_idx][col_name] if pd.notna(df.iloc[target_idx][col_name]) else 0
                
                # 财务指标移动平均
                for window in config.FINANCIAL_WINDOWS:
                    col_name = f'{financial_col}_MA{window}'
                    if col_name in df.columns:
                        features[col_name] = df.iloc[target_idx][col_name] if pd.notna(df.iloc[target_idx][col_name]) else 0
                
                # 财务指标与价格比率
                col_name = f'{financial_col}_PRICE_RATIO'
                if col_name in df.columns:
                    features[col_name] = df.iloc[target_idx][col_name] if pd.notna(df.iloc[target_idx][col_name]) else 0
                
                # 财务指标分位数
                col_name = f'{financial_col}_PERCENTILE_60'
                if col_name in df.columns:
                    features[col_name] = df.iloc[target_idx][col_name] if pd.notna(df.iloc[target_idx][col_name]) else 0
                
                # 财务指标波动率
                for window in [20, 60]:
                    col_name = f'{financial_col}_VOLATILITY_{window}'
                    if col_name in df.columns:
                        features[col_name] = df.iloc[target_idx][col_name] if pd.notna(df.iloc[target_idx][col_name]) else 0
                
                # 财务指标异常检测（Z-score）
                col_name = f'{financial_col}_ZSCORE'
                if col_name in df.columns:
                    features[col_name] = df.iloc[target_idx][col_name] if pd.notna(df.iloc[target_idx][col_name]) else 0
        
        # 复合财务指标
        if 'PE_PB_RATIO' in df.columns:
            features['PE_PB_RATIO'] = df.iloc[target_idx]['PE_PB_RATIO'] if pd.notna(df.iloc[target_idx]['PE_PB_RATIO']) else 0
        
        if 'PS_PCF_RATIO' in df.columns:
            features['PS_PCF_RATIO'] = df.iloc[target_idx]['PS_PCF_RATIO'] if pd.notna(df.iloc[target_idx]['PS_PCF_RATIO']) else 0
        
        # ===== 12. 市场特征和指数特征 =====
        # 优先使用传入的市场特征，其次使用预计算的市场特征字典，最后使用市场特征计算器
        if market_features is not None:
            features.update(market_features)
        elif self.market_features_dict and date_str and date_str in self.market_features_dict:
            features.update(self.market_features_dict[date_str])
        elif self.market_calculator and date_str:
            market_features = self.market_calculator.calculate_market_features_for_date(date_str)
            features.update(market_features)
        
        return features

# ============================================================================
# 特征工程主函数
# ============================================================================

def extract_features_for_all_stocks(data_dir=None, recent_days=720, lookback_days=60, 
                                    use_multiprocessing=True, n_processes=None):
    """
    为所有股票提取特征数据
    
    参数：
        data_dir: 数据目录
        recent_days: 使用最近多少个交易日的数据
        lookback_days: 特征回溯天数
        use_multiprocessing: 是否使用多进程
        n_processes: 进程数
    
    返回：
        特征字典，包含：
            - stock_data_cache: 股票数据缓存
            - market_features_cache: 市场特征缓存
            - common_dates: 共同日期列表
            - feature_extractor: 特征提取器实例
    """
    if data_dir is None:
        data_dir = config.DATA_DIR
    
    log_message("开始提取所有股票的特征数据...", "INFO", "feature_engineer")
    start_time = time.time()
    
    # 1. 创建市场特征计算器
    market_calculator = EnhancedMarketFeatureCalculator(
        data_dir, recent_days, 
        use_multiprocessing=use_multiprocessing,
        n_processes=n_processes
    )
    
    # 2. 获取所有共同日期
    common_dates = market_calculator.common_dates
    
    if not common_dates:
        log_message("错误：没有找到共同日期", "ERROR", "feature_engineer")
        return None
    
    # 3. 预计算所有日期的市场特征（现在使用并行计算）
    market_calculator.precompute_market_features(common_dates)
    
    # 4. 创建特征提取器
    feature_extractor = EnhancedFeatureExtractor(
        lookback_days, 
        market_calculator, 
        market_calculator.market_features_cache
    )
    
    # 5. 构建特征数据字典
    features_dict = {
        'stock_data_cache': market_calculator.stock_data_cache,
        'market_features_cache': market_calculator.market_features_cache,
        'common_dates': common_dates,
        'feature_extractor': feature_extractor,
        'extraction_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'data_dir': data_dir,
            'recent_days': recent_days,
            'lookback_days': lookback_days,
            'use_multiprocessing': use_multiprocessing,
            'n_processes': n_processes
        }
    }
    
    total_time = time.time() - start_time
    log_message(f"特征数据提取完成，总用时: {total_time:.1f}秒", "INFO", "feature_engineer")
    log_message(f"股票数量: {len(market_calculator.stock_data_cache)}", "INFO", "feature_engineer")
    log_message(f"日期数量: {len(common_dates)}", "INFO", "feature_engineer")
    
    return features_dict

def prepare_training_features(features_dict, target_dates):
    """
    准备训练特征数据（针对特定日期）
    
    参数：
        features_dict: 特征数据字典
        target_dates: 目标日期列表
    
    返回：
        (X, y, sample_info, feature_names)
    """
    if not features_dict:
        log_message("错误：特征数据字典为空", "ERROR", "feature_engineer")
        return None, None, None, None
    
    stock_data_cache = features_dict['stock_data_cache']
    market_features_cache = features_dict['market_features_cache']
    feature_extractor = features_dict['feature_extractor']
    
    all_samples = []
    all_labels = []
    sample_info = []
    
    log_message(f"准备训练特征数据，目标日期数量: {len(target_dates)}", "INFO", "feature_engineer")
    
    for date_str in target_dates:
        # 获取该日期的市场特征
        market_features = market_features_cache.get(date_str, {})
        
        # 遍历所有股票，提取特征
        for stock_code, df in stock_data_cache.items():
            # 查找该日期在数据中的索引
            if 'date' not in df.columns:
                continue
            
            date_mask = df['date'] == date_str
            if not date_mask.any():
                continue
            
            target_idx = date_mask[date_mask].index[0]
            
            # 检查是否有足够的历史数据
            if target_idx < feature_extractor.lookback_days:
                continue
            
            # 提取特征
            features = feature_extractor.extract_features(
                df, target_idx, stock_code, date_str, market_features
            )
            
            if features:
                all_samples.append(features)
                
                # 样本信息（标签将在场景模块中确定）
                sample_info.append({
                    'stock_code': stock_code,
                    'date': date_str,
                    'target_idx': target_idx,
                    'features': features
                })
    
    # 转换为DataFrame
    if not all_samples:
        log_message("错误：没有提取到任何样本", "ERROR", "feature_engineer")
        return None, None, None, None
    
    X = pd.DataFrame(all_samples)
    feature_names = list(X.columns)
    
    # 填充缺失值
    X = X.fillna(0)
    
    log_message(f"训练特征准备完成，样本数量: {len(X)}，特征数量: {len(feature_names)}", 
               "INFO", "feature_engineer")
    
    return X, None, sample_info, feature_names

def prepare_prediction_features(features_dict, target_date):
    """
    准备预测特征数据（针对特定日期）
    
    参数：
        features_dict: 特征数据字典
        target_date: 目标日期
    
    返回：
        (X, stock_codes, feature_names)
    """
    if not features_dict:
        log_message("错误：特征数据字典为空", "ERROR", "feature_engineer")
        return None, None, None
    
    stock_data_cache = features_dict['stock_data_cache']
    market_features_cache = features_dict['market_features_cache']
    feature_extractor = features_dict['feature_extractor']
    
    prediction_samples = []
    prediction_stocks = []
    
    log_message(f"准备预测特征数据，目标日期: {target_date}", "INFO", "feature_engineer")
    
    # 获取该日期的市场特征
    market_features = market_features_cache.get(target_date, {})
    
    # 遍历所有股票，提取特征
    for stock_code, df in stock_data_cache.items():
        # 查找该日期在数据中的索引
        if 'date' not in df.columns:
            continue
        
        date_mask = df['date'] == target_date
        if not date_mask.any():
            continue
        
        target_idx = date_mask[date_mask].index[0]
        
        # 检查是否有足够的历史数据
        if target_idx < feature_extractor.lookback_days:
            continue
        
        # 提取特征
        features = feature_extractor.extract_features(
            df, target_idx, stock_code, target_date, market_features
        )
        
        if features:
            prediction_samples.append(features)
            prediction_stocks.append(stock_code)
    
    # 转换为DataFrame
    if not prediction_samples:
        log_message(f"警告：没有提取到任何预测样本", "WARNING", "feature_engineer")
        return pd.DataFrame(), [], []
    
    X_pred = pd.DataFrame(prediction_samples)
    feature_names = list(X_pred.columns)
    
    # 填充缺失值
    X_pred = X_pred.fillna(0)
    
    log_message(f"预测特征准备完成，样本数量: {len(X_pred)}，股票数量: {len(prediction_stocks)}", 
               "INFO", "feature_engineer")
    
    return X_pred, prediction_stocks, feature_names
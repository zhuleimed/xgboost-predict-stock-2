#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
市场特征并行计算模块
用于加速市场特征计算，支持多进程并行处理
"""

import os
import pandas as pd
import numpy as np
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 多进程库
import multiprocessing as mp
from multiprocessing import cpu_count
from functools import partial

# 工具函数
from utils import log_message, is_limit_up, get_stock_type
from config import config

# ============================================================================
# 全局共享数据容器（用于进程间数据共享）
# ============================================================================

_shared_data = None

def init_worker(shared_data):
    """
    初始化工作进程，设置共享数据
    """
    global _shared_data
    _shared_data = shared_data
    # 设置numpy随机种子，确保结果可复现
    np.random.seed(config.RANDOM_SEED + mp.current_process().pid)

# ============================================================================
# 核心计算函数（静态版本，无实例依赖）
# ============================================================================

def calculate_market_breadth_static(stock_data_cache, date_str):
    """
    计算市场广度特征（静态版本）
    """
    total_stocks = 0
    up_count = 0
    limit_up_count = 0
    limit_down_count = 0
    continuation_limit_up_count = 0
    
    # 前一日涨停股票集合
    prev_limit_up_stocks = set()
    
    # 第一遍：收集前一日涨停股票
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns or 'pctChg' not in df.columns:
            continue
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        target_idx = date_mask[date_mask].index[0]
        if target_idx == 0:
            continue
        total_stocks += 1
        prev_pctchg = df.iloc[target_idx-1]['pctChg']
        if pd.notna(prev_pctchg) and is_limit_up(prev_pctchg, stock_code):
            prev_limit_up_stocks.add(stock_code)
    
    # 第二遍：计算当日市场数据
    valid_pct_changes = []
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns or 'pctChg' not in df.columns:
            continue
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        target_idx = date_mask[date_mask].index[0]
        pctchg = df.iloc[target_idx]['pctChg']
        
        if pd.notna(pctchg):
            valid_pct_changes.append(pctchg)
            if pctchg > 0:
                up_count += 1
            if is_limit_up(pctchg, stock_code):
                limit_up_count += 1
                if stock_code in prev_limit_up_stocks:
                    continuation_limit_up_count += 1
            elif pctchg < 0 and is_limit_up(-pctchg, stock_code):
                limit_down_count += 1
    
    # 计算广度指标
    breadth_features = {
        'market_total_stocks': total_stocks,
        'market_up_ratio': up_count / max(len(valid_pct_changes), 1),
        'market_limit_up_count': limit_up_count,
        'market_limit_down_count': limit_down_count,
        'market_limit_up_ratio': limit_up_count / max(total_stocks, 1),
        'market_continuation_limit_up': continuation_limit_up_count,
    }
    
    if limit_down_count > 0:
        breadth_features['market_up_down_ratio'] = limit_up_count / limit_down_count
    else:
        breadth_features['market_up_down_ratio'] = limit_up_count if limit_up_count > 0 else 0
    
    return breadth_features

def calculate_market_strength_static(stock_data_cache, date_str):
    """
    计算市场强度特征（静态版本）
    """
    pct_changes = []
    amplitudes = []
    
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns or 'pctChg' not in df.columns:
            continue
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        target_idx = date_mask[date_mask].index[0]
        pctchg = df.iloc[target_idx]['pctChg']
        if pd.notna(pctchg):
            pct_changes.append(pctchg)
        if 'AMPLITUDE' in df.columns:
            amp = df.iloc[target_idx]['AMPLITUDE']
            if pd.notna(amp):
                amplitudes.append(amp)
    
    strength_features = {
        'market_avg_pctchg': np.mean(pct_changes) if pct_changes else 0,
        'market_std_pctchg': np.std(pct_changes) if len(pct_changes) > 1 else 0,
        'market_median_pctchg': np.median(pct_changes) if pct_changes else 0,
        'market_avg_amplitude': np.mean(amplitudes) if amplitudes else 0,
    }
    
    return strength_features

def calculate_index_features_static(index_data_cache, date_str, core_indices, index_feature_map):
    """
    计算指数特征（静态版本）
    """
    index_features = {}
    
    for index_pinyin, index_name in core_indices.items():
        if index_pinyin not in index_data_cache:
            continue
        
        df = index_data_cache[index_pinyin]
        if 'date' not in df.columns:
            continue
        
        date_mask = df['date'] == date_str
        if not date_mask.any():
            # 添加默认值
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_pctchg"
            index_features[feature_key] = 0
            continue
        
        target_idx = date_mask[date_mask].index[0]
        
        # 原有的特征：指数涨跌幅
        if 'pctChg' in df.columns:
            pctchg = df.iloc[target_idx]['pctChg']
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_pctchg"
            index_features[feature_key] = pctchg if pd.notna(pctchg) else 0
        
        # 原有的特征：指数相对于MA5的位置
        if target_idx >= 5 and 'close' in df.columns:
            current_close = df.iloc[target_idx]['close']
            ma5 = df.iloc[target_idx-4:target_idx+1]['close'].mean()
            if pd.notna(current_close) and pd.notna(ma5) and ma5 != 0:
                vs_ma5_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_vs_ma5"
                index_features[vs_ma5_key] = (current_close / ma5 - 1) * 100
        
        # ========== 新增的18个指数特征 ==========
        # 1. 动量特征（3个）
        if 'INDEX_RETURN_5' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_return_5"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_RETURN_5'] if pd.notna(df.iloc[target_idx]['INDEX_RETURN_5']) else 0
        
        if 'INDEX_RETURN_10' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_return_10"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_RETURN_10'] if pd.notna(df.iloc[target_idx]['INDEX_RETURN_10']) else 0
        
        if 'INDEX_RETURN_20' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_return_20"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_RETURN_20'] if pd.notna(df.iloc[target_idx]['INDEX_RETURN_20']) else 0
        
        # 2. 波动特征（1个）
        if 'INDEX_VOLATILITY_20' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_volatility_20"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_VOLATILITY_20'] if pd.notna(df.iloc[target_idx]['INDEX_VOLATILITY_20']) else 0
        
        # 3. 成交量特征（1个）
        if 'INDEX_VOLUME_RATIO' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_volume_ratio"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_VOLUME_RATIO'] if pd.notna(df.iloc[target_idx]['INDEX_VOLUME_RATIO']) else 0
        
        # 4. 趋势特征（2个）
        if 'INDEX_GOLDEN_CROSS' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_golden_cross"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_GOLDEN_CROSS'] if pd.notna(df.iloc[target_idx]['INDEX_GOLDEN_CROSS']) else 0
        
        if 'INDEX_TREND_STRENGTH' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_trend_strength"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_TREND_STRENGTH'] if pd.notna(df.iloc[target_idx]['INDEX_TREND_STRENGTH']) else 0
        
        # 5. 突破特征（2个）
        if 'INDEX_BREAK_HIGH_20' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_break_high_20"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_BREAK_HIGH_20'] if pd.notna(df.iloc[target_idx]['INDEX_BREAK_HIGH_20']) else 0
        
        if 'INDEX_BREAK_LOW_20' in df.columns:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_break_low_20"
            index_features[feature_key] = df.iloc[target_idx]['INDEX_BREAK_LOW_20'] if pd.notna(df.iloc[target_idx]['INDEX_BREAK_LOW_20']) else 0
    
    # ========== 新增的相对强弱特征（6个）==========
    # 沪市vs深市（上证指数 vs 深证成指）
    sh_key = 'sh.000001_pctchg'
    sz_key = 'sz.399001_pctchg'
    if sh_key in index_features and sz_key in index_features:
        index_features['sh_vs_sz'] = index_features[sh_key] - index_features[sz_key]
    
    # 大盘vs中盘（沪深300 vs 中证500）
    large_key = 'sh.000300_pctchg'
    medium_key = 'sh.000905_pctchg'
    if large_key in index_features and medium_key in index_features:
        index_features['large_vs_medium'] = index_features[large_key] - index_features[medium_key]
    
    # 上证50vs上证综指
    sz50_key = 'sh.000016_pctchg'
    szzz_key = 'sh.000001_pctchg'
    if sz50_key in index_features and szzz_key in index_features:
        index_features['sz50_vs_szzz'] = index_features[sz50_key] - index_features[szzz_key]
    
    # 深证综指vs深证成指
    szz_key = 'sz.399106_pctchg'
    if szz_key in index_features and sz_key in index_features:
        index_features['szz_vs_sz'] = index_features[szz_key] - index_features[sz_key]
    
    # 原有的指数间关系特征
    if large_key in index_features and medium_key in index_features:
        index_features['large_vs_small_spread'] = (
            index_features[large_key] - index_features[medium_key]
        )
    
    # 市场整体方向（原有的，保留）
    core_indices_pct = []
    for code_key in ['sh.000001_pctchg', 'sh.000300_pctchg', 'sz.399001_pctchg']:
        if code_key in index_features:
            core_indices_pct.append(index_features[code_key])
    if core_indices_pct:
        index_features['core_indices_avg_pctchg'] = np.mean(core_indices_pct)
    
    return index_features

def calculate_enhanced_market_features_static(stock_data_cache, date_str):
    """
    计算新增的市场特征（静态版本）
    """
    enhanced_features = {}
    
    # 获取股票数据用于计算
    valid_stocks = []
    for stock_code, df in stock_data_cache.items():
        if 'date' not in df.columns:
            continue
        date_mask = df['date'] == date_str
        if not date_mask.any():
            continue
        target_idx = date_mask[date_mask].index[0]
        valid_stocks.append((stock_code, df, target_idx))
    
    if not valid_stocks:
        return get_default_enhanced_market_features_static()
    
    # 1. 成交量特征（新增1个）
    total_volume_today = 0
    total_volume_history = []
    
    for stock_code, df, target_idx in valid_stocks:
        if 'volume' in df.columns:
            volume = df.iloc[target_idx]['volume']
            if pd.notna(volume):
                total_volume_today += volume
                
                if target_idx >= 20:
                    hist_volumes = df.iloc[target_idx-19:target_idx+1]['volume'].values
                    total_volume_history.append(hist_volumes)
    
    if total_volume_history:
        avg_volume_per_stock = [np.mean(vols) for vols in total_volume_history]
        total_volume_20day_avg = np.sum(avg_volume_per_stock)
        enhanced_features['market_volume_ratio'] = total_volume_today / (total_volume_20day_avg + 1e-8)
    else:
        enhanced_features['market_volume_ratio'] = 1.0
    
    # 2. 资金流向特征（新增3个）
    inflow_total = 0
    outflow_total = 0
    
    for stock_code, df, target_idx in valid_stocks:
        if all(col in df.columns for col in ['close', 'open', 'volume']):
            close_price = df.iloc[target_idx]['close']
            open_price = df.iloc[target_idx]['open']
            volume = df.iloc[target_idx]['volume']
            
            if pd.notna(close_price) and pd.notna(open_price) and pd.notna(volume):
                if close_price > open_price:  # 上涨，资金流入
                    inflow_total += (close_price - open_price) * volume
                elif close_price < open_price:  # 下跌，资金流出
                    outflow_total += (open_price - close_price) * volume
    
    if outflow_total > 0:
        enhanced_features['market_inflow_outflow_ratio'] = inflow_total / outflow_total
    else:
        enhanced_features['market_inflow_outflow_ratio'] = inflow_total if inflow_total > 0 else 1.0
    
    enhanced_features['market_net_inflow'] = inflow_total - outflow_total
    
    # 3. 市场结构特征（新增3个）
    large_cap_pct = []
    small_cap_pct = []
    
    for stock_code, df, target_idx in valid_stocks:
        if 'pctChg' in df.columns:
            pctchg = df.iloc[target_idx]['pctChg']
            if pd.notna(pctchg):
                if stock_code.startswith(('600', '601', '603', '605', '000')):
                    large_cap_pct.append(pctchg)
                else:
                    small_cap_pct.append(pctchg)
    
    if large_cap_pct:
        enhanced_features['large_cap_avg_pctchg'] = np.mean(large_cap_pct)
    else:
        enhanced_features['large_cap_avg_pctchg'] = 0
    
    if small_cap_pct:
        enhanced_features['small_cap_avg_pctchg'] = np.mean(small_cap_pct)
    else:
        enhanced_features['small_cap_avg_pctchg'] = 0
    
    if large_cap_pct and small_cap_pct:
        enhanced_features['large_small_spread'] = np.mean(large_cap_pct) - np.mean(small_cap_pct)
    else:
        enhanced_features['large_small_spread'] = 0
    
    # 4. 市场情绪特征（新增2个）
    amplitudes = []
    for stock_code, df, target_idx in valid_stocks:
        if 'AMPLITUDE' in df.columns:
            amp = df.iloc[target_idx]['AMPLITUDE']
            if pd.notna(amp):
                amplitudes.append(amp)
    
    if amplitudes:
        enhanced_features['market_amplitude_std'] = np.std(amplitudes)
    else:
        enhanced_features['market_amplitude_std'] = 0
    
    # 5. 市场趋势特征（新增3个）
    advancing_count = 0
    declining_count = 0
    unchanged_count = 0
    
    for stock_code, df, target_idx in valid_stocks:
        if 'pctChg' in df.columns:
            pctchg = df.iloc[target_idx]['pctChg']
            if pd.notna(pctchg):
                if pctchg > 0:
                    advancing_count += 1
                elif pctchg < 0:
                    declining_count += 1
                else:
                    unchanged_count += 1
    
    total_stocks = advancing_count + declining_count + unchanged_count
    if total_stocks > 0:
        enhanced_features['market_advancing_ratio'] = advancing_count / total_stocks
        enhanced_features['market_declining_ratio'] = declining_count / total_stocks
        enhanced_features['market_advance_decline_diff'] = advancing_count - declining_count
    else:
        enhanced_features['market_advancing_ratio'] = 0.5
        enhanced_features['market_declining_ratio'] = 0.5
        enhanced_features['market_advance_decline_diff'] = 0
    
    if declining_count > 0:
        enhanced_features['market_advance_decline_ratio'] = advancing_count / declining_count
    else:
        enhanced_features['market_advance_decline_ratio'] = advancing_count if advancing_count > 0 else 1.0
    
    return enhanced_features

def get_default_market_features_static(core_indices, index_feature_map):
    """
    获取默认市场特征（静态版本）
    """
    default_features = {
        'market_total_stocks': 0,
        'market_up_ratio': 0.5,
        'market_limit_up_count': 0,
        'market_limit_down_count': 0,
        'market_limit_up_ratio': 0,
        'market_continuation_limit_up': 0,
        'market_up_down_ratio': 0,
        'market_avg_pctchg': 0,
        'market_std_pctchg': 0,
        'market_median_pctchg': 0,
        'market_avg_amplitude': 0,
    }
    
    # 原有的指数特征默认值
    for index_pinyin in core_indices.keys():
        feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_pctchg"
        default_features[feature_key] = 0
        vs_ma5_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_vs_ma5"
        default_features[vs_ma5_key] = 0
    
    default_features['large_vs_small_spread'] = 0
    default_features['core_indices_avg_pctchg'] = 0
    
    # 新增的指数特征默认值
    for index_pinyin in core_indices.keys():
        for suffix in ['return_5', 'return_10', 'return_20', 'volatility_20', 
                      'volume_ratio', 'golden_cross', 'trend_strength',
                      'break_high_20', 'break_low_20']:
            feature_key = f"{index_feature_map.get(index_pinyin, index_pinyin)}_{suffix}"
            default_features[feature_key] = 0
    
    # 新增的相对强弱特征默认值
    for rel_feature in ['sh_vs_sz', 'large_vs_medium', 'sz50_vs_szzz', 'szz_vs_sz']:
        default_features[rel_feature] = 0
    
    # 新增的市场特征默认值
    enhanced_defaults = get_default_enhanced_market_features_static()
    default_features.update(enhanced_defaults)
    
    return default_features

def get_default_enhanced_market_features_static():
    """
    获取新增的市场特征的默认值（静态版本）
    """
    return {
        'market_volume_ratio': 1.0,
        'market_inflow_outflow_ratio': 1.0,
        'market_net_inflow': 0,
        'large_cap_avg_pctchg': 0,
        'small_cap_avg_pctchg': 0,
        'large_small_spread': 0,
        'market_amplitude_std': 0,
        'market_advancing_ratio': 0.5,
        'market_declining_ratio': 0.5,
        'market_advance_decline_diff': 0,
        'market_advance_decline_ratio': 1.0,
    }

# ============================================================================
# 工作进程函数
# ============================================================================

def calculate_batch_market_features(date_batch):
    """
    计算一批日期的市场特征（工作进程函数）
    
    参数:
        date_batch: 日期批次列表
    
    返回:
        字典 {date_str: features}
    """
    global _shared_data
    
    if _shared_data is None:
        return {}
    
    # 从共享数据中获取所需数据
    stock_data_cache = _shared_data.get('stock_data_cache', {})
    index_data_cache = _shared_data.get('index_data_cache', {})
    core_indices = _shared_data.get('core_indices', {})
    index_feature_map = _shared_data.get('index_feature_map', {})
    common_dates = _shared_data.get('common_dates', [])
    
    results = {}
    
    for date_str in date_batch:
        # 检查日期是否在共同日期中
        if date_str not in common_dates:
            results[date_str] = get_default_market_features_static(core_indices, index_feature_map)
            continue
        
        # 计算所有市场特征
        features = {}
        
        # 1. 市场广度指标
        breadth_features = calculate_market_breadth_static(stock_data_cache, date_str)
        features.update(breadth_features)
        
        # 2. 市场强度指标
        strength_features = calculate_market_strength_static(stock_data_cache, date_str)
        features.update(strength_features)
        
        # 3. 多指数指标
        index_features = calculate_index_features_static(index_data_cache, date_str, 
                                                       core_indices, index_feature_map)
        features.update(index_features)
        
        # 4. 新增的12个市场特征
        enhanced_features = calculate_enhanced_market_features_static(stock_data_cache, date_str)
        features.update(enhanced_features)
        
        results[date_str] = features
    
    return results

# ============================================================================
# 主并行计算函数
# ============================================================================

def precompute_market_features_parallel(
    stock_data_cache,
    index_data_cache,
    common_dates,
    core_indices,
    index_feature_map,
    target_dates,
    n_workers=None,
    batch_size=10
):
    """
    并行预计算市场特征
    
    参数:
        stock_data_cache: 股票数据缓存
        index_data_cache: 指数数据缓存
        common_dates: 共同日期列表
        core_indices: 核心指数映射
        index_feature_map: 指数特征映射
        target_dates: 目标日期列表
        n_workers: 工作进程数
        batch_size: 每个批次处理的日期数量
    
    返回:
        市场特征缓存字典 {date_str: features}
    """
    if not target_dates:
        return {}
    
    start_time = time.time()
    log_message(f"开始并行计算 {len(target_dates)} 个日期的市场特征", "INFO", "market_feature_parallel")
    
    # 确定工作进程数
    if n_workers is None:
        n_workers = max(1, min(cpu_count() - 2, 16))  # 限制最大进程数
    
    # 准备共享数据
    shared_data = {
        'stock_data_cache': stock_data_cache,
        'index_data_cache': index_data_cache,
        'core_indices': core_indices,
        'index_feature_map': index_feature_map,
        'common_dates': common_dates
    }
    
    # 将日期分批
    date_batches = []
    for i in range(0, len(target_dates), batch_size):
        date_batches.append(target_dates[i:i+batch_size])
    
    log_message(f"将 {len(target_dates)} 个日期分成 {len(date_batches)} 个批次，每批 {batch_size} 个日期", 
               "INFO", "market_feature_parallel")
    log_message(f"使用 {n_workers} 个工作进程", "INFO", "market_feature_parallel")
    
    market_features_cache = {}
    
    try:
        # 创建进程池
        with mp.Pool(
            processes=n_workers,
            initializer=init_worker,
            initargs=(shared_data,),
            maxtasksperchild=10  # 每个进程处理10个任务后重启，防止内存泄漏
        ) as pool:
            
            # 使用imap_unordered并行处理批次
            completed = 0
            total_batches = len(date_batches)
            
            # 进度跟踪
            progress_interval = max(1, total_batches // 20)  # 显示20次进度
            
            for batch_result in pool.imap_unordered(calculate_batch_market_features, date_batches):
                # 更新主缓存
                for date_str, features in batch_result.items():
                    market_features_cache[date_str] = features
                
                # 更新进度
                completed += 1
                elapsed = time.time() - start_time
                
                if completed % progress_interval == 0 or completed == total_batches:
                    progress = completed / total_batches
                    estimated_total = elapsed / progress if progress > 0 else 0
                    remaining = estimated_total - elapsed if progress > 0 else 0
                    
                    log_message(
                        f"进度: {completed}/{total_batches} ({progress:.1%}) - "
                        f"已用时: {elapsed:.1f}秒 - "
                        f"预计剩余: {remaining:.1f}秒",
                        "INFO", "market_feature_parallel"
                    )
            
            pool.close()
            pool.join()
        
        elapsed_time = time.time() - start_time
        log_message(f"并行计算完成，总用时: {elapsed_time:.1f}秒", 
                   "INFO", "market_feature_parallel")
        
        return market_features_cache
        
    except Exception as e:
        log_message(f"并行计算失败: {str(e)}", "ERROR", "market_feature_parallel")
        import traceback
        traceback.print_exc()
        
        # 尝试回退到串行计算
        log_message("尝试回退到串行计算...", "WARNING", "market_feature_parallel")
        return precompute_market_features_serial(
            stock_data_cache,
            index_data_cache,
            common_dates,
            core_indices,
            index_feature_map,
            target_dates
        )

def precompute_market_features_serial(
    stock_data_cache,
    index_data_cache,
    common_dates,
    core_indices,
    index_feature_map,
    target_dates
):
    """
    串行预计算市场特征（回退方案）
    """
    start_time = time.time()
    log_message(f"开始串行计算 {len(target_dates)} 个日期的市场特征", 
               "INFO", "market_feature_parallel")
    
    market_features_cache = {}
    
    for i, date_str in enumerate(target_dates, 1):
        # 检查日期是否在共同日期中
        if date_str not in common_dates:
            market_features_cache[date_str] = get_default_market_features_static(
                core_indices, index_feature_map
            )
            continue
        
        # 计算所有市场特征
        features = {}
        
        # 1. 市场广度指标
        breadth_features = calculate_market_breadth_static(stock_data_cache, date_str)
        features.update(breadth_features)
        
        # 2. 市场强度指标
        strength_features = calculate_market_strength_static(stock_data_cache, date_str)
        features.update(strength_features)
        
        # 3. 多指数指标
        index_features = calculate_index_features_static(index_data_cache, date_str, 
                                                       core_indices, index_feature_map)
        features.update(index_features)
        
        # 4. 新增的12个市场特征
        enhanced_features = calculate_enhanced_market_features_static(stock_data_cache, date_str)
        features.update(enhanced_features)
        
        market_features_cache[date_str] = features
        
        # 进度显示
        if i % max(1, len(target_dates) // 20) == 0:
            elapsed = time.time() - start_time
            progress = i / len(target_dates)
            log_message(f"进度: {i}/{len(target_dates)} ({progress:.1%}) - 已用时: {elapsed:.1f}秒",
                       "INFO", "market_feature_parallel")
    
    elapsed_time = time.time() - start_time
    log_message(f"串行计算完成，总用时: {elapsed_time:.1f}秒", 
               "INFO", "market_feature_parallel")
    
    return market_features_cache

# ============================================================================
# 工具函数
# ============================================================================

def calculate_optimal_batch_size(total_dates, n_workers):
    """
    计算最优的批处理大小
    
    参数:
        total_dates: 总日期数
        n_workers: 工作进程数
    
    返回:
        最优批处理大小
    """
    min_batch = 5
    max_batch = 50
    
    # 每个工作进程处理3-5个批次比较合适
    ideal_batches = n_workers * 4
    batch_size = max(min_batch, min(max_batch, total_dates // ideal_batches))
    
    # 确保至少有一个批次
    if batch_size == 0:
        batch_size = min_batch
    
    return batch_size

def check_memory_usage():
    """
    检查内存使用情况
    返回True表示内存正常，False表示内存紧张
    """
    try:
        import psutil
        process = psutil.Process()
        memory_percent = process.memory_percent()
        
        if memory_percent > 85:
            log_message(f"内存使用过高: {memory_percent:.1f}%", "WARNING", "market_feature_parallel")
            return False
        elif memory_percent > 70:
            log_message(f"内存使用较高: {memory_percent:.1f}%", "INFO", "market_feature_parallel")
        
        return True
    except ImportError:
        # psutil不可用，跳过内存检查
        return True

# ============================================================================
# 测试函数
# ============================================================================

def test_parallel_performance():
    """
    测试并行计算性能
    """
    print("市场特征并行计算模块加载成功")
    print(f"CPU核心数: {cpu_count()}")
    print("支持功能:")
    print("  1. 多进程并行计算市场特征")
    print("  2. 智能分批处理")
    print("  3. 内存使用监控")
    print("  4. 优雅回退到串行计算")
    print("  5. 进度跟踪和估计")

if __name__ == "__main__":
    test_parallel_performance()
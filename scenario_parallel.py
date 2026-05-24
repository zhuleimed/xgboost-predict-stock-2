#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用场景样本并行查找模块
不包含具体场景逻辑，通过回调函数实现通用性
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

def init_scenario_worker(shared_data):
    """
    初始化场景样本查找工作进程，设置共享数据
    
    参数:
        shared_data: 共享数据字典
    """
    global _shared_data
    _shared_data = shared_data
    # 设置numpy随机种子，确保结果可复现
    np.random.seed(config.RANDOM_SEED + mp.current_process().pid)

# ============================================================================
# 工作进程函数（修正版本）
# ============================================================================

def process_single_stock_scenario(stock_info):
    """
    处理单支股票的样本查找（工作进程函数）
    
    参数:
        stock_info: 股票信息字典，包含:
            - stock_code: 股票代码
            - check_func: 场景条件检查函数
            - scenario_params: 场景参数
            - max_samples_per_stock: 每支股票最大样本数
            - lookback_days: 回溯天数
    
    返回:
        该股票找到的样本列表
    """
    global _shared_data
    
    if _shared_data is None:
        return []
    
    # 从共享数据中获取所需数据
    stock_data_cache = _shared_data.get('stock_data_cache', {})
    date_range = _shared_data.get('date_range', (None, None))
    
    # 修正点：确保stock_info是字典而不是列表
    if isinstance(stock_info, list):
        # 如果传入的是列表，取第一个元素
        if len(stock_info) > 0 and isinstance(stock_info[0], dict):
            stock_info = stock_info[0]
        else:
            return []
    
    # 提取参数
    stock_code = stock_info.get('stock_code')
    check_func = stock_info.get('check_func')  # 场景条件检查函数
    scenario_params = stock_info.get('scenario_params', {})
    max_samples_per_stock = stock_info.get('max_samples_per_stock', 100)
    lookback_days = stock_info.get('lookback_days', 60)
    
    if not stock_code or stock_code not in stock_data_cache:
        return []
    
    df = stock_data_cache[stock_code]
    samples = []
    
    # 检查数据是否足够
    if len(df) < lookback_days + 2:
        return []
    
    # 准备日期范围
    start_date, end_date = (None, None)
    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
    
    # 遍历数据，查找符合条件的日期
    stock_sample_count = 0
    total_dates = len(df) - 1  # 减1是因为要留取下一日数据
    
    for i in range(lookback_days, total_dates):
        # 检查样本数限制
        if stock_sample_count >= max_samples_per_stock:
            break
        
        # 检查日期范围
        if start_date and end_date:
            date_str = str(df.iloc[i]['date'])
            if date_str < start_date or date_str > end_date:
                continue
        
        # 使用传入的检查函数判断是否满足条件
        try:
            result = check_func(df, i, stock_code, scenario_params)
            if result is not None:
                # result应该是一个字典，包含: {'date', 'target_idx', 'label'}
                samples.append({
                    'stock_code': stock_code,
                    'date': result.get('date', str(df.iloc[i]['date'])),
                    'target_idx': result.get('target_idx', i),
                    'label': result.get('label', 0)
                })
                stock_sample_count += 1
        except Exception as e:
            # 记录错误但不中断其他处理
            continue
    
    return samples

def process_batch_scenario(batch_info):
    """
    处理一批股票的样本查找（修正版本）
    
    参数:
        batch_info: 批次信息字典，包含:
            - stock_tasks: 股票任务列表
            - batch_id: 批次ID
    
    返回:
        该批次所有股票找到的样本列表
    """
    batch_samples = []
    
    if isinstance(batch_info, dict) and 'stock_tasks' in batch_info:
        stock_tasks = batch_info['stock_tasks']
    elif isinstance(batch_info, list):
        # 如果直接传入列表，假定是股票任务列表
        stock_tasks = batch_info
    else:
        return []
    
    for stock_info in stock_tasks:
        single_stock_samples = process_single_stock_scenario(stock_info)
        batch_samples.extend(single_stock_samples)
    
    return batch_samples

# ============================================================================
# 主并行查找函数（修正版本）
# ============================================================================

def find_scenario_samples_parallel_generic(
    stock_data_cache,
    check_func,  # 场景条件检查函数
    scenario_params={},
    date_range=None,
    n_workers=None,
    batch_size=5,
    lookback_days=60,
    max_samples_per_stock=100
):
    """
    通用并行查找场景样本
    
    参数:
        stock_data_cache: 股票数据缓存
        check_func: 场景条件检查函数，签名: func(df, idx, stock_code, params) -> dict or None
        scenario_params: 场景参数字典
        date_range: 日期范围元组 (start_date, end_date) 或 None
        n_workers: 工作进程数
        batch_size: 每个批次处理的股票数量
        lookback_days: 回溯天数
        max_samples_per_stock: 每支股票最大样本数
    
    返回:
        样本列表，每个样本为(stock_code, date_str, target_idx, label)
    """
    if not stock_data_cache:
        return []
    
    start_time = time.time()
    log_message(f"开始并行查找场景样本，股票数量: {len(stock_data_cache)}", 
               "INFO", "scenario_parallel")
    
    # 确定工作进程数
    if n_workers is None:
        n_workers = max(1, min(cpu_count() - 2, 8))  # 限制最大进程数，留出一些CPU资源
    
    # 准备共享数据
    shared_data = {
        'stock_data_cache': stock_data_cache,
        'date_range': date_range
    }
    
    # 准备股票任务列表
    stock_codes = list(stock_data_cache.keys())
    stock_tasks = []
    
    for stock_code in stock_codes:
        task = {
            'stock_code': stock_code,
            'check_func': check_func,  # 传递函数本身
            'scenario_params': scenario_params,
            'lookback_days': lookback_days,
            'max_samples_per_stock': max_samples_per_stock
        }
        stock_tasks.append(task)
    
    # 将股票任务分成批次
    task_batches = []
    for i in range(0, len(stock_tasks), batch_size):
        batch_tasks = stock_tasks[i:i+batch_size]
        batch_info = {
            'stock_tasks': batch_tasks,
            'batch_id': i // batch_size
        }
        task_batches.append(batch_info)
    
    log_message(f"将 {len(stock_codes)} 支股票分成 {len(task_batches)} 个批次，每批 {batch_size} 支股票", 
               "INFO", "scenario_parallel")
    log_message(f"使用 {n_workers} 个工作进程", "INFO", "scenario_parallel")
    
    all_samples = []
    
    try:
        # 创建进程池
        with mp.Pool(
            processes=n_workers,
            initializer=init_scenario_worker,
            initargs=(shared_data,),
            maxtasksperchild=5  # 每个进程处理5个任务后重启，防止内存泄漏
        ) as pool:
            
            # 使用imap_unordered并行处理批次
            completed = 0
            total_batches = len(task_batches)
            
            # 进度跟踪
            progress_interval = max(1, total_batches // 10)  # 显示10次进度
            
            # 修正点：使用starmap或map，而不是imap_unordered
            for batch_result in pool.map(process_batch_scenario, task_batches):
                # batch_result是批次中所有股票的样本列表
                for sample in batch_result:
                    # 转换为元组格式以兼容原有代码
                    all_samples.append((
                        sample.get('stock_code'),
                        sample.get('date'),
                        sample.get('target_idx'),
                        sample.get('label', 0)
                    ))
                
                # 更新进度
                completed += 1
                elapsed = time.time() - start_time
                
                if completed % progress_interval == 0 or completed == total_batches:
                    progress = completed / total_batches
                    estimated_total = elapsed / progress if progress > 0 else 0
                    remaining = estimated_total - elapsed if progress > 0 else 0
                    
                    log_message(
                        f"进度: {completed}/{total_batches} ({progress:.1%}) - "
                        f"已找到样本: {len(all_samples)} - "
                        f"已用时: {elapsed:.1f}秒 - "
                        f"预计剩余: {remaining:.1f}秒",
                        "INFO", "scenario_parallel"
                    )
            
            pool.close()
            pool.join()
        
        elapsed_time = time.time() - start_time
        log_message(f"并行查找完成，总用时: {elapsed_time:.1f}秒，找到样本数: {len(all_samples)}", 
                   "INFO", "scenario_parallel")
        
        return all_samples
        
    except Exception as e:
        log_message(f"并行查找失败: {str(e)}", "ERROR", "scenario_parallel")
        import traceback
        traceback.print_exc()
        
        # 回退到串行查找
        log_message("尝试回退到串行查找...", "WARNING", "scenario_parallel")
        return find_scenario_samples_serial_generic(
            stock_data_cache,
            check_func,
            scenario_params,
            date_range,
            lookback_days,
            max_samples_per_stock
        )

def find_scenario_samples_serial_generic(
    stock_data_cache,
    check_func,
    scenario_params={},
    date_range=None,
    lookback_days=60,
    max_samples_per_stock=100
):
    """
    通用串行查找场景样本（回退方案）
    """
    start_time = time.time()
    log_message(f"开始串行查找场景样本", "INFO", "scenario_parallel")
    
    all_samples = []
    
    # 准备日期范围
    start_date, end_date = (None, None)
    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
    
    processed_stocks = 0
    total_stocks = len(stock_data_cache)
    
    for stock_code, df in stock_data_cache.items():
        processed_stocks += 1
        
        # 检查数据是否足够
        if len(df) < lookback_days + 2:
            continue
        
        stock_sample_count = 0
        total_dates = len(df) - 1  # 减1是因为要留取下一日数据
        
        for i in range(lookback_days, total_dates):
            # 检查样本数限制
            if stock_sample_count >= max_samples_per_stock:
                break
            
            # 检查日期范围
            if start_date and end_date:
                date_str = str(df.iloc[i]['date'])
                if date_str < start_date or date_str > end_date:
                    continue
            
            # 使用传入的检查函数判断是否满足条件
            try:
                result = check_func(df, i, stock_code, scenario_params)
                if result is not None:
                    all_samples.append((
                        stock_code,
                        result.get('date', str(df.iloc[i]['date'])),
                        result.get('target_idx', i),
                        result.get('label', 0)
                    ))
                    stock_sample_count += 1
            except Exception as e:
                continue
        
        # 进度显示
        if processed_stocks % 100 == 0 or processed_stocks == total_stocks:
            log_message(f"串行查找进度: {processed_stocks}/{total_stocks} 支股票，已找到样本: {len(all_samples)}", 
                       "INFO", "scenario_parallel")
    
    elapsed_time = time.time() - start_time
    log_message(f"串行查找完成，总用时: {elapsed_time:.1f}秒，找到样本数: {len(all_samples)}", 
               "INFO", "scenario_parallel")
    
    return all_samples

# ============================================================================
# 通用并行查找器类（修正版本）
# ============================================================================

class GenericScenarioSampleFinder:
    """
    通用场景样本查找器（支持并行）
    """
    
    def __init__(self, use_multiprocessing=True, n_workers=None, batch_size=5):
        """
        初始化样本查找器
        
        参数:
            use_multiprocessing: 是否使用多进程
            n_workers: 工作进程数
            batch_size: 每批处理的股票数量
        """
        self.use_multiprocessing = use_multiprocessing
        
        if n_workers is None:
            self.n_workers = max(1, min(cpu_count() - 2, 24))
        else:
            self.n_workers = max(1, min(n_workers, cpu_count()))
        
        self.batch_size = batch_size
        
        log_message(f"通用场景样本查找器初始化: 使用{self.n_workers}个进程" if self.use_multiprocessing else "使用单进程", 
                   "INFO", "scenario_parallel")
    
    def find_samples(self, 
                     stock_data_cache, 
                     check_func,  # 关键：传入检查函数
                     scenario_params={}, 
                     date_range=None,
                     lookback_days=60,
                     max_samples_per_stock=100):
        """
        查找场景样本
        
        参数:
            stock_data_cache: 股票数据缓存
            check_func: 场景条件检查函数
            scenario_params: 场景参数
            date_range: 日期范围
            lookback_days: 回溯天数
            max_samples_per_stock: 每支股票最大样本数
        
        返回:
            样本列表
        """
        if self.use_multiprocessing and len(stock_data_cache) > 100:
            # 股票数量较多时使用并行
            return find_scenario_samples_parallel_generic(
                stock_data_cache=stock_data_cache,
                check_func=check_func,
                scenario_params=scenario_params,
                date_range=date_range,
                n_workers=self.n_workers,
                batch_size=self.batch_size,
                lookback_days=lookback_days,
                max_samples_per_stock=max_samples_per_stock
            )
        else:
            # 股票数量较少或禁用多进程时使用串行
            return find_scenario_samples_serial_generic(
                stock_data_cache=stock_data_cache,
                check_func=check_func,
                scenario_params=scenario_params,
                date_range=date_range,
                lookback_days=lookback_days,
                max_samples_per_stock=max_samples_per_stock
            )

# ============================================================================
# 优化批次大小计算
# ============================================================================

def calculate_optimal_scenario_batch_size(total_stocks, n_workers):
    """
    计算场景样本查找的最优批次大小
    
    参数:
        total_stocks: 总股票数
        n_workers: 工作进程数
    
    返回:
        最优批次大小
    """
    min_batch = 3
    max_batch = 15
    
    # 每个工作进程处理2-4个批次比较合适
    ideal_batches = n_workers * 3
    batch_size = max(min_batch, min(max_batch, total_stocks // ideal_batches))
    
    # 确保至少有一个批次
    if batch_size == 0:
        batch_size = min_batch
    
    return batch_size

# ============================================================================
# 测试函数
# ============================================================================

def test_parallel_scenario_finder():
    """
    测试通用并行场景样本查找器
    """
    print("通用场景样本并行查找模块加载成功")
    print(f"CPU核心数: {cpu_count()}")
    print("支持功能:")
    print("  1. 多进程并行查找任何场景的样本")
    print("  2. 通过回调函数支持任意场景条件")
    print("  3. 智能分批处理股票")
    print("  4. 进度跟踪和估计")
    print("  5. 优雅回退到串行查找")
    print("  6. 完全通用，无需为每个场景修改本模块")

if __name__ == "__main__":
    test_parallel_scenario_finder()
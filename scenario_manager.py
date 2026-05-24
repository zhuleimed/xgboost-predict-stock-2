#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
场景管理器
负责加载和管理所有场景，协调场景的样本收集和特征提取
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from utils import log_message, load_module, is_limit_up, get_stock_type
from config import config
from feature_engineer import EnhancedFeatureExtractor

# ============================================================================
# 场景基类
# ============================================================================

class BaseScenario:
    """
    场景基类，所有具体场景都应继承此类
    """
    
    def __init__(self, scenario_id, scenario_name, description):
        """
        初始化场景
        
        参数：
            scenario_id: 场景ID
            scenario_name: 场景名称
            description: 场景描述
        """
        self.scenario_id = scenario_id
        self.scenario_name = scenario_name
        self.description = description
        
        # 场景参数（子类可重写）
        self.lookback_days = config.FEATURE_LOOKBACK
        self.max_samples_per_stock = config.MAX_TRAINING_SAMPLES_PER_STOCK
        self.test_size = config.TEST_SIZE
        
        log_message(f"初始化场景: {scenario_name} ({scenario_id})", "INFO", "scenario_manager")
    
    def find_samples(self, stock_data_cache, market_features_cache, date_range=None):
        """
        查找符合场景条件的样本
        这是抽象方法，子类必须实现
        
        参数：
            stock_data_cache: 股票数据缓存
            market_features_cache: 市场特征缓存
            date_range: 日期范围限制（可选）
        
        返回：
            样本列表，每个样本为(stock_code, date_str, df, target_idx, label)
        """
        raise NotImplementedError("子类必须实现find_samples方法")
    
    def prepare_training_data(self, features_dict, date_range=None):
        """
        准备训练数据
        
        参数：
            features_dict: 特征数据字典
            date_range: 日期范围限制（可选）
        
        返回：
            X_train, y_train, X_test, y_test, feature_names, train_sample_info, test_sample_info
        """
        log_message(f"场景[{self.scenario_name}]准备训练数据...", "INFO", "scenario_manager")
        
        if not features_dict:
            log_message("错误：特征数据字典为空", "ERROR", "scenario_manager")
            return None, None, None, None, [], [], []
        
        # 1. 查找符合场景条件的样本
        stock_data_cache = features_dict.get('stock_data_cache', {})
        market_features_cache = features_dict.get('market_features_cache', {})
        
        samples = self.find_samples(stock_data_cache, market_features_cache, date_range)
        
        if not samples:
            log_message(f"场景[{self.scenario_name}]没有找到符合条件的样本", "WARNING", "scenario_manager")
            return pd.DataFrame(), pd.Series(), pd.DataFrame(), pd.Series(), [], [], []
        
        log_message(f"场景[{self.scenario_name}]找到 {len(samples)} 个样本", "INFO", "scenario_manager")
        
        # 2. 提取特征
        feature_extractor = features_dict.get('feature_extractor')
        if not feature_extractor:
            log_message("错误：特征提取器为空", "ERROR", "scenario_manager")
            return None, None, None, None, [], [], []
        
        all_samples = []
        all_labels = []
        all_dates = []
        sample_info = []
        
        for stock_code, date_str, df, target_idx, label in samples:
            try:
                # 获取市场特征
                market_features = market_features_cache.get(date_str, {})
                
                # 提取特征
                features = feature_extractor.extract_features(
                    df, target_idx, stock_code, date_str, market_features
                )
                
                if features:
                    all_samples.append(features)
                    all_labels.append(label)
                    all_dates.append(date_str)
                    
                    sample_info.append({
                        'stock_code': stock_code,
                        'date': date_str,
                        'label': label,
                        'target_idx': target_idx,
                        'scenario_id': self.scenario_id
                    })
            except Exception as e:
                log_message(f"提取特征失败 {stock_code}@{date_str}: {str(e)}", "ERROR", "scenario_manager")
                continue
        
        if not all_samples:
            log_message(f"场景[{self.scenario_name}]没有成功提取到任何特征", "WARNING", "scenario_manager")
            return pd.DataFrame(), pd.Series(), pd.DataFrame(), pd.Series(), [], [], []
        
        # 3. 转换为DataFrame
        X = pd.DataFrame(all_samples)
        y = pd.Series(all_labels)
        
        # 处理缺失值
        X = X.fillna(0)
        
        # 4. 按时间顺序划分训练集和测试集
        # 按日期排序
        sorted_indices = np.argsort(all_dates)
        X_sorted = X.iloc[sorted_indices].reset_index(drop=True)
        y_sorted = y.iloc[sorted_indices].reset_index(drop=True)
        sample_info_sorted = [sample_info[i] for i in sorted_indices]
        dates_sorted = [all_dates[i] for i in sorted_indices]
        
        # 按时间顺序划分
        split_index = int(len(X_sorted) * (1 - self.test_size))
        
        X_train = X_sorted.iloc[:split_index].copy()
        X_test = X_sorted.iloc[split_index:].copy()
        y_train = y_sorted.iloc[:split_index].copy()
        y_test = y_sorted.iloc[split_index:].copy()
        train_sample_info = sample_info_sorted[:split_index]
        test_sample_info = sample_info_sorted[split_index:]
        train_dates = dates_sorted[:split_index]
        test_dates = dates_sorted[split_index:]
        
        feature_names = list(X.columns)
        
        log_message(f"场景[{self.scenario_name}]数据划分完成", "INFO", "scenario_manager")
        log_message(f"  训练集: {X_train.shape}，时间范围: {min(train_dates)} 到 {max(train_dates)}", "INFO", "scenario_manager")
        log_message(f"  测试集: {X_test.shape}，时间范围: {min(test_dates)} 到 {max(test_dates)}", "INFO", "scenario_manager")
        log_message(f"  标签分布 - 训练集: 正样本={sum(y_train)}，负样本={len(y_train)-sum(y_train)}", "INFO", "scenario_manager")
        log_message(f"  标签分布 - 测试集: 正样本={sum(y_test)}，负样本={len(y_test)-sum(y_test)}", "INFO", "scenario_manager")
        
        return X_train, y_train, X_test, y_test, feature_names, train_sample_info, test_sample_info
    
    def prepare_prediction_data(self, features_dict, target_date):
        """
        准备预测数据（针对当天）
        
        参数：
            features_dict: 特征数据字典
            target_date: 目标日期
        
        返回：
            X_pred, prediction_stocks
        """
        log_message(f"场景[{self.scenario_name}]准备预测数据，目标日期: {target_date}", "INFO", "scenario_manager")
        
        if not features_dict:
            log_message("错误：特征数据字典为空", "ERROR", "scenario_manager")
            return pd.DataFrame(), []
        
        # 1. 获取特征数据
        stock_data_cache = features_dict.get('stock_data_cache', {})
        market_features_cache = features_dict.get('market_features_cache', {})
        feature_extractor = features_dict.get('feature_extractor')
        
        if not feature_extractor:
            log_message("错误：特征提取器为空", "ERROR", "scenario_manager")
            return pd.DataFrame(), []
        
        # 2. 查找符合场景条件的股票
        prediction_samples = []
        prediction_stocks = []
        
        for stock_code, df in stock_data_cache.items():
            # 检查是否有目标日期的数据
            if 'date' not in df.columns:
                continue
            
            date_mask = df['date'] == target_date
            if not date_mask.any():
                continue
            
            target_idx = date_mask[date_mask].index[0]
            
            # 检查是否有足够的历史数据
            if target_idx < feature_extractor.lookback_days:
                continue
            
            # 检查是否符合场景条件
            if self._check_scenario_condition(df, target_idx, stock_code):
                # 获取市场特征
                market_features = market_features_cache.get(target_date, {})
                
                # 提取特征
                features = feature_extractor.extract_features(
                    df, target_idx, stock_code, target_date, market_features
                )
                
                if features:
                    prediction_samples.append(features)
                    prediction_stocks.append(stock_code)
        
        log_message(f"场景[{self.scenario_name}]找到 {len(prediction_stocks)} 支符合条件股票", "INFO", "scenario_manager")
        
        if prediction_samples:
            X_pred = pd.DataFrame(prediction_samples)
            X_pred = X_pred.fillna(0)
            return X_pred, prediction_stocks
        else:
            return pd.DataFrame(), []
    
    def _check_scenario_condition(self, df, target_idx, stock_code):
        """
        检查股票在指定日期是否符合场景条件
        这是抽象方法，子类必须实现
        
        参数：
            df: 股票数据DataFrame
            target_idx: 目标索引
            stock_code: 股票代码
        
        返回：
            True如果符合条件，否则False
        """
        raise NotImplementedError("子类必须实现_check_scenario_condition方法")

# ============================================================================
# 场景管理器
# ============================================================================

class ScenarioManager:
    """
    场景管理器，负责加载和管理所有场景
    """
    
    def __init__(self):
        """初始化场景管理器"""
        self.scenarios = {}
        self.loaded_scenarios = {}
        
        log_message("初始化场景管理器", "INFO", "scenario_manager")
    
    # 在 scenario_manager.py 的 load_scenarios 方法中添加调试信息

    def load_scenarios(self, scenario_ids=None):
        """
        加载场景
        
        参数:
            scenario_ids: 要加载的场景ID列表，None表示加载所有可用场景
        
        返回:
            加载的场景数量
        """
        if scenario_ids is None:
            scenario_ids = config.ENABLED_SCENARIOS
        
        log_message(f"尝试加载场景: {scenario_ids}", "DEBUG", "scenario_manager")
        
        loaded_count = 0
        for scenario_id in scenario_ids:
            try:
                log_message(f"开始加载场景: {scenario_id}", "DEBUG", "scenario_manager")
                
                # 加载场景模块
                scenario_module = load_module('scenario', scenario_id)
                if scenario_module is None:
                    log_message(f"无法加载场景模块: {scenario_id}，返回None", "ERROR", "scenario_manager")
                    continue
                
                log_message(f"场景模块 {scenario_id} 加载成功，尝试创建实例", "DEBUG", "scenario_manager")
                
                # 创建场景实例
                scenario_instance = scenario_module.create_scenario()
                
                # 验证场景实例
                if not isinstance(scenario_instance, BaseScenario):
                    log_message(f"场景 {scenario_id} 不是BaseScenario的实例", "ERROR", "scenario_manager")
                    continue
                
                # 添加到管理器
                self.scenarios[scenario_id] = scenario_instance
                self.loaded_scenarios[scenario_id] = {
                    'name': scenario_instance.scenario_name,
                    'description': scenario_instance.description,
                    'instance': scenario_instance
                }
                
                log_message(f"成功加载场景: {scenario_instance.scenario_name} ({scenario_id})", 
                          "INFO", "scenario_manager")
                loaded_count += 1
                
            except AttributeError as e:
                log_message(f"场景 {scenario_id} 缺少必要属性: {str(e)}", "ERROR", "scenario_manager")
                import traceback
                traceback.print_exc()
            except Exception as e:
                log_message(f"加载场景 {scenario_id} 失败: {str(e)}", "ERROR", "scenario_manager")
                import traceback
                traceback.print_exc()
        
        log_message(f"场景加载完成，成功加载 {loaded_count} 个场景", "INFO", "scenario_manager")
        return loaded_count
    
    def get_scenario(self, scenario_id):
        """
        获取场景实例
        
        参数：
            scenario_id: 场景ID
        
        返回：
            场景实例，或None（如果不存在）
        """
        return self.scenarios.get(scenario_id)
    
    def get_all_scenarios(self):
        """
        获取所有已加载的场景
        
        返回：
            场景ID到场景信息的字典
        """
        return self.loaded_scenarios.copy()
    
    def prepare_all_training_data(self, features_dict, date_range=None):
        """
        为所有场景准备训练数据
        
        参数：
            features_dict: 特征数据字典
            date_range: 日期范围限制（可选）
        
        返回：
            字典：{scenario_id: (X_train, y_train, X_test, y_test, feature_names, train_sample_info, test_sample_info)}
        """
        if not self.scenarios:
            log_message("没有加载任何场景", "WARNING", "scenario_manager")
            return {}
        
        all_training_data = {}
        
        for scenario_id, scenario_instance in self.scenarios.items():
            log_message(f"为场景[{scenario_instance.scenario_name}]准备训练数据...", 
                      "INFO", "scenario_manager")
            
            try:
                training_data = scenario_instance.prepare_training_data(
                    features_dict, date_range
                )
                
                if training_data[0] is not None and len(training_data[0]) > 0:
                    all_training_data[scenario_id] = training_data
                    log_message(f"场景[{scenario_instance.scenario_name}]训练数据准备完成，样本数: {len(training_data[0])}", 
                              "INFO", "scenario_manager")
                else:
                    log_message(f"场景[{scenario_instance.scenario_name}]没有训练数据", 
                              "WARNING", "scenario_manager")
                    
            except Exception as e:
                log_message(f"为场景[{scenario_instance.scenario_name}]准备训练数据失败: {str(e)}", 
                          "ERROR", "scenario_manager")
                import traceback
                traceback.print_exc()
        
        log_message(f"所有场景训练数据准备完成，共 {len(all_training_data)} 个场景有数据", 
                  "INFO", "scenario_manager")
        return all_training_data
    
    def prepare_all_prediction_data(self, features_dict, target_date):
        """
        为所有场景准备预测数据
        
        参数：
            features_dict: 特征数据字典
            target_date: 目标日期
        
        返回：
            字典：{scenario_id: (X_pred, prediction_stocks)}
        """
        if not self.scenarios:
            log_message("没有加载任何场景", "WARNING", "scenario_manager")
            return {}
        
        all_prediction_data = {}
        
        for scenario_id, scenario_instance in self.scenarios.items():
            log_message(f"为场景[{scenario_instance.scenario_name}]准备预测数据...", 
                      "INFO", "scenario_manager")
            
            try:
                prediction_data = scenario_instance.prepare_prediction_data(
                    features_dict, target_date
                )
                
                if prediction_data[0] is not None and len(prediction_data[0]) > 0:
                    all_prediction_data[scenario_id] = prediction_data
                    log_message(f"场景[{scenario_instance.scenario_name}]预测数据准备完成，股票数: {len(prediction_data[1])}", 
                              "INFO", "scenario_manager")
                else:
                    log_message(f"场景[{scenario_instance.scenario_name}]没有预测数据", 
                              "INFO", "scenario_manager")
                    
            except Exception as e:
                log_message(f"为场景[{scenario_instance.scenario_name}]准备预测数据失败: {str(e)}", 
                          "ERROR", "scenario_manager")
                import traceback
                traceback.print_exc()
        
        log_message(f"所有场景预测数据准备完成，共 {len(all_prediction_data)} 个场景有数据", 
                  "INFO", "scenario_manager")
        return all_prediction_data
    
    def get_scenario_info(self):
        """
        获取场景信息
        
        返回：
            场景信息列表
        """
        info_list = []
        for scenario_id, scenario_data in self.loaded_scenarios.items():
            scenario_instance = scenario_data['instance']
            info_list.append({
                'scenario_id': scenario_id,
                'name': scenario_instance.scenario_name,
                'description': scenario_instance.description,
                'lookback_days': scenario_instance.lookback_days,
                'max_samples_per_stock': scenario_instance.max_samples_per_stock
            })
        return info_list

# ============================================================================
# 场景注册表（函数式设计）
# ============================================================================

# 场景注册表，用于动态注册场景
SCENARIO_REGISTRY = {}

def register_scenario(scenario_id, scenario_class):
    """
    注册场景
    
    参数：
        scenario_id: 场景ID
        scenario_class: 场景类
    """
    SCENARIO_REGISTRY[scenario_id] = scenario_class
    log_message(f"注册场景: {scenario_id}", "INFO", "scenario_manager")

def create_scenario_from_registry(scenario_id):
    """
    从注册表创建场景实例
    
    参数：
        scenario_id: 场景ID
    
    返回：
        场景实例，或None（如果不存在）
    """
    if scenario_id not in SCENARIO_REGISTRY:
        log_message(f"场景 {scenario_id} 未注册", "ERROR", "scenario_manager")
        return None
    
    try:
        scenario_class = SCENARIO_REGISTRY[scenario_id]
        scenario_instance = scenario_class(scenario_id)
        return scenario_instance
    except Exception as e:
        log_message(f"创建场景 {scenario_id} 实例失败: {str(e)}", "ERROR", "scenario_manager")
        return None

def get_registered_scenarios():
    """
    获取已注册的场景列表
    
    返回：
        已注册的场景ID列表
    """
    return list(SCENARIO_REGISTRY.keys())

# ============================================================================
# 辅助函数
# ============================================================================

def get_stock_price_data(df, target_idx, lookback_days):
    """
    获取股票价格数据
    
    参数：
        df: 股票数据DataFrame
        target_idx: 目标索引
        lookback_days: 回溯天数
    
    返回：
        (open_prices, high_prices, low_prices, close_prices, volumes, turns, pct_changes)
    """
    start_idx = max(0, target_idx - lookback_days + 1)
    end_idx = target_idx + 1
    
    open_prices = df.iloc[start_idx:end_idx]['open'].values if 'open' in df.columns else None
    high_prices = df.iloc[start_idx:end_idx]['high'].values if 'high' in df.columns else None
    low_prices = df.iloc[start_idx:end_idx]['low'].values if 'low' in df.columns else None
    close_prices = df.iloc[start_idx:end_idx]['close'].values if 'close' in df.columns else None
    volumes = df.iloc[start_idx:end_idx]['volume'].values if 'volume' in df.columns else None
    turns = df.iloc[start_idx:end_idx]['turn'].values if 'turn' in df.columns else None
    pct_changes = df.iloc[start_idx:end_idx]['pctChg'].values if 'pctChg' in df.columns else None
    
    return open_prices, high_prices, low_prices, close_prices, volumes, turns, pct_changes

def calculate_technical_indicators(close_prices, volumes, lookback_days=20):
    """
    计算技术指标
    
    参数：
        close_prices: 收盘价数组
        volumes: 成交量数组
        lookback_days: 回溯天数
    
    返回：
        技术指标字典
    """
    if close_prices is None or len(close_prices) < lookback_days:
        return {}
    
    indicators = {}
    
    # 计算移动平均线
    indicators['MA5'] = np.mean(close_prices[-5:]) if len(close_prices) >= 5 else 0
    indicators['MA10'] = np.mean(close_prices[-10:]) if len(close_prices) >= 10 else 0
    indicators['MA20'] = np.mean(close_prices[-20:]) if len(close_prices) >= 20 else 0
    
    # 计算成交量均值
    if volumes is not None and len(volumes) >= 5:
        indicators['VOLUME_MA5'] = np.mean(volumes[-5:])
    
    # 计算量比
    if volumes is not None and len(volumes) >= 5 and 'VOLUME_MA5' in indicators:
        indicators['VOLUME_RATIO'] = volumes[-1] / indicators['VOLUME_MA5'] if indicators['VOLUME_MA5'] > 0 else 0
    
    # 计算涨幅
    if len(close_prices) >= 2:
        indicators['RETURN_1'] = (close_prices[-1] / close_prices[-2] - 1) * 100
    
    # 计算最高价和最低价
    if len(close_prices) >= lookback_days:
        indicators['HIGH_20'] = np.max(close_prices[-lookback_days:-1])  # 不包括今天
        indicators['LOW_20'] = np.min(close_prices[-lookback_days:-1])
    
    return indicators

def check_financial_data(df, target_idx, financial_cols):
    """
    检查财务数据
    
    参数：
        df: 股票数据DataFrame
        target_idx: 目标索引
        financial_cols: 财务指标列名列表
    
    返回：
        财务指标字典
    """
    financial_data = {}
    
    for col in financial_cols:
        if col in df.columns and target_idx < len(df):
            value = df.iloc[target_idx][col]
            financial_data[col] = value if pd.notna(value) else 0
    
    return financial_data
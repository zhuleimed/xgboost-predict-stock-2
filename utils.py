#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具函数模块
包含日志、目录、日期判断等通用功能
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
import time
import traceback
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 导入配置
from config import config

def log_message(message, level="INFO", module=""):
    """
    记录日志信息到控制台和文件
    日志文件按月份分割：deep_learning_YYYYMM.log
    
    参数：
        message: 日志消息内容
        level: 日志级别（INFO, WARNING, ERROR等）
        module: 模块名称（可选）
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    module_prefix = f"[{module}] " if module else ""
    log_msg = f"[{timestamp}] [{level}] {module_prefix}{message}"
    print(log_msg)
    
    # 保存到日志文件
    try:
        logs_dir = config.LOGS_DIR
        if not os.path.exists(logs_dir):
            os.makedirs(logs_dir, exist_ok=True)
        log_file = os.path.join(logs_dir, f"deep_learning_{datetime.now().strftime('%Y%m')}.log")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + "\n")
    except Exception as e:
        print(f"保存日志失败: {str(e)}")
    
    return log_msg

def create_directory_if_not_exists(directory):
    """创建目录（如果不存在）"""
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        log_message(f"创建目录: {directory}", "INFO", "utils")
    return True

def get_stock_codes(data_dir=None):
    """
    从文件名提取股票代码列表
    过滤掉非股票文件（只保留6位数字的股票代码）
    
    返回：
        股票代码列表
    """
    if data_dir is None:
        data_dir = config.DATA_DIR
    
    codes = []
    try:
        files = os.listdir(data_dir)
        csv_files = [f for f in files if f.endswith('.csv')]
        
        for filename in csv_files:
            # 跳过指数数据目录
            if filename == 'index_k_data':
                continue
            
            stock_code = filename.replace('.csv', '')
            # 验证是否为股票代码格式（6位数字）
            if stock_code.isdigit() and len(stock_code) == 6:
                codes.append(stock_code)
        
        log_message(f"从目录中找到 {len(codes)} 支股票", "INFO", "utils")
    except Exception as e:
        log_message(f"读取数据目录失败: {str(e)}", "ERROR", "utils")
    
    return codes

def get_available_scenarios():
    """获取可用的场景列表"""
    available_scenarios = []
    
    if os.path.exists(config.SCENARIOS_DIR):
        for file in os.listdir(config.SCENARIOS_DIR):
            if file.startswith('scenario_') and file.endswith('.py') and file != '__init__.py':
                scenario_id = file.replace('.py', '')
                available_scenarios.append(scenario_id)
    
    log_message(f"可用的场景: {available_scenarios}", "INFO", "utils")
    return available_scenarios

def get_available_models():
    """获取可用的模型列表"""
    available_models = []
    
    if os.path.exists(config.MODELS_DIR):
        for file in os.listdir(config.MODELS_DIR):
            if file.endswith('_model.py') and file != '__init__.py':
                model_name = file.replace('_model.py', '')
                available_models.append(model_name)
    
    log_message(f"可用的模型: {available_models}", "INFO", "utils")
    return available_models

def load_module(module_type, module_name):
    """
    动态加载模块（场景或模型）
    
    参数：
        module_type: 模块类型 ('scenario' 或 'model')
        module_name: 模块名称
    """
    try:
        import importlib
        
        if module_type == 'scenario':
            module_dir = config.SCENARIOS_DIR
            full_name = module_name
        elif module_type == 'model':
            module_dir = config.MODELS_DIR
            full_name = f"{module_name}_model"
        else:
            log_message(f"未知的模块类型: {module_type}", "ERROR", "utils")
            return None
        
        # 添加模块目录到sys.path（如果不存在）
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        
        try:
            module = importlib.import_module(full_name)
            log_message(f"成功导入{module_type}模块: {full_name}", "INFO", "utils")
            return module
        except ImportError as e:
            # 尝试从文件直接导入
            module_file = os.path.join(module_dir, f"{full_name}.py")
            if os.path.exists(module_file):
                try:
                    spec = importlib.util.spec_from_file_location(full_name, module_file)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    log_message(f"成功从文件加载{module_type}模块: {module_file}", "INFO", "utils")
                    return module
                except Exception as e:
                    log_message(f"从文件加载模块失败: {str(e)}", "ERROR", "utils")
            else:
                log_message(f"模块文件不存在: {module_file}", "ERROR", "utils")
        
        return None
        
    except Exception as e:
        log_message(f"无法加载{module_type}模块 {module_name}: {str(e)}", "ERROR", "utils")
        log_message(f"完整错误信息: {traceback.format_exc()}", "ERROR", "utils")
        return None

def is_trading_day():
    """
    判断今天是否是交易日（准确的判断逻辑）
    通过检查股票数据文件的最后交易日来判断
    
    返回：
        True如果是交易日，否则False
    """
    log_message("【交易日校验】开始校验当前是否为交易日...", "INFO", "utils")
    
    try:
        # 获取数据目录下的股票文件列表
        stock_files = [f for f in os.listdir(config.DATA_DIR) if f.endswith('.csv')]
        if not stock_files:
            log_message("【交易日校验】数据目录下未找到任何股票CSV文件", "ERROR", "utils")
            return False
        
        # 选择第一个股票文件进行检查
        sample_stock_file = os.path.join(config.DATA_DIR, stock_files[0])
        log_message(f"【交易日校验】使用基准股票文件：{stock_files[0]}", "INFO", "utils")
        
        # 读取股票文件，获取最后交易日
        stock_df = pd.read_csv(sample_stock_file, encoding='utf-8')
        
        # 检查文件是否为空
        if stock_df.empty:
            log_message("【交易日校验】基准股票文件为空", "ERROR", "utils")
            return False
            
        # 确保有date列
        if 'date' not in stock_df.columns:
            log_message("【交易日校验】基准股票文件缺少date列", "ERROR", "utils")
            return False
            
        # 获取最后一行（最新）的交易日
        last_trading_date_str = str(stock_df['date'].iloc[-1])
        log_message(f"【交易日校验】从数据文件获取的最新交易日：{last_trading_date_str}", "INFO", "utils")
        
        # 转换日期格式
        try:
            # 尝试多种日期格式
            if '-' in last_trading_date_str:
                last_trading_date = datetime.strptime(last_trading_date_str, '%Y-%m-%d').date()
            else:
                last_trading_date = datetime.strptime(last_trading_date_str, '%Y%m%d').date()
        except Exception as e:
            log_message(f"【交易日校验】无法解析日期格式：{last_trading_date_str}，错误：{str(e)}", "ERROR", "utils")
            return False
            
        # 获取当前日期
        today_date = date.today()
        log_message(f"【交易日校验】当前系统日期：{today_date}", "INFO", "utils")
        
        # 判断逻辑
        if today_date > last_trading_date:
            log_message(f"【交易日校验】当前日期({today_date}) > 最后交易日({last_trading_date})，判定为非交易日", "INFO", "utils")
            return False
        elif today_date == last_trading_date:
            log_message(f"【交易日校验】当前日期({today_date}) = 最后交易日({last_trading_date})，判定为交易日", "INFO", "utils")
            return True
        else:  # today_date < last_trading_date
            log_message(f"【交易日校验】数据日期异常：当前日期({today_date}) < 最后交易日({last_trading_date})", "ERROR", "utils")
            return False
            
    except Exception as e:
        log_message(f"【交易日校验】校验失败：{str(e)}", "ERROR", "utils")
        return False

def is_model_expired(model_type, model_name, scenario_id=None):
    """
    检查模型是否过期（超过重新训练天数）
    
    参数：
        model_type: 模型类型
        model_name: 模型名称
        scenario_id: 场景ID（可选）
    
    返回：
        True如果模型过期，否则False
    """
    # 构建模型文件路径
    if scenario_id:
        model_filename = f"{model_name}_{scenario_id}_model.pkl"
    else:
        model_filename = f"{model_name}_model.pkl"
    
    model_path = os.path.join(config.MODEL_SAVE_DIR, model_filename)
    
    if not os.path.exists(model_path):
        log_message(f"模型文件不存在: {model_path}，需要训练", "INFO", "utils")
        return True
    
    try:
        # 计算文件年龄（天数）
        file_mtime = os.path.getmtime(model_path)
        file_age = (datetime.now() - datetime.fromtimestamp(file_mtime)).days
        
        log_message(f"模型 {model_name} (场景: {scenario_id if scenario_id else '通用'}) 年龄: {file_age}天", "INFO", "utils")
        
        if file_age >= config.MODEL_RETRAIN_DAYS:
            log_message(f"模型已过期 ({file_age}天 >= {config.MODEL_RETRAIN_DAYS}天)，需要重新训练", "INFO", "utils")
            return True
        else:
            log_message(f"模型未过期 ({file_age}天 < {config.MODEL_RETRAIN_DAYS}天)", "INFO", "utils")
            return False
            
    except Exception as e:
        log_message(f"检查模型年龄失败: {str(e)}，视为过期", "WARNING", "utils")
        return True

def is_features_expired():
    """
    检查特征数据是否过期（超过有效天数）
    
    返回：
        True如果特征数据过期，否则False
    """
    features_dir = os.path.join(config.FEATURES_DIR, "cache")
    if not os.path.exists(features_dir):
        log_message("特征目录不存在，需要提取特征", "INFO", "utils")
        return True
    
    # 查找最新的特征文件
    feature_files = [f for f in os.listdir(features_dir) if f.startswith('features_') and f.endswith('.pkl')]
    if not feature_files:
        log_message("没有特征文件，需要提取特征", "INFO", "utils")
        return True
    
    # 获取最新的特征文件
    latest_file = max(feature_files, key=lambda x: os.path.getmtime(os.path.join(features_dir, x)))
    latest_file_path = os.path.join(features_dir, latest_file)
    
    try:
        # 计算文件年龄（天数）
        file_mtime = os.path.getmtime(latest_file_path)
        file_age = (datetime.now() - datetime.fromtimestamp(file_mtime)).days
        
        log_message(f"最新特征文件: {latest_file}，年龄: {file_age}天", "INFO", "utils")
        
        if file_age >= config.FEATURE_VALID_DAYS:
            log_message(f"特征数据已过期 ({file_age}天 >= {config.FEATURE_VALID_DAYS}天)，需要重新提取", "INFO", "utils")
            return True
        else:
            log_message(f"特征数据未过期 ({file_age}天 < {config.FEATURE_VALID_DAYS}天)", "INFO", "utils")
            return False
            
    except Exception as e:
        log_message(f"检查特征文件年龄失败: {str(e)}，视为过期", "WARNING", "utils")
        return True

def save_features(features_dict, description=""):
    """
    保存特征数据到文件
    
    参数：
        features_dict: 特征字典
        description: 描述信息（可选）
    
    返回：
        保存的文件路径
    """
    if not config.SAVE_FEATURES:
        return None
    
    try:
        create_directory_if_not_exists(os.path.join(config.FEATURES_DIR, "cache"))
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if description:
            filename = f"features_{description}_{timestamp}.pkl"
        else:
            filename = f"features_{timestamp}.pkl"
        
        file_path = os.path.join(config.FEATURES_DIR, "cache", filename)
        
        with open(file_path, 'wb') as f:
            pickle.dump(features_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        log_message(f"特征数据已保存到: {file_path}", "INFO", "utils")
        return file_path
        
    except Exception as e:
        log_message(f"保存特征数据失败: {str(e)}", "ERROR", "utils")
        return None

def load_features():
    """
    加载最新的特征数据
    
    返回：
        特征字典，或None（如果没有找到）
    """
    features_dir = os.path.join(config.FEATURES_DIR, "cache")
    if not os.path.exists(features_dir):
        log_message("特征目录不存在", "WARNING", "utils")
        return None
    
    # 查找最新的特征文件
    feature_files = [f for f in os.listdir(features_dir) if f.startswith('features_') and f.endswith('.pkl')]
    if not feature_files:
        log_message("没有特征文件", "WARNING", "utils")
        return None
    
    # 获取最新的特征文件（按修改时间）
    latest_file = max(feature_files, key=lambda x: os.path.getmtime(os.path.join(features_dir, x)))
    latest_file_path = os.path.join(features_dir, latest_file)
    
    try:
        with open(latest_file_path, 'rb') as f:
            features_dict = pickle.load(f)
        
        log_message(f"已加载特征文件: {latest_file}", "INFO", "utils")
        return features_dict
        
    except Exception as e:
        log_message(f"加载特征数据失败: {str(e)}", "ERROR", "utils")
        return None

def get_today_date_str():
    """获取今天的日期字符串（格式：YYYY-MM-DD）"""
    return datetime.now().strftime('%Y-%m-%d')

def get_yesterday_date_str():
    """获取昨天的日期字符串（格式：YYYY-MM-DD）"""
    yesterday = datetime.now() - timedelta(days=1)
    return yesterday.strftime('%Y-%m-%d')

def push_prediction_results(date_str, summary_df, scenario_name, model_type):
    """
    推送预测结果（使用WxPusher进行微信推送）
    
    参数：
        date_str: 日期字符串
        summary_df: 摘要结果DataFrame
        scenario_name: 场景名称
        model_type: 模型类型
    """
    if not config.WXPUSHER_ENABLED:
        return
    
    try:
        from wxpusher import WxPusher
        
        if len(summary_df) > 0:
            stock_list = [f"{row['stock_code']} ({row['probability']:.2%})" for _, row in summary_df.iterrows()]
            message = f"{model_type}【{scenario_name}预测】{date_str}\n推荐关注股票（概率≥{config.PREDICTION_THRESHOLD*100:.0f}%）：\n{', '.join(stock_list)}"
        else:
            message = f"{model_type}【{scenario_name}预测】{date_str}\n无满足条件（概率≥{config.PREDICTION_THRESHOLD*100:.0f}%）的股票"
        
        # 调用微信推送接口
        # 注意：这里需要替换为实际的UIDs和Token
        WxPusher.send_message(
            message,
            uids=['<uids>'],  # 请替换为实际接收者UID
            topic_ids=['39277'],  # 请替换为实际推送主题ID
            token='AT_hKGG0UfwrCP7bpcsO8cbQkrc4bZ9G3RX'  # 请替换为实际WxPusher Token
        )
        log_message(f"预测结果推送成功: {scenario_name} - {model_type}", "INFO", "utils")
        
    except Exception as e:
        log_message(f"预测结果推送失败: {str(e)}", "ERROR", "utils")
        log_message(f"推送消息: {message if 'message' in locals() else 'N/A'}", "DEBUG", "utils")

def save_prediction_results(results_df, scenario_id, model_name):
    """
    保存预测结果到文件
    
    参数：
        results_df: 预测结果DataFrame
        scenario_id: 场景ID
        model_name: 模型名称
    """
    if results_df is None or len(results_df) == 0:
        return
    
    # 确保目录存在
    details_dir = os.path.join(config.PREDICTIONS_DIR, "details")
    create_directory_if_not_exists(details_dir)
    create_directory_if_not_exists(config.PREDICTIONS_DIR)
    
    # 保存详细结果
    today_str = datetime.now().strftime('%Y%m%d')
    detail_file = os.path.join(details_dir, f"prediction_{scenario_id}_{model_name}_{today_str}.csv")
    
    try:
        results_df.to_csv(detail_file, index=False, encoding='utf-8-sig')
        log_message(f"预测详细结果已保存到: {detail_file}", "INFO", "utils")
    except Exception as e:
        log_message(f"保存详细结果失败: {str(e)}", "ERROR", "utils")
    
    # 保存摘要结果（只保存概率≥阈值的股票）
    threshold = config.PREDICTION_THRESHOLD
    summary = results_df[results_df['probability'] >= threshold].copy()
    
    if len(summary) > 0:
        summary_file = os.path.join(config.PREDICTIONS_DIR, f"prediction_summary_{scenario_id}_{model_name}_{today_str}.csv")
        try:
            summary.to_csv(summary_file, index=False, encoding='utf-8-sig')
            log_message(f"预测摘要结果已保存到: {summary_file}", "INFO", "utils")
        except Exception as e:
            log_message(f"保存摘要结果失败: {str(e)}", "ERROR", "utils")
        
        # 输出到控制台
        scenario_name = scenario_id.replace('_', ' ').title()
        print("\n" + "="*60)
        print(f"{scenario_name} 预测结果 ({model_name.upper()})")
        print("="*60)
        print(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"候选股票数量: {len(results_df)}")
        print(f"高概率股票 (概率≥{config.HIGH_PROB_THRESHOLD*100:.0f}%): {len(results_df[results_df['probability'] >= config.HIGH_PROB_THRESHOLD])}")
        print(f"推荐股票 (概率≥{threshold*100:.0f}%): {len(summary)}")
        print("-"*60)
        
        if len(summary) > 0:
            print("\n推荐关注股票:")
            for _, row in summary.iterrows():
                print(f"  {row['stock_code']}: {row['probability']:.2%}")
        else:
            print("\n暂无推荐股票")
        
        print("="*60)
        
        return summary
    else:
        log_message(f"没有概率≥{threshold*100:.0f}%的股票，不保存摘要结果", "INFO", "utils")
        return pd.DataFrame()

def get_stock_type(stock_code):
    """
    根据股票代码判断股票类型，用于确定涨停阈值
    
    参数：
        stock_code: 股票代码
    
    返回：
        'gem' - 创业板, 'star' - 科创板, 'main' - 主板
    """
    code_part = stock_code.split('.')[-1] if '.' in stock_code else stock_code
    
    if code_part.startswith('300'):
        return 'gem'  # 创业板（涨跌幅20%）
    elif code_part.startswith('688'):
        return 'star'  # 科创板（涨跌幅20%）
    elif code_part.startswith(('600', '601', '603', '605', '000', '001', '002', '003')):
        return 'main'  # 主板（涨跌幅10%）
    else:
        return 'main'  # 默认主板

def is_limit_up(change_pct, stock_code):
    """严格判断是否涨停，考虑了数据精度问题"""
    if pd.isna(change_pct):
        return False
    stock_type = get_stock_type(stock_code)
    if stock_type == 'main':
        return 9.95 <= change_pct <= 10.05
    elif stock_type in ['gem', 'star']:
        return 19.95 <= change_pct <= 20.05
    else:
        # 对于ST股等特殊情况
        return change_pct >= 4.95

def format_date_str(date_str):
    """格式化日期字符串为统一格式（YYYY-MM-DD）"""
    if not date_str:
        return ""
    
    # 尝试多种日期格式
    formats = ['%Y-%m-%d', '%Y%m%d', '%Y/%m/%d']
    
    for fmt in formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.strftime('%Y-%m-%d')
        except ValueError:
            continue
    
    # 如果都无法解析，返回原字符串
    return date_str

def calculate_performance_metrics(y_true, y_pred, y_prob):
    """
    计算模型性能指标
    
    参数：
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率
    
    返回：
        性能指标字典
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    
    metrics = {}
    
    try:
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_positive'] = tp
            metrics['true_negative'] = tn
            metrics['false_positive'] = fp
            metrics['false_negative'] = fn
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
    except Exception as e:
        log_message(f"计算性能指标失败: {str(e)}", "ERROR", "utils")
    
    return metrics

def print_performance_report(metrics, scenario_name, model_name):
    """
    打印模型性能报告
    
    参数：
        metrics: 性能指标字典
        scenario_name: 场景名称
        model_name: 模型名称
    """
    print("\n" + "="*60)
    print(f"模型性能报告 - {scenario_name} ({model_name.upper()})")
    print("="*60)
    
    if 'accuracy' in metrics:
        print(f"准确率: {metrics['accuracy']:.4f}")
    if 'precision' in metrics:
        print(f"精确率: {metrics['precision']:.4f}")
    if 'recall' in metrics:
        print(f"召回率: {metrics['recall']:.4f}")
    if 'f1_score' in metrics:
        print(f"F1分数: {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
        # AUC分数解读
        auc = metrics['roc_auc']
        if auc < 0.6:
            print("  注意: AUC < 0.6，模型区分能力较弱")
        elif auc < 0.7:
            print("  提示: 0.6 ≤ AUC < 0.7，模型有一定区分能力")
        elif auc < 0.8:
            print("  良好: 0.7 ≤ AUC < 0.8，模型区分能力较好")
        elif auc < 0.9:
            print("  优秀: 0.8 ≤ AUC < 0.9，模型区分能力强")
        else:
            print("  卓越: AUC ≥ 0.9，模型区分能力非常强")
    
    if all(key in metrics for key in ['true_positive', 'true_negative', 'false_positive', 'false_negative']):
        print(f"混淆矩阵:")
        print(f"  真正例 (TP): {metrics['true_positive']}")
        print(f"  真负例 (TN): {metrics['true_negative']}")
        print(f"  假正例 (FP): {metrics['false_positive']}")
        print(f"  假负例 (FN): {metrics['false_negative']}")
    
    print("="*60)
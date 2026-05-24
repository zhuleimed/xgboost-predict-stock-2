#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用深度学习预测系统主程序
支持回归和分类任务

主要功能：
1. 定时训练模型（每30天）
2. 每日定时预测（交易日21:10）
3. 手动训练/预测模式
4. 微信推送结果

系统特点：
1. 多场景支持：可同时处理多个预测场景
2. 多模型支持：支持多种机器学习模型
3. 回归和分类任务：支持预测收益率（回归）或涨跌分类（分类）
4. 特征复用：特征数据只需提取一次，多个场景和模型共享
5. 多进程优化：充分利用多核CPU加速数据处理
"""

import os
import sys
import time
import schedule
import threading
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块
from config import config, Config
from utils import log_message, create_directory_if_not_exists, is_trading_day
from utils import is_model_expired, is_features_expired, get_available_scenarios, get_available_models
from feature_engineer import extract_features_for_all_stocks
from scenario_manager import ScenarioManager
from model_manager import ModelManager, ModelTrainingPipeline

# ============================================================================
# 系统初始化
# ============================================================================

def setup_system():
    """
    系统初始化
    
    创建必要的目录，检查模块可用性
    """
    print("="*80)
    print("通用深度学习预测系统 - 回归/分类多场景版本")
    print("="*80)
    print(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据目录: {config.DATA_DIR}")
    print(f"运行模式: {config.RUN_MODE}")
    print(f"任务类型: {config.MODEL_TASK} ({'回归' if config.MODEL_TASK == 'regression' else '分类'})")
    
    if config.MODEL_TASK == 'regression':
        print(f"回归目标: {config.REGRESSION_TARGET}")
        print(f"推荐股票数量: {config.RECOMMEND_TOP_N}")
        print(f"最小预测收益率: {config.MIN_PREDICT_RETURN}%")
    
    # 显示多进程配置
    print(f"多进程模式: {'启用' if config.ENABLE_MULTIPROCESSING else '禁用'}")
    if config.ENABLE_MULTIPROCESSING:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        print(f"CPU核心数: {cpu_count}")
        print(f"多进程工作进程数: {config.MULTIPROCESS_WORKERS if config.MULTIPROCESS_WORKERS else '自动（CPU核心数-3）'}")
    
    # 显示特征选择配置
    print(f"特征选择策略: {config.FEATURE_SELECTION_STRATEGY}")
    
    print(f"预测时间: 交易日 {config.PREDICTION_TIME}")
    print(f"模型重新训练间隔: {config.MODEL_RETRAIN_DAYS}天")
    print(f"特征数据有效天数: {config.FEATURE_VALID_DAYS}天")
    print("="*80)
    
    # 创建必要的目录
    config.setup_directories()
    
    # 检查可用场景和模型
    available_scenarios = get_available_scenarios()
    available_models = get_available_models()
    
    if not available_scenarios:
        log_message("错误: 没有可用的场景模块", "ERROR", "main")
        print("请确保scenarios目录下有场景模块文件（如scenario_001.py）")
        return False
    
    if not available_models:
        log_message("错误: 没有可用的模型模块", "ERROR", "main")
        print("请确保models目录下有模型模块文件（如catboost_model.py）")
        return False
    
    print(f"可用场景 ({len(available_scenarios)}个): {', '.join(available_scenarios)}")
    print(f"可用模型 ({len(available_models)}个): {', '.join(available_models)}")
    
    # 检查配置中启用的场景和模型是否可用
    enabled_scenarios = []
    for scenario_id in config.ENABLED_SCENARIOS:
        if scenario_id in available_scenarios:
            enabled_scenarios.append(scenario_id)
        else:
            log_message(f"警告: 配置中启用的场景 {scenario_id} 不可用", "WARNING", "main")
    
    enabled_models = []
    for model_name in config.ENABLED_MODELS:
        if model_name in available_models:
            enabled_models.append(model_name)
        else:
            log_message(f"警告: 配置中启用的模型 {model_name} 不可用", "WARNING", "main")
    
    if not enabled_scenarios:
        log_message("错误: 没有可用的启用场景", "ERROR", "main")
        return False
    
    if not enabled_models:
        log_message("错误: 没有可用的启用模型", "ERROR", "main")
        return False
    
    print(f"启用场景 ({len(enabled_scenarios)}个): {', '.join(enabled_scenarios)}")
    print(f"启用模型 ({len(enabled_models)}个): {', '.join(enabled_models)}")
    print("="*80)
    
    return True

# ============================================================================
# 训练和预测函数
# ============================================================================

def extract_features_if_needed():
    """
    如果需要，提取特征数据
    
    返回：
        特征数据字典，或None（如果提取失败）
    """
    # 检查特征数据是否过期
    if is_features_expired():
        log_message("特征数据已过期或不存在，开始提取...", "INFO", "main")
        
        # 提取特征数据
        features_dict = extract_features_for_all_stocks(
            data_dir=config.DATA_DIR,
            recent_days=config.RECENT_DAYS,
            lookback_days=config.FEATURE_LOOKBACK,
            use_multiprocessing=config.ENABLE_MULTIPROCESSING,
            n_processes=config.MULTIPROCESS_WORKERS
        )
        
        if features_dict is None:
            log_message("特征数据提取失败", "ERROR", "main")
            return None
        
        # 保存特征数据
        from utils import save_features
        save_features(features_dict, "all_stocks")
        
        return features_dict
    else:
        # 加载已保存的特征数据
        from utils import load_features
        features_dict = load_features()
        
        if features_dict is None:
            log_message("加载特征数据失败，重新提取...", "WARNING", "main")
            return extract_features_if_needed()
        
        return features_dict

def train_all_models(force_retrain=False, date_range=None):
    """
    训练所有模型（针对所有场景）
    
    参数：
        force_retrain: 是否强制重新训练（忽略模型年龄）
        date_range: 日期范围限制（可选）
    
    返回：
        True如果训练成功，否则False
    """
    task_type = config.MODEL_TASK
    task_desc = "回归" if task_type == 'regression' else "分类"
    
    log_message(f"开始训练所有{task_desc}模型...", "INFO", "main")
    
    try:
        # 1. 初始化场景管理器和模型管理器
        scenario_manager = ScenarioManager()
        model_manager = ModelManager()
        
        # 2. 加载场景和模型
        scenario_manager.load_scenarios()
        model_manager.load_models()
        
        # 3. 提取特征数据（如果需要）
        features_dict = extract_features_if_needed()
        if features_dict is None:
            log_message("无法获取特征数据，训练失败", "ERROR", "main")
            return False
        
        # 4. 检查模型是否需要训练
        need_training = force_retrain
        if not need_training:
            for scenario_id in scenario_manager.scenarios.keys():
                for model_name in model_manager.models.keys():
                    if is_model_expired(model_name, model_name, scenario_id):
                        need_training = True
                        break
                if need_training:
                    break
        
        if not need_training:
            log_message("所有模型都未过期，无需重新训练", "INFO", "main")
            return True
        
        # 5. 创建训练流水线并运行
        training_pipeline = ModelTrainingPipeline(scenario_manager, model_manager)
        trained_models = training_pipeline.run_full_training(
            data_dir=config.DATA_DIR,
            date_range=date_range,
            feature_selection_strategy=config.FEATURE_SELECTION_STRATEGY,
            feature_retention_ratio=config.FEATURE_RETENTION_RATIO
        )
        
        if trained_models:
            log_message(f"所有{task_desc}模型训练完成", "INFO", "main")
            return True
        else:
            log_message(f"{task_desc}模型训练失败", "ERROR", "main")
            return False
            
    except Exception as e:
        log_message(f"训练所有{task_desc}模型失败: {str(e)}", "ERROR", "main")
        import traceback
        traceback.print_exc()
        return False

def predict_all_scenarios():
    """
    预测所有场景（使用所有模型）
    
    返回：
        True如果预测成功，否则False
    """
    task_type = config.MODEL_TASK
    task_desc = "回归" if task_type == 'regression' else "分类"
    
    log_message(f"开始{task_desc}预测所有场景...", "INFO", "main")
    
    # 检查是否是交易日
    if not is_trading_day():
        log_message("今天不是交易日，跳过预测", "INFO", "main")
        return True
    
    try:
        # 1. 初始化场景管理器和模型管理器
        scenario_manager = ScenarioManager()
        model_manager = ModelManager()
        
        # 2. 加载场景和模型
        scenario_manager.load_scenarios()
        model_manager.load_models()
        
        # 3. 提取特征数据（如果需要）
        features_dict = extract_features_if_needed()
        if features_dict is None:
            log_message("无法获取特征数据，预测失败", "ERROR", "main")
            return False
        
        # 4. 获取当前日期
        today_str = datetime.now().strftime('%Y-%m-%d')
        
        # 5. 为所有场景准备预测数据
        prediction_data_dict = scenario_manager.prepare_all_prediction_data(
            features_dict, today_str
        )
        
        if not prediction_data_dict:
            log_message("没有场景有预测数据", "INFO", "main")
            return True
        
        # 6. 批量进行预测
        all_predictions = model_manager.batch_predict(
            prediction_data_dict, scenario_manager
        )
        
        if all_predictions:
            # 汇总所有推荐股票
            all_recommended_stocks = []
            for scenario_id, model_predictions in all_predictions.items():
                for model_name, (results_df, recommended_stocks) in model_predictions.items():
                    all_recommended_stocks.extend(recommended_stocks)
            
            # 去重并统计
            unique_recommended_stocks = list(set(all_recommended_stocks))
            
            log_message(f"所有{task_desc}场景预测完成", "INFO", "main")
            log_message(f"总共推荐股票: {len(unique_recommended_stocks)} 支", "INFO", "main")
            log_message(f"推荐股票列表: {unique_recommended_stocks}", "INFO", "main")
            
            return True
        else:
            log_message(f"{task_desc}预测失败", "ERROR", "main")
            return False
            
    except Exception as e:
        log_message(f"{task_desc}预测所有场景失败: {str(e)}", "ERROR", "main")
        import traceback
        traceback.print_exc()
        return False

def check_and_train_models():
    """
    检查并训练模型（如果需要）
    
    返回：
        True如果训练成功或不需要训练，否则False
    """
    log_message("检查模型是否需要训练...", "INFO", "main")
    
    try:
        # 初始化场景管理器和模型管理器
        scenario_manager = ScenarioManager()
        model_manager = ModelManager()
        
        # 加载场景和模型
        scenario_manager.load_scenarios()
        model_manager.load_models()
        
        # 检查是否有模型过期
        need_training = False
        expired_models = []
        
        for scenario_id in scenario_manager.scenarios.keys():
            for model_name in model_manager.models.keys():
                if is_model_expired(model_name, model_name, scenario_id):
                    need_training = True
                    expired_models.append(f"{model_name} ({scenario_id})")
        
        if need_training:
            log_message(f"发现过期模型: {', '.join(expired_models)}", "INFO", "main")
            log_message("开始重新训练过期模型...", "INFO", "main")
            return train_all_models(force_retrain=True)
        else:
            log_message("没有过期模型，无需训练", "INFO", "main")
            return True
            
    except Exception as e:
        log_message(f"检查模型失败: {str(e)}", "ERROR", "main")
        return False

# ============================================================================
# 定时任务函数
# ============================================================================

def scheduled_training_task():
    """
    定时训练任务（每30天执行一次）
    """
    log_message("定时训练任务开始...", "INFO", "main")
    
    # 训练模型
    success = train_all_models(force_retrain=True)
    
    if success:
        log_message("定时训练任务完成", "INFO", "main")
    else:
        log_message("定时训练任务失败", "ERROR", "main")

def scheduled_prediction_task():
    """
    定时预测任务（每日21:10执行）
    """
    log_message("定时预测任务开始...", "INFO", "main")
    
    # 执行预测
    success = predict_all_scenarios()
    
    if success:
        log_message("定时预测任务完成", "INFO", "main")
    else:
        log_message("定时预测任务失败", "ERROR", "main")

# ============================================================================
# 命令行接口
# ============================================================================

def manual_train(force_retrain=True, date_range=None):
    """
    手动训练模型
    
    参数：
        force_retrain: 是否强制重新训练
        date_range: 日期范围限制
    
    返回：
        True如果训练成功，否则False
    """
    task_type = config.MODEL_TASK
    task_desc = "回归" if task_type == 'regression' else "分类"
    
    log_message(f"手动{task_desc}训练模式启动...", "INFO", "main")
    
    success = train_all_models(force_retrain=force_retrain, date_range=date_range)
    
    if success:
        log_message(f"手动{task_desc}训练完成", "INFO", "main")
    else:
        log_message(f"手动{task_desc}训练失败", "ERROR", "main")
    
    return success

def manual_predict():
    """
    手动执行预测
    
    返回：
        True如果预测成功，否则False
    """
    task_type = config.MODEL_TASK
    task_desc = "回归" if task_type == 'regression' else "分类"
    
    log_message(f"手动{task_desc}预测模式启动...", "INFO", "main")
    
    success = predict_all_scenarios()
    
    if success:
        log_message(f"手动{task_desc}预测完成", "INFO", "main")
        return True
    else:
        log_message(f"手动{task_desc}预测失败", "ERROR", "main")
        return False

def manual_extract_features():
    """
    手动提取特征数据
    
    返回：
        True如果提取成功，否则False
    """
    log_message("手动提取特征数据...", "INFO", "main")
    
    try:
        features_dict = extract_features_for_all_stocks(
            data_dir=config.DATA_DIR,
            recent_days=config.RECENT_DAYS,
            lookback_days=config.FEATURE_LOOKBACK,
            use_multiprocessing=config.ENABLE_MULTIPROCESSING,
            n_processes=config.MULTIPROCESS_WORKERS
        )
        
        if features_dict is None:
            log_message("特征数据提取失败", "ERROR", "main")
            return False
        
        # 保存特征数据
        from utils import save_features
        save_features(features_dict, "manual_extract")
        
        log_message("手动提取特征数据完成", "INFO", "main")
        return True
        
    except Exception as e:
        log_message(f"手动提取特征数据失败: {str(e)}", "ERROR", "main")
        return False

# ============================================================================
# 定时任务设置
# ============================================================================

def setup_schedule():
    """
    设置定时任务
    """
    log_message("设置定时任务...", "INFO", "main")
    
    # 每日预测任务（21:10执行）
    schedule.every().day.at(config.PREDICTION_TIME).do(scheduled_prediction_task)
    log_message(f"每日预测任务已设置: {config.PREDICTION_TIME}", "INFO", "main")
    
    # 每30天训练任务（每天检查是否需要训练）
    def check_and_train_daily():
        """每天检查是否需要训练"""
        if is_trading_day():
            check_and_train_models()
    
    schedule.every().day.at("02:00").do(check_and_train_daily)
    log_message("每日模型检查任务已设置: 02:00（仅交易日执行）", "INFO", "main")
    
    # 每分钟检查一次是否需要执行任务
    log_message("定时任务已启动，等待执行...", "INFO", "main")
    while True:
        schedule.run_pending()
        time.sleep(60)

# ============================================================================
# 命令行参数解析
# ============================================================================

def parse_date_range(date_range_str):
    """
    解析日期范围字符串
    
    参数：
        date_range_str: 日期范围字符串，格式为"YYYY-MM-DD:YYYY-MM-DD"
    
    返回：
        (start_date, end_date)元组，或None（如果解析失败）
    """
    if not date_range_str:
        return None
    
    try:
        start_str, end_str = date_range_str.split(':')
        return (start_str.strip(), end_str.strip())
    except Exception as e:
        log_message(f"解析日期范围失败: {date_range_str}, 错误: {str(e)}", "ERROR", "main")
        return None

def show_help():
    """显示帮助信息"""
    print("\n使用说明:")
    print("  python main.py train [options]          # 训练所有模型")
    print("  python main.py predict                  # 执行预测")
    print("  python main.py extract                  # 提取特征数据")
    print("  python main.py check                    # 检查模型是否需要训练")
    print("  python main.py schedule                 # 启动定时任务模式")
    print("  python main.py                          # 启动交互模式")
    print("  python main.py help                     # 显示此帮助信息")
    print("\n选项:")
    print("  --date-range=YYYY-MM-DD:YYYY-MM-DD     # 指定训练数据日期范围")
    print("  --feature-strategy=STRATEGY            # 特征选择策略")
    print("  --feature-ratio=RATIO                  # 特征保留比例（0-1）")
    print("\n示例:")
    print("  python main.py train --date-range=2023-01-01:2024-12-31")
    print("  python main.py train --feature-strategy=top_k --feature-ratio=0.8")
    print("  python main.py predict")
    print("  python main.py schedule")

def parse_command_line_args():
    """
    解析命令行参数
    
    返回：
        解析后的参数字典
    """
    args = {
        'command': 'interactive',  # 默认交互模式
        'date_range': None,
        'feature_strategy': None,
        'feature_ratio': None,
        'force_retrain': True
    }
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        # 处理命令
        if command in ['train', 'predict', 'extract', 'check', 'schedule', 'help', '-h', '--help']:
            args['command'] = command
            
            # 解析选项
            for i in range(2, len(sys.argv)):
                arg = sys.argv[i]
                
                if arg.startswith('--date-range='):
                    date_range_str = arg.split('=', 1)[1]
                    args['date_range'] = parse_date_range(date_range_str)
                
                elif arg.startswith('--feature-strategy='):
                    feature_strategy = arg.split('=', 1)[1]
                    if feature_strategy in ['mean', 'median', 'top_k', 'percentile', 'importance_based', 'lasso', 'rfe']:
                        args['feature_strategy'] = feature_strategy
                        config.FEATURE_SELECTION_STRATEGY = feature_strategy
                
                elif arg.startswith('--feature-ratio='):
                    try:
                        feature_ratio = float(arg.split('=', 1)[1])
                        if 0 < feature_ratio <= 100:
                            args['feature_ratio'] = feature_ratio
                            config.FEATURE_RETENTION_RATIO = feature_ratio
                    except ValueError:
                        log_message(f"无效的特征保留比例: {arg}", "WARNING", "main")
                
                elif arg == '--no-force':
                    args['force_retrain'] = False
        
        else:
            print(f"未知命令: {command}")
            args['command'] = 'help'
    
    return args

# ============================================================================
# 交互模式
# ============================================================================

def interactive_mode():
    """
    交互模式
    """
    log_message("启动交互模式...", "INFO", "main")
    
    # 获取可用场景和模型
    available_scenarios = get_available_scenarios()
    available_models = get_available_models()
    
    while True:
        print("\n请选择操作:")
        print("1. 训练所有模型")
        print("2. 执行预测")
        print("3. 提取特征数据")
        print("4. 检查模型是否需要训练")
        print("5. 查看/修改配置")
        print("6. 切换到定时任务模式")
        print("7. 退出程序")
        
        try:
            choice = input("\n请输入选项 (1-7): ").strip()
            
            if choice == "1":
                # 训练所有模型
                date_range_input = input("请输入日期范围 (格式: YYYY-MM-DD:YYYY-MM-DD, 直接回车跳过): ").strip()
                date_range = parse_date_range(date_range_input) if date_range_input else None
                
                manual_train(force_retrain=True, date_range=date_range)
                
            elif choice == "2":
                # 执行预测
                manual_predict()
                
            elif choice == "3":
                # 提取特征数据
                manual_extract_features()
                
            elif choice == "4":
                # 检查模型是否需要训练
                check_and_train_models()
                
            elif choice == "5":
                # 查看/修改配置
                print("\n当前配置:")
                print(f"  任务类型: {config.MODEL_TASK} ({'回归' if config.MODEL_TASK == 'regression' else '分类'})")
                print(f"  特征选择策略: {config.FEATURE_SELECTION_STRATEGY}")
                print(f"  特征保留比例: {config.FEATURE_RETENTION_RATIO}")
                print(f"  启用场景: {', '.join(config.ENABLED_SCENARIOS)}")
                print(f"  启用模型: {', '.join(config.ENABLED_MODELS)}")
                
                if config.MODEL_TASK == 'regression':
                    print(f"  回归目标: {config.REGRESSION_TARGET}")
                    print(f"  推荐股票数量: {config.RECOMMEND_TOP_N}")
                    print(f"  最小预测收益率: {config.MIN_PREDICT_RETURN}%")
                
                modify = input("是否修改配置? (y/N): ").strip().lower()
                if modify == 'y':
                    print("\n任务类型:")
                    print("  1. regression - 回归任务（预测收益率）")
                    print("  2. classification - 分类任务（预测涨跌）")
                    
                    new_task = input(f"请输入新的任务类型 (当前: {config.MODEL_TASK}): ").strip()
                    if new_task in ["regression", "classification"]:
                        config.MODEL_TASK = new_task
                    
                    if config.MODEL_TASK == 'regression':
                        print("\n回归目标类型:")
                        print("  1. open_to_close - 开盘到收盘收益率")
                        print("  2. intraday_max - 日内最大收益率")
                        print("  3. next_open - 次日开盘涨幅")
                        
                        new_target = input(f"请输入新的回归目标 (当前: {config.REGRESSION_TARGET}): ").strip()
                        if new_target in ['open_to_close', 'intraday_max', 'next_open']:
                            config.REGRESSION_TARGET = new_target
                        
                        new_top_n = input(f"请输入推荐股票数量 (当前: {config.RECOMMEND_TOP_N}): ").strip()
                        if new_top_n:
                            try:
                                top_n = int(new_top_n)
                                if top_n > 0:
                                    config.RECOMMEND_TOP_N = top_n
                            except ValueError:
                                print("无效的输入，保持原值")
                        
                        new_min_return = input(f"请输入最小预测收益率% (当前: {config.MIN_PREDICT_RETURN}): ").strip()
                        if new_min_return:
                            try:
                                min_return = float(new_min_return)
                                config.MIN_PREDICT_RETURN = min_return
                            except ValueError:
                                print("无效的输入，保持原值")
                    
                    print("配置已更新!")
                
            elif choice == "6":
                # 切换到定时任务模式
                config.RUN_MODE = "schedule"
                log_message("切换到定时任务模式...", "INFO", "main")
                break
                
            elif choice == "7":
                # 退出程序
                log_message("程序退出", "INFO", "main")
                return
                
            else:
                print("无效选项，请重新输入")
                
        except KeyboardInterrupt:
            log_message("用户中断操作", "INFO", "main")
            break
        except Exception as e:
            log_message(f"输入错误: {str(e)}", "ERROR", "main")
    
    # 如果选择了定时任务模式，启动定时任务
    if config.RUN_MODE == "schedule":
        # 首次启动时检查模型是否需要训练
        if is_trading_day():
            check_and_train_models()
        
        setup_schedule()

# ============================================================================
# 主函数
# ============================================================================

def main():
    """
    主函数
    """
    # 系统初始化
    if not setup_system():
        return
    
    # 解析命令行参数
    args = parse_command_line_args()
    
    # 处理命令行命令
    if args['command'] == 'help' or args['command'] in ['-h', '--help']:
        show_help()
        return
    
    elif args['command'] == 'train':
        # 应用特征选择配置（如果指定）
        if args['feature_strategy']:
            config.FEATURE_SELECTION_STRATEGY = args['feature_strategy']
        if args['feature_ratio']:
            config.FEATURE_RETENTION_RATIO = args['feature_ratio']
        
        success = manual_train(force_retrain=args['force_retrain'], date_range=args['date_range'])
        return success
    
    elif args['command'] == 'predict':
        success = manual_predict()
        return success
    
    elif args['command'] == 'extract':
        success = manual_extract_features()
        return success
    
    elif args['command'] == 'check':
        success = check_and_train_models()
        return success
    
    elif args['command'] == 'schedule':
        config.RUN_MODE = "schedule"
        log_message("切换到定时任务模式...", "INFO", "main")
    
    # 根据运行模式执行
    if config.RUN_MODE == "schedule":
        log_message("启动定时任务模式...", "INFO", "main")
        
        # 首次启动时检查模型是否需要训练
        if is_trading_day():
            check_and_train_models()
        
        # 启动定时任务
        setup_schedule()
    else:
        # 启动交互模式
        interactive_mode()

# ============================================================================
# 程序入口
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_message("程序被用户中断", "INFO", "main")
    except Exception as e:
        log_message(f"程序运行出错: {str(e)}", "ERROR", "main")
        import traceback
        traceback.print_exc()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用深度学习预测系统配置类
支持多个场景和多个模型的训练和预测

新增：CatBoost回归模型配置
"""

import os
import sys
from datetime import datetime

# ========== 路径配置 ==========
# 获取当前文件的绝对路径
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)

# 获取上上一级目录（main.py的上上一级目录）
parent_dir = os.path.dirname(current_dir)  # 上一级
grandparent_dir = os.path.dirname(parent_dir)  # 上上一级

class Config:
    """系统配置类"""
    
    # ========== 基础路径 ==========
    BASE_DIR = current_dir
    # 数据目录：上上一级目录下的data/input
    DATA_DIR = os.path.join(grandparent_dir, "data", "input")
    # 指数数据目录
    INDEX_DATA_DIR = os.path.join(grandparent_dir, "data", "input", "index_k_data")
    # 场景模块目录
    SCENARIOS_DIR = os.path.join(current_dir, "scenarios")
    # 模型模块目录
    MODELS_DIR = os.path.join(current_dir, "models")
    # 特征数据目录
    FEATURES_DIR = os.path.join(current_dir, "features")
    # 保存模型的目录
    MODEL_SAVE_DIR = os.path.join(current_dir, "saved_models")
    # 预测结果目录
    PREDICTIONS_DIR = os.path.join(current_dir, "predictions")
    # 日志目录
    LOGS_DIR = os.path.join(current_dir, "logs")
    
    # ========== 系统配置 ==========
    # 启用的场景（场景ID列表）
    # ENABLED_SCENARIOS = ['scenario_001', 'scenario_002', 'scenario_003']
    ENABLED_SCENARIOS = ['scenario_001', 'scenario_002', 'scenario_003', 'scenario_004', 'scenario_005', 'scenario_006', 'scenario_007']
    # 启用的模型（模型名称列表）- 新增catboost模型
    # ENABLED_MODELS = [
    #     'xgboost',  # 主要使用XGBoost回归模型
    #     'catboost',  # 新增：CatBoost回归模型
    #     'logistic_regression', 'random_forest', 
    #     'svm', 'gbdt_dnn', 'stacking'
    # ]
    ENABLED_MODELS = [
        'catboost'
    ]
    # 默认模型（用于预测时如果没有指定模型）
    DEFAULT_MODEL = 'xgboost'
    
    # ========== 模型任务类型 ==========
    MODEL_TASK = 'regression'  # 改为回归任务，可选 'regression' 或 'classification'
    
    # ========== 特征参数 ==========
    FEATURE_LOOKBACK = 60  # 特征回溯天数
    RECENT_DAYS = 720      # 使用最近多少个交易日的数据
    
    # ========== 特征选择配置 ==========
    # 'hybrid'策略结合了F检验和互信息两种方法，效果更好.'mutual_info'（互信息）、'f_regression'（F检验）、'random_forest'（随机森林）
    # 修改为'mutual_info'，更关注非线性关系，减少大盘特征的过度影响
    FEATURE_SELECTION_STRATEGY = 'mutual_info'
    
    # 特征保留比例（仅用于某些策略）
    FEATURE_RETENTION_RATIO = 90.0
    
    # 最小特征重要性阈值（仅用于随机森林策略）
    MIN_FEATURE_IMPORTANCE = 0.005
    
    # 特征数量范围（确保特征数量在合理范围内）
    MIN_FEATURE_COUNT = 40    # 增加最小特征数，保留更多个股特征
    MAX_FEATURE_COUNT = 120
    
    # ========== 运行模式 ==========
    RUN_MODE = "schedule"  # schedule: 定时任务模式, manual: 手动模式
    
    # ========== 定时任务配置 ==========
    PREDICTION_TIME = "21:10"  # 每日预测时间（交易日21:10）
    # 模型重新训练间隔（天）
    MODEL_RETRAIN_DAYS = 30
    # 特征数据有效天数（超过此天数需要重新提取特征）
    FEATURE_VALID_DAYS = 5
    
    # ========== 样本配置 ==========
    MAX_TRAINING_SAMPLES_PER_STOCK = 100  # 每支股票最大训练样本数
    TEST_SIZE = 0.2  # 测试集比例
    
    # ========== 微信推送配置 ==========
    WXPUSHER_ENABLED = True  # 是否启用微信推送
    
    # ========== 多进程配置 ==========
    ENABLE_MULTIPROCESSING = True  # 是否启用多进程处理
    MULTIPROCESS_WORKERS = None    # 多进程工作进程数，None表示自动计算
    MULTIPROCESS_BATCH_SIZE = 100  # 多进程批处理大小
    
    # ========== 调试配置 ==========
    DEBUG_MODE = False  # 调试模式
    SAVE_TRAINING_DATA = True  # 是否保存训练数据
    SAVE_PREDICTION_DETAILS = True  # 是否保存预测详细信息
    SAVE_FEATURES = True  # 是否保存特征数据
    
    # ========== 新增财务指标特征 ==========
    # 财务指标列名
    FINANCIAL_COLS = ['peTTM', 'pbMRQ', 'psTTM', 'pcfNcfTTM']
    # 财务指标衍生特征窗口
    FINANCIAL_WINDOWS = [5, 10, 20, 60]
    
    # ========== 通用参数 ==========
    # 随机种子
    RANDOM_SEED = 42
    
    # ========== 回归模型配置 ==========
    # 回归目标：'open_to_close'（开盘到收盘收益率）或 'intraday_max'（日内最大收益率）
    REGRESSION_TARGET = 'open_to_close'

    # 推荐股票数量
    RECOMMEND_TOP_N = 5

    # 最小预测收益率（%），只推荐预测收益率大于此值的股票
    MIN_PREDICT_RETURN = 0.0

    # ============================================================================
    # XGBoost模型优化参数（针对回归模型） - 重要改进
    # ============================================================================
    # XGBoost回归模型进一步优化参数
    XGBOOST_REGRESSION_PARAMS = {
        'n_estimators': 1000,          # 增加到1000，提供更多建模能力
        'learning_rate': 0.008,        # 进一步降低学习率，更稳定的收敛
        'max_depth': 6,                # 适当增加深度，捕捉更复杂的个股特征关系
        'min_child_weight': 8,         # 稍微降低，允许更细的划分
        'subsample': 0.6,              # 降低子采样比例，增加随机性防止过拟合
        'colsample_bytree': 0.6,       # 降低列采样比例
        'colsample_bylevel': 0.6,      # 新增：层级列采样
        'colsample_bynode': 0.6,       # 新增：节点列采样
        'reg_lambda': 1.5,             # L2正则化权重
        'reg_alpha': 0.3,              # L1正则化权重
        'gamma': 0.05,                 # 节点分裂所需的最小损失减少
        'random_state': RANDOM_SEED,
        'n_jobs': 32,
        'verbosity': 1,
        'tree_method': 'hist',
        'grow_policy': 'lossguide',
        'max_leaves': 64,              # 增加最大叶子数，提高模型复杂度
        'max_bin': 256,                # 增加最大分箱数
        'objective': 'reg:squarederror',
        'eval_metric': ['rmse', 'mae'],
        
        # 新增：专门针对个股特征优化的参数
        'feature_fraction': 0.7,       # 特征采样比例
        'bagging_fraction': 0.7,       # 数据采样比例
        'bagging_freq': 5,             # 每5轮进行一次bagging
    }

    # 新增：针对个股特征的超参数搜索空间
    XGBOOST_INDIVIDUAL_FEATURE_PARAM_GRID = {
        'learning_rate': [0.005, 0.008, 0.01, 0.015],
        'max_depth': [4, 5, 6, 7],
        'min_child_weight': [5, 8, 10, 15],
        'subsample': [0.5, 0.6, 0.7, 0.8],
        'colsample_bytree': [0.5, 0.6, 0.7, 0.8],
        'colsample_bylevel': [0.5, 0.6, 0.7],
        'colsample_bynode': [0.5, 0.6, 0.7],
        'reg_lambda': [1.0, 1.5, 2.0, 3.0],
        'reg_alpha': [0.1, 0.3, 0.5, 1.0],
        'gamma': [0.0, 0.05, 0.1, 0.2],
        'max_leaves': [32, 64, 96, 128],
        'grow_policy': ['depthwise', 'lossguide']
    }
    
    # 新增：XGBoost参数搜索空间（用于自动调参）
    XGBOOST_PARAM_GRID = {
        'learning_rate': [0.005, 0.01, 0.02],
        'max_depth': [3, 4, 5],
        'min_child_weight': [5, 10, 15],
        'subsample': [0.6, 0.7, 0.8],
        'colsample_bytree': [0.6, 0.7, 0.8],
        'reg_lambda': [1.0, 2.0, 3.0],
        'reg_alpha': [0.1, 0.5, 1.0]
    }

    # XGBoost配置
    XGBOOST_PARAMS = {
        'grid_search_timeout': 300,  # 网格搜索超时时间（秒）
        'use_grid_search': True,
        'enable_warning_suppression': True,
    }
    
    # ============================================================================
    # CatBoost模型优化参数（新增） - 针对回归模型优化
    # ============================================================================
    # CatBoost回归模型优化参数
    CATBOOST_REGRESSION_PARAMS = {
        'iterations': 1000,            # 树的数量，增加到1000
        'learning_rate': 0.01,         # 学习率，比XGBoost稍高，CatBoost通常可以处理更大的学习率
        'depth': 6,                    # 树深度，适当增加以捕捉复杂关系
        'l2_leaf_reg': 3.0,            # L2正则化权重，CatBoost特有的参数
        'subsample': 0.7,              # 子采样比例，增加随机性防止过拟合
        'colsample_bylevel': 0.7,      # 特征采样比例
        'border_count': 128,           # 分箱数，CatBoost特有参数
        'random_strength': 1.0,        # 随机强度，CatBoost特有参数
        'bagging_temperature': 0.5,    # Bagging温度，CatBoost特有参数
        'loss_function': 'RMSE',       # 损失函数，使用均方根误差
        'random_seed': RANDOM_SEED,
        'thread_count': 32,            # 使用32CPU核心
        'verbose': False,              # 不显示训练过程
        'allow_writing_files': False,  # 不写入文件，减少IO
        'use_best_model': True,        # 使用最佳模型（如果有验证集）
        
        # CatBoost特有优化参数
        'grow_policy': 'SymmetricTree',  # 生长策略
        'min_data_in_leaf': 1,           # 叶子节点最小样本数
        'max_leaves': 64,                # 最大叶子数
        'rsm': 0.8,                      # 随机子空间方法
        'nan_mode': 'Min',               # 缺失值处理模式
        'eval_metric': 'RMSE',           # 评估指标
        'custom_metric': ['MAE', 'R2'],  # 自定义评估指标
    }

    # CatBoost超参数搜索空间（用于自动调参）
    CATBOOST_PARAM_GRID = {
        'learning_rate': [0.005, 0.01, 0.02],
        'depth': [4, 5, 6, 7],
        'l2_leaf_reg': [1.0, 3.0, 5.0, 7.0],
        'subsample': [0.6, 0.7, 0.8],
        'colsample_bylevel': [0.6, 0.7, 0.8],
        'border_count': [64, 128, 256],
        'iterations': [800, 1000, 1200]
    }

    # 新增：CatBoost针对个股特征的超参数搜索空间
    CATBOOST_INDIVIDUAL_FEATURE_PARAM_GRID = {
        'learning_rate': [0.005, 0.008, 0.01, 0.015],
        'depth': [4, 5, 6, 7, 8],
        'l2_leaf_reg': [1.0, 2.0, 3.0, 5.0, 7.0],
        'subsample': [0.5, 0.6, 0.7, 0.8],
        'colsample_bylevel': [0.5, 0.6, 0.7, 0.8],
        'border_count': [64, 128, 256],
        'random_strength': [0.5, 1.0, 2.0],
        'bagging_temperature': [0.0, 0.5, 1.0],
        'grow_policy': ['SymmetricTree', 'Depthwise', 'Lossguide'],
        'iterations': [800, 1000, 1200, 1500]
    }

    # CatBoost配置
    CATBOOST_PARAMS = {
        'grid_search_timeout': 300,  # 网格搜索超时时间（秒）
        'use_grid_search': True,
        'enable_warning_suppression': True,
        'enable_bayesian_optimization': True,  # 启用贝叶斯优化
        'cross_validation_folds': 4,  # 交叉验证折数
        'use_deep_search': True,      # 启用深度搜索
    }
    
    # ============================================================================
    # 特征选择参数优化 - 关键修改
    # ============================================================================
    # 降低相关性阈值，保留更多与个股相关的特征
    # 增加方差阈值，过滤掉变化太小的特征（这些特征可能对预测帮助不大）
    FEATURE_SELECTION_PARAMS = {
        'correlation_threshold': 0.005,  # 进一步降低到0.005，保留更多与个股相关的弱相关特征
        'variance_threshold': 0.08,      # 进一步提高到0.08，过滤更多变化太小的特征
        'min_features_to_select': 60,    # 进一步增加到60个，确保足够多的个股特征
        'max_features_to_select': 150,   # 增加到150个
        'importance_explained_threshold': 0.80,  # 降低到80%，避免过度依赖少数重要特征
        
        # 强化特征类别权重（进一步偏向个股特征）
        'feature_category_weights': {
            'individual_technical': 1.5,   # 提高到1.5（增加50%权重）
            'individual_price': 1.4,       # 提高到1.4（增加40%权重）
            'individual_volume': 1.4,      # 提高到1.4（增加40%权重）
            'individual_pattern': 1.3,     # 新增：价格形态特征权重
            'financial': 1.0,             # 财务特征权重不变
            'market': 0.5,                # 进一步降低到0.5（降低50%）
            'index': 0.4,                 # 进一步降低到0.4（降低60%）
            'default': 0.8                # 默认权重降低到0.8
        },
        
        # 新增：强制保留一定比例的个股特征
        'min_individual_feature_ratio': 0.6,  # 强制保留至少60%的个股特征
        'max_market_feature_ratio': 0.2,      # 市场特征最多占20%
        'max_index_feature_ratio': 0.1,       # 指数特征最多占10%
    }
    
    # 回归评估指标权重
    REGRESSION_METRICS_WEIGHTS = {
        'rmse': 0.4,
        'mae': 0.3,
        'r2': 0.2,
        'direction_accuracy': 0.1       # 新增方向准确率权重
    }
    
    # ========== 数据预处理优化 ==========
    # 异常值处理参数
    OUTLIER_HANDLING = {
        'target_cap_percentile': 99.5,  # 对目标变量进行99.5%分位数截断
        'feature_cap_percentile': 99.0, # 对特征进行99%分位数截断
        'remove_extreme_targets': True  # 是否移除极端的目标值
    }
    
    # ============================================================================
    # 模型通用参数配置（新增）
    # ============================================================================
    # 所有回归模型的通用默认参数
    MODEL_DEFAULT_PARAMS = {
        'regression': {
            'xgboost': XGBOOST_REGRESSION_PARAMS,
            'catboost': CATBOOST_REGRESSION_PARAMS,
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': RANDOM_SEED,
                'n_jobs': -1
            }
        },
        'classification': {
            # 分类任务参数（如果需要）
            'xgboost': {},
            'catboost': {},
            'random_forest': {}
        }
    }
    
    # 模型超参数搜索配置
    MODEL_PARAM_GRIDS = {
        'regression': {
            'xgboost': XGBOOST_PARAM_GRID,
            'catboost': CATBOOST_PARAM_GRID,
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'classification': {
            # 分类任务搜索空间（如果需要）
            'xgboost': {},
            'catboost': {},
            'random_forest': {}
        }
    }
    
    # 模型优化配置
    MODEL_OPTIMIZATION_CONFIG = {
        'xgboost': XGBOOST_PARAMS,
        'catboost': CATBOOST_PARAMS,
        'random_forest': {
            'grid_search_timeout': 180,
            'use_grid_search': True,
            'enable_warning_suppression': True
        }
    }
    
    @classmethod
    def setup_directories(cls):
        """
        创建必要的目录结构
        
        返回:
            True: 目录创建成功或已存在
        """
        import os
        directories = [
            cls.SCENARIOS_DIR,
            cls.MODELS_DIR,
            cls.FEATURES_DIR,
            cls.MODEL_SAVE_DIR,
            cls.PREDICTIONS_DIR,
            cls.LOGS_DIR,
            os.path.join(cls.MODEL_SAVE_DIR, "backups"),
            os.path.join(cls.PREDICTIONS_DIR, "details"),
            os.path.join(cls.FEATURES_DIR, "cache")
        ]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
        
        return True

    @classmethod
    def get_model_params(cls, model_name, task_type=None):
        """
        获取指定模型的参数配置
        
        参数:
            model_name: 模型名称，如'xgboost', 'catboost'
            task_type: 任务类型，如'regression', 'classification'，默认为config.MODEL_TASK
            
        返回:
            模型参数配置字典
        """
        if task_type is None:
            task_type = cls.MODEL_TASK
            
        # 获取对应任务类型的模型参数
        task_params = cls.MODEL_DEFAULT_PARAMS.get(task_type, {})
        
        # 返回指定模型的参数，如果不存在则返回空字典
        return task_params.get(model_name, {})
    
    @classmethod
    def get_model_param_grid(cls, model_name, task_type=None):
        """
        获取指定模型的超参数搜索空间
        
        参数:
            model_name: 模型名称，如'xgboost', 'catboost'
            task_type: 任务类型，如'regression', 'classification'，默认为config.MODEL_TASK
            
        返回:
            超参数搜索空间字典
        """
        if task_type is None:
            task_type = cls.MODEL_TASK
            
        # 获取对应任务类型的模型搜索空间
        task_grids = cls.MODEL_PARAM_GRIDS.get(task_type, {})
        
        # 返回指定模型的搜索空间，如果不存在则返回空字典
        return task_grids.get(model_name, {})
    
    @classmethod
    def get_model_optimization_config(cls, model_name):
        """
        获取指定模型的优化配置
        
        参数:
            model_name: 模型名称，如'xgboost', 'catboost'
            
        返回:
            模型优化配置字典
        """
        return cls.MODEL_OPTIMIZATION_CONFIG.get(model_name, {})

# 初始化配置
config = Config()

# 添加模块搜索路径
sys.path.append(config.SCENARIOS_DIR)
sys.path.append(config.MODELS_DIR)
sys.path.append(config.BASE_DIR)

# 配置验证和初始化
if __name__ == "__main__":
    print("="*80)
    print("配置类验证")
    print("="*80)
    
    # 验证配置是否有效
    try:
        # 设置目录
        config.setup_directories()
        print("✓ 目录结构验证通过")
        
        # 验证启用的模型
        print(f"✓ 启用的模型: {config.ENABLED_MODELS}")
        
        # 验证任务类型
        print(f"✓ 模型任务类型: {config.MODEL_TASK}")
        
        # 验证XGBoost参数
        xgb_params = config.get_model_params('xgboost')
        print(f"✓ XGBoost参数数量: {len(xgb_params)}")
        
        # 验证CatBoost参数
        catboost_params = config.get_model_params('catboost')
        print(f"✓ CatBoost参数数量: {len(catboost_params)}")
        
        # 验证特征选择策略
        print(f"✓ 特征选择策略: {config.FEATURE_SELECTION_STRATEGY}")
        
        print("\n✓ 所有配置验证通过")
        print("="*80)
        
    except Exception as e:
        print(f"✗ 配置验证失败: {e}")
        import traceback
        traceback.print_exc()
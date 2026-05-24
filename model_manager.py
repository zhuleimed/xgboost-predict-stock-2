#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型管理器
负责加载和管理所有模型，协调模型的训练和预测
支持回归和分类两种任务类型
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from utils import log_message, load_module, save_prediction_results, push_prediction_results
from utils import calculate_performance_metrics, print_performance_report
from config import config

# ============================================================================
# 模型管理器
# ============================================================================

class ModelManager:
    """
    模型管理器，负责加载、训练和预测模型
    支持回归和分类任务
    """
    
    def __init__(self):
        """初始化模型管理器"""
        self.models = {}
        self.loaded_models = {}
        self.model_performance = {}
        
        log_message("初始化模型管理器", "INFO", "model_manager")
    
    def load_models(self, model_names=None):
        """
        加载模型
        
        参数：
            model_names: 要加载的模型名称列表，None表示加载所有可用模型
        
        返回：
            加载的模型数量
        """
        if model_names is None:
            model_names = config.ENABLED_MODELS
        
        loaded_count = 0
        for model_name in model_names:
            try:
                # 加载模型模块
                model_module = load_module('model', model_name)
                if model_module is None:
                    log_message(f"无法加载模型模块: {model_name}", "ERROR", "model_manager")
                    continue
                
                # 添加到管理器
                self.models[model_name] = model_module
                self.loaded_models[model_name] = {
                    'module': model_module,
                    'has_train_function': hasattr(model_module, 'train_model'),
                    'has_predict_function': hasattr(model_module, 'predict'),
                    'has_save_function': hasattr(model_module, 'save_model'),
                    'has_load_function': hasattr(model_module, 'load_model')
                }
                
                log_message(f"成功加载模型: {model_name}", "INFO", "model_manager")
                loaded_count += 1
                
            except Exception as e:
                log_message(f"加载模型 {model_name} 失败: {str(e)}", "ERROR", "model_manager")
                import traceback
                traceback.print_exc()
        
        log_message(f"模型加载完成，成功加载 {loaded_count} 个模型", "INFO", "model_manager")
        return loaded_count
    
    def train_model(self, model_name, X_train, y_train, X_test, y_test, 
                   feature_names=None, train_sample_info=None, test_sample_info=None,
                   scenario_id=None, feature_selection_strategy=None,
                   feature_retention_ratio=None):
        """
        训练模型
        
        参数：
            model_name: 模型名称
            X_train: 训练特征
            y_train: 训练标签（分类或回归）
            X_test: 测试特征
            y_test: 测试标签（分类或回归）
            feature_names: 特征名称列表
            train_sample_info: 训练样本信息
            test_sample_info: 测试样本信息
            scenario_id: 场景ID（可选）
            feature_selection_strategy: 特征选择策略
            feature_retention_ratio: 特征保留比例
        
        返回：
            训练好的模型实例，或None（如果训练失败）
        """
        if model_name not in self.models:
            log_message(f"模型 {model_name} 未加载", "ERROR", "model_manager")
            return None
        
        model_module = self.models[model_name]
        
        if not hasattr(model_module, 'train_model'):
            log_message(f"模型 {model_name} 没有train_model函数", "ERROR", "model_manager")
            return None
        
        # 根据任务类型记录日志
        task_type = config.MODEL_TASK
        task_desc = "回归" if task_type == 'regression' else "分类"
        
        log_message(f"开始{task_desc}模型训练: {model_name} (场景: {scenario_id if scenario_id else '通用'})", 
                  "INFO", "model_manager")
        log_message(f"训练数据形状: X_train={X_train.shape}, y_train={y_train.shape}", 
                  "INFO", "model_manager")
        log_message(f"测试数据形状: X_test={X_test.shape}, y_test={y_test.shape}", 
                  "INFO", "model_manager")
        
        try:
            # 准备训练参数
            train_params = {
                'X_train': X_train,
                'y_train': y_train,
                'X_test': X_test,
                'y_test': y_test,
                'feature_names': feature_names,
                'feature_selection_strategy': feature_selection_strategy or config.FEATURE_SELECTION_STRATEGY,
                'scenario_id': scenario_id
            }
            
            # 如果是回归任务，移除分类特有的参数
            if config.MODEL_TASK == 'regression':
                log_message("检测到回归任务，使用回归模型参数", "INFO", "model_manager")
            else:
                # 分类任务，添加分类特有的参数
                train_params['train_sample_info'] = train_sample_info
                train_params['test_sample_info'] = test_sample_info
                train_params['feature_retention_ratio'] = feature_retention_ratio or config.FEATURE_RETENTION_RATIO
            
            # 移除值为None的参数
            train_params = {k: v for k, v in train_params.items() if v is not None}
            
            # 调用模型模块的train_model函数
            trained_model = model_module.train_model(**train_params)
            
            if trained_model is None:
                log_message(f"模型 {model_name} 训练返回None", "ERROR", "model_manager")
                return None
            
            log_message(f"模型 {model_name} 训练完成", "INFO", "model_manager")
            return trained_model
            
        except Exception as e:
            log_message(f"训练模型 {model_name} 失败: {str(e)}", "ERROR", "model_manager")
            import traceback
            traceback.print_exc()
            return None
    
    def save_model(self, model_instance, model_name, scenario_id=None):
        """
        保存模型到文件
        
        参数：
            model_instance: 模型实例
            model_name: 模型名称
            scenario_id: 场景ID（可选）
        
        返回：
            保存的文件路径，或None（如果保存失败）
        """
        if model_name not in self.models:
            log_message(f"模型 {model_name} 未加载", "ERROR", "model_manager")
            return None
        
        model_module = self.models[model_name]
        
        if not hasattr(model_module, 'save_model'):
            log_message(f"模型 {model_name} 没有save_model函数", "ERROR", "model_manager")
            return None
        
        try:
            # 创建模型文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if scenario_id:
                model_filename = f"{model_name}_{scenario_id}_model_{timestamp}.pkl"
            else:
                model_filename = f"{model_name}_model_{timestamp}.pkl"
            
            model_path = os.path.join(config.MODEL_SAVE_DIR, model_filename)
            
            # 确保目录存在
            os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
            
            # 保存模型
            save_success = model_module.save_model(model_instance, model_path)
            
            if save_success:
                # 创建最新模型的链接
                if scenario_id:
                    latest_filename = f"{model_name}_{scenario_id}_model.pkl"
                else:
                    latest_filename = f"{model_name}_model.pkl"
                
                latest_path = os.path.join(config.MODEL_SAVE_DIR, latest_filename)
                
                try:
                    if os.path.exists(latest_path):
                        os.remove(latest_path)
                    import shutil
                    shutil.copy2(model_path, latest_path)
                    log_message(f"创建最新模型链接: {latest_path}", "INFO", "model_manager")
                except Exception as e:
                    log_message(f"创建模型链接失败: {str(e)}", "WARNING", "model_manager")
                
                log_message(f"模型保存成功: {model_path}", "INFO", "model_manager")
                return model_path
            else:
                log_message(f"模型保存失败: {model_path}", "ERROR", "model_manager")
                return None
                
        except Exception as e:
            log_message(f"保存模型失败: {str(e)}", "ERROR", "model_manager")
            import traceback
            traceback.print_exc()
            return None
    
    def load_trained_model(self, model_name, scenario_id=None):
        """
        加载已训练的模型
        
        参数：
            model_name: 模型名称
            scenario_id: 场景ID（可选）
        
        返回：
            加载的模型实例，或None（如果加载失败）
        """
        if model_name not in self.models:
            log_message(f"模型 {model_name} 未加载", "ERROR", "model_manager")
            return None
        
        model_module = self.models[model_name]
        
        if not hasattr(model_module, 'load_model'):
            log_message(f"模型 {model_name} 没有load_model函数", "ERROR", "model_manager")
            return None
        
        # 查找模型文件
        if scenario_id:
            model_filename = f"{model_name}_{scenario_id}_model.pkl"
        else:
            model_filename = f"{model_name}_model.pkl"
        
        model_path = os.path.join(config.MODEL_SAVE_DIR, model_filename)
        
        # 如果最新模型文件不存在，查找带时间戳的模型文件
        if not os.path.exists(model_path):
            import glob
            if scenario_id:
                pattern = os.path.join(config.MODEL_SAVE_DIR, f"{model_name}_{scenario_id}_model_*.pkl")
            else:
                pattern = os.path.join(config.MODEL_SAVE_DIR, f"{model_name}_model_*.pkl")
            
            model_files = glob.glob(pattern)
            
            if model_files:
                # 返回最新的模型文件（按修改时间）
                model_path = max(model_files, key=os.path.getctime)
                log_message(f"找到最新模型文件: {model_path}", "INFO", "model_manager")
            else:
                log_message(f"未找到模型文件: {model_filename}", "WARNING", "model_manager")
                return None
        
        try:
            # 加载模型
            model_instance = model_module.load_model(model_path)
            
            if model_instance is None:
                log_message(f"加载模型返回None: {model_path}", "ERROR", "model_manager")
                return None
            
            log_message(f"模型加载成功: {model_path}", "INFO", "model_manager")
            return model_instance
            
        except Exception as e:
            log_message(f"加载模型失败: {str(e)}", "ERROR", "model_manager")
            import traceback
            traceback.print_exc()
            return None
    
    def predict(self, model_instance, model_name, X, scenario_id=None):
        """
        使用模型进行预测
        
        参数：
            model_instance: 模型实例
            model_name: 模型名称
            X: 特征数据
            scenario_id: 场景ID（可选）
        
        返回：
            预测结果
            - 对于分类模型: (probabilities, predictions)
            - 对于回归模型: predictions (收益率数组)
        """
        if model_name not in self.models:
            log_message(f"模型 {model_name} 未加载", "ERROR", "model_manager")
            return None
        
        model_module = self.models[model_name]
        
        if not hasattr(model_module, 'predict'):
            log_message(f"模型 {model_name} 没有predict函数", "ERROR", "model_manager")
            return None
        
        if model_instance is None:
            log_message(f"模型实例为空", "ERROR", "model_manager")
            return None
        
        try:
            log_message(f"使用模型 {model_name} 进行预测，样本数: {len(X)}", 
                      "INFO", "model_manager")
            
            # 调用模型模块的predict函数
            predictions = model_module.predict(model_instance, X)
            
            if predictions is not None:
                log_message(f"模型 {model_name} 预测完成", "INFO", "model_manager")
                
                # 根据任务类型返回不同格式的结果
                if config.MODEL_TASK == 'regression':
                    # 回归任务：直接返回预测值数组
                    return predictions
                else:
                    # 分类任务：返回概率和预测标签（需要模型支持）
                    # 注意：这里假设分类模型返回(probabilities, predictions)
                    if isinstance(predictions, tuple) and len(predictions) == 2:
                        return predictions
                    else:
                        # 如果模型不支持返回概率，只返回预测标签
                        return predictions, predictions
            else:
                log_message(f"模型 {model_name} 预测返回None", "ERROR", "model_manager")
                return None
                
        except Exception as e:
            log_message(f"模型预测失败: {str(e)}", "ERROR", "model_manager")
            import traceback
            traceback.print_exc()
            return None
    
    def evaluate_model(self, model_instance, model_name, X_test, y_test, 
                      scenario_id=None, scenario_name=None):
        """
        评估模型性能
        
        参数：
            model_instance: 模型实例
            model_name: 模型名称
            X_test: 测试特征
            y_test: 测试标签
            scenario_id: 场景ID（可选）
            scenario_name: 场景名称（可选）
        
        返回：
            性能指标字典
        """
        if model_name not in self.models:
            log_message(f"模型 {model_name} 未加载", "ERROR", "model_manager")
            return {}
        
        model_module = self.models[model_name]
        
        if not hasattr(model_module, 'predict'):
            log_message(f"模型 {model_name} 没有predict函数", "ERROR", "model_manager")
            return {}
        
        try:
            log_message(f"评估模型 {model_name} 性能", "INFO", "model_manager")
            
            # 进行预测
            predictions = self.predict(model_instance, model_name, X_test, scenario_id)
            
            if predictions is None:
                log_message(f"无法获取预测结果进行评估", "ERROR", "model_manager")
                return {}
            
            # 根据任务类型计算不同的评估指标
            if config.MODEL_TASK == 'regression':
                # 回归任务：计算回归指标
                from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
                
                y_pred = predictions  # 回归预测值
                
                # 计算指标
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # 计算预测方向准确率
                direction_correct = (y_pred * y_test) >= 0
                direction_accuracy = np.mean(direction_correct) * 100
                
                metrics = {
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'direction_accuracy_percent': direction_accuracy,
                    'y_true_mean': np.mean(y_test),
                    'y_true_std': np.std(y_test),
                    'y_pred_mean': np.mean(y_pred),
                    'y_pred_std': np.std(y_pred),
                    'correlation': np.corrcoef(y_test, y_pred)[0, 1]
                }
                
                # 打印回归评估报告
                print(f"\n{'='*80}")
                print(f"回归模型评估 - {scenario_name if scenario_name else scenario_id}")
                print(f"{'='*80}")
                print(f"均方根误差 (RMSE): {rmse:.4f}")
                print(f"平均绝对误差 (MAE): {mae:.4f}")
                print(f"R²分数: {r2:.4f}")
                print(f"方向准确率: {direction_accuracy:.2f}%")
                print(f"预测值与真实值相关性: {metrics['correlation']:.4f}")
                print(f"{'='*80}")
                
            else:
                # 分类任务：计算分类指标
                if isinstance(predictions, tuple) and len(predictions) == 2:
                    probabilities, pred_labels = predictions
                else:
                    pred_labels = predictions
                    probabilities = None
                
                # 计算性能指标
                metrics = calculate_performance_metrics(y_test, pred_labels, probabilities)
                
                # 打印性能报告
                display_scenario_name = scenario_name or scenario_id or '通用场景'
                print_performance_report(metrics, display_scenario_name, model_name)
            
            # 保存性能指标
            scenario_key = scenario_id if scenario_id else 'general'
            if scenario_key not in self.model_performance:
                self.model_performance[scenario_key] = {}
            
            self.model_performance[scenario_key][model_name] = metrics
            
            return metrics
            
        except Exception as e:
            log_message(f"评估模型失败: {str(e)}", "ERROR", "model_manager")
            import traceback
            traceback.print_exc()
            return {}
    
    def batch_train_models(self, training_data_dict, scenario_manager, 
                          feature_selection_strategy=None, feature_retention_ratio=None):
        """
        批量训练所有模型（针对所有场景）
        
        参数：
            training_data_dict: 训练数据字典 {scenario_id: (X_train, y_train, X_test, y_test, ...)}
            scenario_manager: 场景管理器实例
            feature_selection_strategy: 特征选择策略
            feature_retention_ratio: 特征保留比例
        
        返回：
            字典：{scenario_id: {model_name: 训练好的模型实例}}
        """
        if not training_data_dict:
            log_message("没有训练数据", "WARNING", "model_manager")
            return {}
        
        if not self.models:
            log_message("没有加载任何模型", "WARNING", "model_manager")
            return {}
        
        trained_models = {}
        
        # 获取场景信息
        scenario_info = scenario_manager.get_scenario_info()
        scenario_info_dict = {info['scenario_id']: info for info in scenario_info}
        
        # 为每个场景训练所有模型
        for scenario_id, training_data in training_data_dict.items():
            if len(training_data) < 7:
                log_message(f"场景 {scenario_id} 训练数据不完整", "WARNING", "model_manager")
                continue
            
            X_train, y_train, X_test, y_test, feature_names, train_sample_info, test_sample_info = training_data
            
            if len(X_train) == 0 or len(y_train) == 0:
                log_message(f"场景 {scenario_id} 训练数据为空", "WARNING", "model_manager")
                continue
            
            scenario_name = scenario_info_dict.get(scenario_id, {}).get('name', scenario_id)
            
            # 根据任务类型记录日志
            task_type = config.MODEL_TASK
            task_desc = "回归" if task_type == 'regression' else "分类"
            
            log_message(f"开始为场景 [{scenario_name}] 训练{task_desc}模型，训练样本数: {len(X_train)}", 
                      "INFO", "model_manager")
            
            trained_models[scenario_id] = {}
            
            for model_name in self.models.keys():
                try:
                    # 训练模型
                    model_instance = self.train_model(
                        model_name=model_name,
                        X_train=X_train,
                        y_train=y_train,
                        X_test=X_test,
                        y_test=y_test,
                        feature_names=feature_names,
                        train_sample_info=train_sample_info,
                        test_sample_info=test_sample_info,
                        scenario_id=scenario_id,
                        feature_selection_strategy=feature_selection_strategy,
                        feature_retention_ratio=feature_retention_ratio
                    )
                    
                    if model_instance is not None:
                        # 保存模型
                        model_path = self.save_model(model_instance, model_name, scenario_id)
                        
                        if model_path:
                            trained_models[scenario_id][model_name] = model_instance
                            
                            # 评估模型
                            self.evaluate_model(
                                model_instance=model_instance,
                                model_name=model_name,
                                X_test=X_test,
                                y_test=y_test,
                                scenario_id=scenario_id,
                                scenario_name=scenario_name
                            )
                        else:
                            log_message(f"场景 [{scenario_name}] 模型 {model_name} 保存失败", 
                                      "ERROR", "model_manager")
                    else:
                        log_message(f"场景 [{scenario_name}] 模型 {model_name} 训练失败", 
                                  "ERROR", "model_manager")
                        
                except Exception as e:
                    log_message(f"场景 [{scenario_name}] 模型 {model_name} 训练异常: {str(e)}", 
                              "ERROR", "model_manager")
                    import traceback
                    traceback.print_exc()
            
            log_message(f"场景 [{scenario_name}] 模型训练完成，成功训练 {len(trained_models[scenario_id])} 个模型", 
                      "INFO", "model_manager")
        
        log_message(f"批量训练完成，共处理 {len(trained_models)} 个场景", 
                  "INFO", "model_manager")
        return trained_models
    
    def batch_predict(self, prediction_data_dict, scenario_manager):
        """
        批量进行预测（针对所有场景和所有模型）
        
        参数：
            prediction_data_dict: 预测数据字典 {scenario_id: (X_pred, prediction_stocks)}
            scenario_manager: 场景管理器实例
        
        返回：
            字典：{scenario_id: {model_name: (results_df, recommended_stocks)}}
        """
        if not prediction_data_dict:
            log_message("没有预测数据", "WARNING", "model_manager")
            return {}
        
        if not self.models:
            log_message("没有加载任何模型", "WARNING", "model_manager")
            return {}
        
        all_predictions = {}
        today_str = datetime.now().strftime('%Y-%m-%d')
        
        # 获取场景信息
        scenario_info = scenario_manager.get_scenario_info()
        scenario_info_dict = {info['scenario_id']: info for info in scenario_info}
        
        # 为每个场景使用所有模型进行预测
        for scenario_id, prediction_data in prediction_data_dict.items():
            if len(prediction_data) < 2:
                log_message(f"场景 {scenario_id} 预测数据不完整", "WARNING", "model_manager")
                continue
            
            X_pred, prediction_stocks = prediction_data
            
            if len(X_pred) == 0 or len(prediction_stocks) == 0:
                log_message(f"场景 {scenario_id} 没有预测数据", "INFO", "model_manager")
                all_predictions[scenario_id] = {}
                continue
            
            scenario_name = scenario_info_dict.get(scenario_id, {}).get('name', scenario_id)
            log_message(f"开始为场景 [{scenario_name}] 进行预测，候选股票数: {len(prediction_stocks)}", 
                      "INFO", "model_manager")
            
            all_predictions[scenario_id] = {}
            
            for model_name in self.models.keys():
                try:
                    # 加载训练好的模型
                    model_instance = self.load_trained_model(model_name, scenario_id)
                    
                    if model_instance is None:
                        log_message(f"场景 [{scenario_name}] 模型 {model_name} 未找到，跳过预测", 
                                  "WARNING", "model_manager")
                        continue
                    
                    # 进行预测
                    predictions = self.predict(model_instance, model_name, X_pred, scenario_id)
                    
                    if predictions is None:
                        log_message(f"场景 [{scenario_name}] 模型 {model_name} 预测失败", 
                                  "ERROR", "model_manager")
                        continue
                    
                    # 根据任务类型处理预测结果
                    if config.MODEL_TASK == 'regression':
                        # 回归任务：预测值是收益率
                        predicted_returns = predictions
                        
                        # 创建结果DataFrame
                        results_df = pd.DataFrame({
                            'stock_code': prediction_stocks,
                            'predicted_return': predicted_returns,  # 预测收益率
                            'date': today_str,
                            'model_type': model_name,
                            'scenario_id': scenario_id,
                            'predict_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })
                        
                        # 按预测收益率排序（降序）
                        results_df = results_df.sort_values('predicted_return', ascending=False).reset_index(drop=True)
                        
                        # 筛选推荐股票：预测收益率为正且排名前N
                        positive_returns = results_df[results_df['predicted_return'] > config.MIN_PREDICT_RETURN]
                        top_n = min(config.RECOMMEND_TOP_N, len(positive_returns))
                        recommended_stocks = positive_returns.head(top_n)['stock_code'].tolist()
                        
                        log_message(f"场景 [{scenario_name}] 模型 {model_name} 预测完成", "INFO", "model_manager")
                        log_message(f"  预测收益率范围: [{predicted_returns.min():.2f}%, {predicted_returns.max():.2f}%]", 
                                  "INFO", "model_manager")
                        log_message(f"  预测收益率为正的股票: {len(positive_returns)} 支", "INFO", "model_manager")
                        log_message(f"  推荐股票: {recommended_stocks}", "INFO", "model_manager")
                        
                    else:
                        # 分类任务：处理概率和标签
                        if isinstance(predictions, tuple) and len(predictions) == 2:
                            probabilities, pred_labels = predictions
                        else:
                            probabilities = predictions
                            pred_labels = predictions
                        
                        # 创建结果DataFrame
                        results_df = pd.DataFrame({
                            'stock_code': prediction_stocks,
                            'probability': probabilities,
                            'prediction': pred_labels,
                            'date': today_str,
                            'model_type': model_name,
                            'scenario_id': scenario_id,
                            'predict_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        })
                        
                        # 按概率排序
                        results_df = results_df.sort_values('probability', ascending=False).reset_index(drop=True)
                        
                        # 获取高概率股票
                        high_prob_threshold = getattr(config, 'PREDICTION_THRESHOLD', 0.6)
                        high_prob_stocks = results_df[results_df['probability'] >= high_prob_threshold]['stock_code'].tolist()
                        recommended_stocks = high_prob_stocks
                        
                        log_message(f"场景 [{scenario_name}] 模型 {model_name} 预测完成，高概率股票数: {len(high_prob_stocks)}", 
                                  "INFO", "model_manager")
                    
                    # 保存预测结果
                    summary_df = save_prediction_results(results_df, scenario_id, model_name)
                    
                    # 微信推送
                    if len(summary_df) > 0 and config.WXPUSHER_ENABLED:
                        push_prediction_results(
                            date_str=today_str,
                            summary_df=summary_df,
                            scenario_name=scenario_name,
                            model_type=model_name
                        )
                    
                    # 保存到结果字典
                    all_predictions[scenario_id][model_name] = (results_df, recommended_stocks)
                    
                except Exception as e:
                    log_message(f"场景 [{scenario_name}] 模型 {model_name} 预测异常: {str(e)}", 
                              "ERROR", "model_manager")
                    import traceback
                    traceback.print_exc()
            
            log_message(f"场景 [{scenario_name}] 预测完成，共使用 {len(all_predictions[scenario_id])} 个模型", 
                      "INFO", "model_manager")
        
        log_message(f"批量预测完成，共处理 {len(all_predictions)} 个场景", 
                  "INFO", "model_manager")
        return all_predictions
    
    def get_model_info(self):
        """
        获取模型信息
        
        返回：
            模型信息列表
        """
        info_list = []
        for model_name, model_data in self.loaded_models.items():
            info_list.append({
                'model_name': model_name,
                'has_train_function': model_data['has_train_function'],
                'has_predict_function': model_data['has_predict_function'],
                'has_save_function': model_data['has_save_function'],
                'has_load_function': model_data['has_load_function']
            })
        return info_list

# ============================================================================
# 模型工厂（用于创建模型实例）
# ============================================================================

class ModelFactory:
    """
    模型工厂，用于创建和管理模型实例
    """
    
    @staticmethod
    def create_model(model_name, **kwargs):
        """
        创建模型实例
        
        参数：
            model_name: 模型名称
            **kwargs: 模型参数
        
        返回：
            模型实例
        """
        try:
            # 加载模型模块
            model_module = load_module('model', model_name)
            if model_module is None:
                log_message(f"无法加载模型模块: {model_name}", "ERROR", "model_manager")
                return None
            
            # 检查是否有create_model函数
            if hasattr(model_module, 'create_model'):
                return model_module.create_model(**kwargs)
            else:
                log_message(f"模型 {model_name} 没有create_model函数", "WARNING", "model_manager")
                return None
                
        except Exception as e:
            log_message(f"创建模型 {model_name} 实例失败: {str(e)}", "ERROR", "model_manager")
            return None
    
    @staticmethod
    def get_supported_models():
        """
        获取支持的模型列表
        
        返回：
            支持的模型名称列表
        """
        supported_models = []
        available_models = config.ENABLED_MODELS
        
        for model_name in available_models:
            try:
                model_module = load_module('model', model_name)
                if model_module and hasattr(model_module, 'create_model'):
                    supported_models.append(model_name)
            except:
                continue
        
        return supported_models

# ============================================================================
# 模型训练流水线
# ============================================================================

class ModelTrainingPipeline:
    """
    模型训练流水线，封装完整的训练流程
    """
    
    def __init__(self, scenario_manager, model_manager):
        """
        初始化训练流水线
        
        参数：
            scenario_manager: 场景管理器实例
            model_manager: 模型管理器实例
        """
        self.scenario_manager = scenario_manager
        self.model_manager = model_manager
        self.features_dict = None
        
        log_message("初始化模型训练流水线", "INFO", "model_manager")
    
    def run_full_training(self, data_dir=None, date_range=None, 
                     feature_selection_strategy=None, feature_retention_ratio=None):
        """
        运行完整的训练流程
        
        参数：
            data_dir: 数据目录
            date_range: 日期范围限制
            feature_selection_strategy: 特征选择策略
            feature_retention_ratio: 特征保留比例
        
        返回：
            训练结果字典
        """
        log_message("开始完整训练流程", "INFO", "model_manager")
        
        # 导入特征提取工具函数（复用main.py的逻辑，避免重复代码）
        from main import extract_features_if_needed
        
        try:
            # 1. 提取特征数据（复用main.py的逻辑：检查缓存+按需提取，避免重复计算）
            log_message("步骤1: 提取特征数据", "INFO", "model_manager")
            self.features_dict = extract_features_if_needed()
            
            if self.features_dict is None:
                log_message("特征数据提取失败", "ERROR", "model_manager")
                return {}
            
            # 2. 为所有场景准备训练数据
            log_message("步骤2: 为场景准备训练数据", "INFO", "model_manager")
            training_data_dict = self.scenario_manager.prepare_all_training_data(
                self.features_dict, date_range
            )
            
            if not training_data_dict:
                log_message("没有场景训练数据", "ERROR", "model_manager")
                return {}
            
            # 3. 批量训练所有模型
            log_message("步骤3: 批量训练模型", "INFO", "model_manager")
            trained_models = self.model_manager.batch_train_models(
                training_data_dict=training_data_dict,
                scenario_manager=self.scenario_manager,
                feature_selection_strategy=feature_selection_strategy,
                feature_retention_ratio=feature_retention_ratio
            )
            
            log_message("完整训练流程完成", "INFO", "model_manager")
            return trained_models
            
        except Exception as e:
            log_message(f"完整训练流程失败: {str(e)}", "ERROR", "model_manager")
            import traceback
            traceback.print_exc()
            return {}
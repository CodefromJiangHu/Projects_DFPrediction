# -*- coding: utf-8 -*-
import numpy as np
# from sko.GA import GA
from sko.PSO import PSO
# from sko.AFSA import AFSA
import OptimalAlgorithsmControl as OACtl
import matplotlib.pyplot as plt
#机器学习
# from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
# from tensorflow.keras.models import Model
# from tensorflow.keras import layers
# from tensorflow import keras
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from ROC_Fig import acu_curve, save, cross_validation_CNN_plot_ROC, writeMessage
import AIModelControl as aimCL
from CrossValidation_Plot_Fig import get_groups
from sklearn.model_selection import (TimeSeriesSplit, KFold, ShuffleSplit,
                                     StratifiedKFold, GroupShuffleSplit,
                                     GroupKFold, StratifiedShuffleSplit)
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error
from DataPostPrecessingControl import post_date_processing
import DataPreDrocessingControl as dpdCL
import ExcelControl as excelCL
# 重要性解释
import shap
import eli5
from eli5.sklearn import PermutationImportance
# 保存训练好的模型的库
import joblib as jblib


def optimalizing_PSO_SVC(p):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    cv = StratifiedShuffleSplit
    n_splits = 1
    this_cv = cv(n_splits=n_splits, random_state=6)
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 设置搜索方式
    param = {
        "C": [c],
        # 惩罚系数，用来控制损失函数的惩罚系数，类似于LR中的正则化系数。
        # C越大，相当于惩罚松弛变量，希望松弛变量接近0，即对误分类的惩罚增大，趋向于对训练集全分对的情况，
        # 这样会出现训练集测试时准确率很高，但泛化能力弱，容易导致过拟合。 C值小，对误分类的惩罚减小，容错能力增强，泛化能力较强，但也可能欠拟合。
        "kernel": ["rbf"],
        # 参数选择有RBF, Linear, Poly, Sigmoid，precomputed或者自定义一个核函数, 默认的是"RBF"，即径向基核，也就是高斯核函数；
        # 而Linear指的是线性核函数，Poly指的是多项式核，Sigmoid指的是双曲正切函数tanh核；
        "probability": [True],
        # 取值范围为：(0,1]
        "decision_function_shape": ["ovo"],
        # 原始的SVM只适用于二分类问题，如果要将其扩展到多类分类，就要采取一定的融合策略，这里提供了三种选择。
        # ‘ovo’ 一对一，为one v one，即将类别两两之间进行划分，用二分类的方法模拟多分类的结果，决策所使用的返回的是（样本数，类别数*(类别数-1)/2）；
        # ‘ovr’ 一对多，为one v rest，即一个类别与其他类别进行划分，返回的是(样本数，类别数)，或者None，就是不采用任何融合策略。
        # 默认是ovr，因为此种效果要比oro略好一点。
        "gamma": [gamma]}  # 参数表
    model = aimCL.get_SVC_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_

    Y_prob = best_model.predict(X_test)
    mse = mean_squared_error(Y_test, Y_prob)

    # num = num + 1
    # print(str(num_))
    print('best_c:', c, '   ', 'best_gamma:', gamma)
    print('mean_squared_error: ', mse)
    return mse
def optimalizing_WOA_XGB(p):
    '''
        This function has plenty of local minimum, with strong shocks
        global minimum at (0,0) with value 0
        '''
    n_estimators, max_depth, learning_rate = p
    # 交叉验证方式
    cv = StratifiedShuffleSplit
    n_splits = 1
    this_cv = cv(n_splits=n_splits, random_state=6)
    # 设置搜索方式
    param = {
        "n_estimators": [int(n_estimators)],
        # max_depth 树的深度越大，则对数据的拟合程度越高（过拟合程度也越高）。即该参数也是控制过拟合 通常取值：3-10
        "max_depth": [int(max_depth)],
        # 以下为防治过拟合的参数
        # subsample 用于训练模型的子样本占整个样本集合的比例。如果设置为0.5则意味着XGBoost将随机的从整个样本集合中抽取出50%的子样本建立树模型，这能够防止过拟合。
        # 取值范围为：(0,1]
        "subsample": [0.8],
        # "silent": [True],
        # min_child_weight 孩子节点中最小的样本权重和。如果一个叶子节点的样本权重和小于min_child_weight则拆分过程结束。在现行回归模型中，这个参数是指建立每个模型所需要的最小样本数。
        # 该成熟越大算法越conservative。即调大这个参数能够控制过拟合。取值范围为: [0,∞]
        "learning_rate": [learning_rate]}  # 参数表

    model = aimCL.get_xgboost_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    # 打印预测精度
    Y_prob = best_model.predict(X_test)
    mse = mean_squared_error(Y_test, Y_prob)
    print('n_estimators:', int(n_estimators), '   ', 'max_depth:', int(max_depth), '   ', 'learning_rate:', learning_rate)
    print('mean_squared_error: ', mse)
    return mse



def get_data_from_excel(df_excel, row_size,colum_size,list_fields_names,list_label,flag_traindata):
    # 属性表字段名
    # list_fields_names = ["f_suscep", "f_dem", "f_ic", "f_rootdep", "f_soildep", "f_soiltrength", "f_vegload", "Gully_J_Sd",
    #               "流速Sd", "流深Sd"]
    # list_fields_names = ["f_suscep", "f_dem", "f_ic", "f_soiltrength", "f_vegload", "Gully_J_Sd", "流速Sd", "流深Sd"]
    # list_label = ["label"]
    # 初始化全流域矩阵
    X_total = np.zeros(shape=[row_size, colum_size], dtype='float32')
    Y_total = np.zeros(shape=[row_size, 1], dtype="bool")
    X_total = excelCL.convertDFtoArray(df_excel, list_fields_names)
    # print(X_yangben)
    if flag_traindata:
        Y_total = excelCL.convertDFtoArray(df_excel, list_label)
    return X_total, Y_total

import datetime
from DateControl import get_timedif_seconds

if __name__ == '__main__':

    # 参数初始化
    flag_recordtime = True
    flag_evaluation = False
    # 是否开启预测模式
    flag_prediction = True
    modelNmae = "tsfresh_dti_env_WOA_XGB"
    flagSimle = False
    flagUseGridSearchCV = False
    flagExplainImportance_Shap = True
    flagExplainImportance_Eli5 = False
    flag_PSO = False
    flag_WOA = False
    flag_Defalt = False
    # 获取孕灾样本
    df_totalyangben_environment = pd.read_excel('output/Storm_Results/Final_Samples_2019Storm_082003_72.xlsx')
    df_yangben_environment = pd.read_excel('output/Storm_Results/Final_Samples_2019Storm_082003_72.xlsx')
    # 致灾因素属性表行列号
    row_size = 1543
    colum_size = 22
    yangben_row_size = 1543
    yangben_colum_size = 22
    #超参数初始化
    n_estimators_optimal, max_depth_optimal, learning_rate_optimal = int(337), int(30), round(0.0604,4)
    # 记录最优参数/////////////////////////////
    str_para_vary = str(n_estimators_optimal) + "_" + str(max_depth_optimal) + "_" + str(
        round(learning_rate_optimal, 4))

    str_para_vary = "planC_WOA-XGB_Storm_19082003_72"
    if flag_Defalt:
        str_para_vary = "参数默认_"

    # 属性表字段名
    list_fields_names = ["AE", "SV",
                         "AEMR", "ATC", "CQ1", "CQ2",
                         "unstable_volume_mean", "LT", "DF", "SD",
                         "SE", "RH", "AP", "AI", "RD", "PD",
                         "NDVI", "LD", "DFE", "EA", "CG", "72_EffectivePrec_before"]
    list_fields_names_plot = ["AE", "SV", "AEMR", "ATC", "CQ1", "CQ2", "DTI", "LIT", "DFF", "SD",
                              "SE", "REF", "AP", "AI", "RD", "PD",
                              "NDVI", "LD", "DFE", "PSA", "CG", "ERA"]
    list_label = ["Target"]

    X_total, Y_total = get_data_from_excel(df_totalyangben_environment, row_size, colum_size, list_fields_names,
                                           list_label, False)
    X_yangben, Y_yangben = get_data_from_excel(df_yangben_environment, yangben_row_size, yangben_colum_size,
                                               list_fields_names, list_label, True)
    # # 样本翻倍
    # X_yangben = np.concatenate([X_yangben,X_yangben])
    # Y_yangben = np.concatenate([Y_yangben,Y_yangben])

    # 数据前处理
    # (1)数据标准化
    sc = dpdCL.dataprocessing_first_getStandardScaler(X_total)
    X_total_std = dpdCL.dataprocessing_second_StandardScaler_transform(sc, X_total)
    X_yangben_std = dpdCL.dataprocessing_second_StandardScaler_transform(sc, X_yangben)
    # (2)样本划分
    X_train, X_test, Y_train, Y_test = dpdCL.dataprocessing_third_split(X_yangben_std, Y_yangben, 0.3, 0)

    # (3)交叉验证方式
    # cv = StratifiedShuffleSplit
    n_splits = 10
    # this_cv = cv(n_splits=n_splits, random_state=6)
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 获取模型
    # model = aimCL.get_SVC_GridSearch()
    # # 遗传算法
    # ga = GA(func=optimalizing_GA_SVC, n_dim=2, size_pop=400, max_iter=40, prob_mut=0.001, lb=[1.0e-8, 1.0e-8], ub=[10, 10], precision=1e-2)
    # best_x, best_y = ga.run()
    # print('best_x:', best_x, '\n', 'best_y:', best_y)
    # 粒子群算法
    # 最优参数获取调试耗时///////////////////////////////////////////////////////////////////
    if flag_PSO:
        start_time = datetime.datetime.now()
        # pso = PSO(func=optimalizing_PSO_SVC, n_dim=2, pop=40, max_iter=150, lb=[2.0e-8, 2.0e-8], ub=[100, 10.0], w=0.8, c1 = 0.5, c2 = 0.5)

        pso = PSO(func=optimalizing_PSO_SVC, n_dim=2, pop=40, max_iter=150, lb=[2.0e-8, 2.0e-8], ub=[100, 10.0], w=0.8,
                  c1=0.5, c2=0.5)
        pso.record_mode = True
        pso.run()
        print('best_x is ', pso.gbest_x, 'best_y is', pso.gbest_y)
        # best_x is  [9.89201385e+01 1.81000069e-02] best_y is [0.05357143]

        end_time = datetime.datetime.now()
        # 耗时记录
        if flag_recordtime:
            time_dif = get_timedif_seconds(start_time, end_time)
            writeMessage("最优参数调试时间耗时(s)："+str(time_dif), "outputs/" + modelNmae + "_优化器参数调试结果.txt")
        c_optimal, gamma_optimal = pso.gbest_x[0], pso.gbest_x[1]
        # 记录最优参数/////////////////////////////
        str_para_vary = str(round(c_optimal, 4)) + "_" + str(round(gamma_optimal,4))
        plt.plot(pso.gbest_y_hist)
        plt.show()
    if flag_WOA:
        start_time = datetime.datetime.now()
        # # lb=[30, 2, 1.0e-8], ub=[1000, 30, 1]
        fitnessCurve, para = OACtl.woa(optimalizing_WOA_XGB, dim=3, whale_num=40, max_iter=150,
                                       LB=np.array([100, 2, 1.0e-8]),
                                       UB=np.array([1000, 30, 1])).opt()

        print('best_x is ', str(para[0]), str(para[1]), str(para[2]))
        end_time = datetime.datetime.now()
        # 耗时记录
        if flag_recordtime:
            time_dif = get_timedif_seconds(start_time, end_time)
            writeMessage("最优参数调试时间耗时(s)："+str(time_dif), "outputs/" + modelNmae + "_优化器参数调试结果.txt")
        n_estimators_optimal, max_depth_optimal, learning_rate_optimal = int(para[0]), int(para[1]), round(para[2],4)
        # 记录最优参数/////////////////////////////
        str_para_vary = str(n_estimators_optimal) + "_" + str(max_depth_optimal)+"_" + str(round(learning_rate_optimal,4))

        plt.plot(fitnessCurve, linewidth='0.5')
        plt.show()

    # //////////////////////////////////////////////////////////////////////////////////
    # c_optimal, gamma_optimal = 0.9892, 0.0536
    # str_para_vary = "0.9892_0.0536"

    if flag_evaluation:
        # 获取模型
        model = aimCL.get_Trained_XGB_GridSearch(X_train, Y_train,  n_estimators_optimal, max_depth_optimal, learning_rate_optimal, n_splits)
        # 模型储存
        # 保存训练后的模型
        model_saved_path = "saved_model/trained_model_xgboost_gpm_72_plan_C_1.0.pkl"
        jblib.dump(model, model_saved_path)
        # 模型加载
        model = jblib.load(model_saved_path)
        post_date_processing(model, modelNmae, X_test, Y_test, X_yangben_std, Y_yangben, X_total_std, str_para_vary,
                             flagSimle, df_totalyangben_environment)
        # 模型解释
        if flagExplainImportance_Shap:
            # 重塑输入数据
            df_X_test = pd.DataFrame(X_test, columns=list_fields_names_plot)
            # 重要性解释
            # explainer = shap.TreeExplainer(best_model)
            explainer = shap.KernelExplainer(model.predict_proba, X_test, link="logit")
            # explainer = shap.explainers(best_model)
            shap_values = explainer.shap_values(df_X_test, nsamples=100)
            shap_values = shap_values[1]
            print(shap_values.shape)
            shap.summary_plot(shap_values, df_X_test, plot_type="bar")
            shap.summary_plot(shap_values, df_X_test)
            # 输出重要性
            abs_shap_values = np.abs(shap_values)
            result_importance = np.mean(abs_shap_values, axis=0)
            print(result_importance)
            df_tem = pd.DataFrame([result_importance], columns=list_fields_names_plot)
            df_tem.to_excel("outputs/" + str(str_para_vary) + modelNmae + "_Shap_Explain_importance.xlsx",
                            sheet_name="importance",
                            index=False, header=True)

    if flag_prediction:
        # 训练后的模型
        model_saved_path = "saved_model/trained_model_xgboost_gpm_72_plan_C_1.0.pkl"
        # 模型加载
        model = jblib.load(model_saved_path)
        post_date_processing(model, modelNmae, X_test, Y_test, X_yangben_std, Y_yangben, X_total_std, str_para_vary,
                             flagSimle, df_totalyangben_environment)
    if flag_Defalt:
        # 获取默认模型
        model = aimCL.get_SVC_GridSearch()
        # 模型拟合
        model.fit(X_train, Y_train.ravel())
        # 模型后处理
        post_date_processing(model, modelNmae, X_test, Y_test, X_yangben_std, Y_yangben, X_total_std, str_para_vary,
                             flagSimle, df_totalyangben_environment)


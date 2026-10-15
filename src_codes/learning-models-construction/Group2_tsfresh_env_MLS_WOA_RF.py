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

def optimalizing_WOA_RF(p):
    '''
        This function has plenty of local minimum, with strong shocks
        global minimum at (0,0) with value 0
        '''
    n_estimators, max_depth = p
    # 获取GTB 模型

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
        "n_estimators": [int(n_estimators)],
        "max_depth": [int(max_depth)],
        "min_samples_split": [2],
        "min_samples_leaf": [15]}  # 参数表

    model = aimCL.get_randomForest_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    # 打印预测精度
    Y_prob = best_model.predict(X_test)
    mse = mean_squared_error(Y_test, Y_prob)
    print('n_estimators:', int(n_estimators), '   ', 'max_depth:', int(max_depth))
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
    flag_evaluation = True
    modelNmae = "tsfresh_env_WOA_RF"
    flagSimle = False
    flagUseGridSearchCV = False
    flagExplainImportance_Shap = True
    flagExplainImportance_Eli5 = False
    flag_PSO = False
    flag_WOA = True
    flag_Defalt = False
    # 获取孕灾样本
    df_totalyangben_environment = pd.read_excel('output/Final_Samples_SMOTE_all.xlsx')
    df_yangben_environment = pd.read_excel('output/Final_Samples_SMOTE_all.xlsx')
    # 致灾因素属性表行列号
    row_size = 360
    colum_size = 21
    yangben_row_size = 360
    yangben_colum_size = 21
    #超参数初始化
    n_estimators_optimal, max_depth_optimal = int(30), int(2)
    # 记录最优参数/////////////////////////////
    str_para_vary = str(n_estimators_optimal) + "_" + str(max_depth_optimal)
    str_para_vary = "tsfresh_env_WOA-RF_"
    if flag_Defalt:
        str_para_vary = "参数默认_"
    # 属性表字段名
    list_fields_names = ["rainfall_h__abs_energy", "rainfall_h__sum_values",
                         "rainfall_h__approximate_entropy__m_2__r_0.3",
                         "rainfall_h__autocorrelation__lag_1",
                         'rainfall_h__change_quantiles__f_agg_"var"__isabs_True__qh_1.0__ql_0.4',
                         'rainfall_h__change_quantiles__f_agg_"var"__isabs_True__qh_1.0__ql_0.0',
                         "geology", "dstFrmFault", "soilDepth",
                         "soilErosion", "Relif", "precipitation", "aridity", "roadDensity", "popuDensity",
                         "NDVI", "landuse", "dstFrmEC", "ErthA", "channelGradient", "72_EffectivePrec_before"]
    list_fields_names_plot = ["AE", "SV", "AEMR", "ATC", "CQ1", "CQ2", "LIT", "DFF", "SD",
                              "SE", "REF", "AP", "AI", "RD", "PD",
                              "NDVI", "LD", "DFE", "PSA", "CG", "ERA"]
    list_label = ["泥石流发生标签"]
    X_total, Y_total = get_data_from_excel(df_totalyangben_environment, row_size, colum_size, list_fields_names,
                                           list_label, False)
    X_yangben, Y_yangben = get_data_from_excel(df_yangben_environment, yangben_row_size, yangben_colum_size,
                                               list_fields_names, list_label, True)

    # 数据前处理
    # (1)数据标准化
    sc = dpdCL.dataprocessing_first_getStandardScaler(X_total)
    X_total_std = dpdCL.dataprocessing_second_StandardScaler_transform(sc, X_total)
    X_yangben_std = dpdCL.dataprocessing_second_StandardScaler_transform(sc, X_yangben)
    # (2)样本划分
    X_train, X_test, Y_train, Y_test = dpdCL.dataprocessing_third_split(X_yangben_std, Y_yangben, 0.3, 0)

    # (3)交叉验证方式
    n_splits = 10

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
        fitnessCurve, para = OACtl.woa(optimalizing_WOA_RF, dim=2, whale_num=40, max_iter=150,
                                       LB=np.array([30, 2]),
                                       UB=np.array([1000, 30])).opt()
        print('best_x is ', str(para[0]), str(para[1]))
        end_time = datetime.datetime.now()
        # 耗时记录
        if flag_recordtime:
            time_dif = get_timedif_seconds(start_time, end_time)
            writeMessage("最优参数调试时间耗时(s)："+str(time_dif), "outputs/" + modelNmae + "_优化器参数调试结果.txt")
        n_estimators_optimal, max_depth_optimal = int(para[0]), int(para[1])
        # 记录最优参数/////////////////////////////
        str_para_vary = str(n_estimators_optimal) + "_" + str(max_depth_optimal)
        plt.plot(fitnessCurve, linewidth='0.5')
        plt.show()

    # //////////////////////////////////////////////////////////////////////////////////

    if flag_evaluation:
        # 获取模型
        model = aimCL.get_Trained_RF_GridSearch(X_train, Y_train, n_estimators_optimal, max_depth_optimal, n_splits)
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
    if flag_Defalt:
        # 获取默认模型
        model = aimCL.get_SVC_GridSearch()
        # 模型拟合
        model.fit(X_train, Y_train.ravel())
        # 模型后处理
        post_date_processing(model, modelNmae, X_test, Y_test, X_yangben_std, Y_yangben, X_total_std, str_para_vary,
                             flagSimle, df_totalyangben_environment)


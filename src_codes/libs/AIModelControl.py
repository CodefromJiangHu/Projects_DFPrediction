# -*- coding: utf-8 -*-
"""
# 训练模型的方法，返回相应的模型
"""

# <editor-fold desc="常见包与模型训练需要的包导入">
# 常见库
import pandas as pd
import numpy as np
import math
from pandas import read_csv
import matplotlib.pyplot as plt

# keras 库用于构建模型的常用库
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow import keras
from tensorflow.keras import layers
# 模型训练使用的库

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense
# from tensorflow.keras.layers import LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
# SVC 模型相关包
from sklearn.svm import SVC,SVR
from openpyxl import Workbook
from sklearn.metrics import roc_curve, auc  ###计算roc和auc
from ROC_Fig import acu_curve
# Logistic 模型相关包
from sklearn import linear_model, datasets
from sklearn.linear_model import LogisticRegression
# XGBoost 模型相关包
import xgboost as xgb
# RandomForest 模型相关包
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier,RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import accuracy_score  # 准确率
from sklearn import metrics
from xgboost.sklearn import XGBClassifier, XGBRegressor

from sklearn.model_selection import (TimeSeriesSplit, KFold, ShuffleSplit,
                                     StratifiedKFold, GroupShuffleSplit,
                                     GroupKFold, StratifiedShuffleSplit)
from CrossValidation_Plot_Fig import get_groups
from sklearn.model_selection import GridSearchCV
# MLP模型
from sklearn.neural_network import MLPRegressor

# </editor-fold>

# <editor-fold desc="LSTM模型">
# convert an array of values into a dataset matrix
def LSTM_create_dataset(dataset):  # 后一个数据和前look_back个数据有关系
    data = []
    for i in range(len(dataset)):
        a = dataset[i]
        data.append(a)  # .apeend方法追加元素
    return np.array(data)  # 生成输入数据和输出数据


def LSTM_getScaler(input_np_array):
    # normalize the dataset
    scaler = MinMaxScaler(feature_range=(0, 1))  # 归一化0-1
    dataset = scaler.fit_transform(input_np_array)
    return scaler, dataset


def LSTM_inverse_Scaler(input_scaler, standardedMatrix):
    m = standardedMatrix.shape[1]
    standarded_Matrix = standardedMatrix
    inverse_standarded_Matrix = input_scaler.inverse_transform(standarded_Matrix)
    inverse_total_Y = inverse_standarded_Matrix[:, m - 1:]
    return inverse_standarded_Matrix, inverse_total_Y


def LSTM_conver_into_input_form(X_matrix, steps):
    trainX = np.reshape(X_matrix, (X_matrix.shape[0], steps, X_matrix.shape[1]))
    return trainX


def LSTM_trainModel(X_train, Y_train, input_epochs, steps):
    row, colum = X_train.shape
    trainX = X_train  # 训练输入输出
    trainY = Y_train  # 测试输入输出
    # reshape input to be [samples, time steps, features] #注意转化数据维数
    trainX = np.reshape(trainX, (trainX.shape[0], steps, trainX.shape[1]))
    # 建立LSTM模型
    model = Sequential()
    model.add(LSTM(11, input_length=steps, input_dim=colum))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='mean_squared_error', optimizer='adam')  # 评价函数mse，优化器adam
    model.fit(trainX, trainY, epochs=input_epochs, batch_size=1, verbose=2)  # 10次迭代
    return model


def LSTM_readCSVAsArray(CSV_FilePath):
    # 读取数据
    # data = read_csv('data_multi.csv')  # csv文件 n*(m+1) ,n代表样本数，反应时间序列，2维数据,m个特征，最后一列为标签
    data = read_csv(CSV_FilePath)  # csv文件 n*(m+1) ,n代表样本数，反应时间序列，2维数据,m个特征，最后一列为标签
    dataset_ini = data.values;
    dataset_ini = np.array(dataset_ini.astype('float32'))  # 将数据转化为32位浮点型，防止0数据
    return dataset_ini

def LSTM_ROC_Parameters_Cal(Y_test, prepro):
    # ROC曲线
    # y真实prob预测
    acu_curve(Y_test, prepro[:, 0])
    # 输出ROC坐标
    fpr, tpr, threshold = roc_curve(Y_test, prepro[:, 0])  ###计算真阳性率和假阳性率
    roc_auc = auc(fpr, tpr)  ###计算auc的值
    TEMLIST = np.zeros(shape=[len(fpr), 3], dtype='float32')
    TEMLIST[:, 0] = fpr
    TEMLIST[:, 1] = tpr
    TEMLIST[:, 2] = threshold
    save(TEMLIST, "ROC_resuts.xlsx")
    return fpr, tpr, roc_auc


# 构建动静特征项结合的lstm模型，用于泥石流的动态危险性预测
def get_lstm_for_static_and_dynamic_feature(ipt_param,lstm_stepts,lstm_dims,static_dims):
    # 超参参数表
    param = {
        "num_units_lstm": int(11),
        # lstm层units 的数量
        "num_dense_layer1": int(64),
        # 静动特征结合部分，全连接层1的隐藏神经元数量
        "num_dense_layer2": int(16),
        # 静动特征结合部分，全连接层1的隐藏神经元数量
        "num_dense_layer3": int(16),
        # 静动特征结合部分，全连接层2的隐藏神经元数量
        "activate_dense_layers": "relu" # 全连接层的特征 tanh relu
        }  # 参数表
    param = ipt_param

    # 声明输入特征的数据结构
    dynamic_input = Input(shape=(lstm_stepts, lstm_dims), dtype='float32', name='dynamic_input')
    static_input = Input(shape=(static_dims), dtype='float32', name='static_input')
    # lstm部分构建，用于提取降雨时序序列中的特征
    x = layers.LSTM(units=param["num_units_lstm"], activation='tanh')(dynamic_input)
    # 添加全连接层，输出维度为1，用于表征从降雨序列中提取到一个综合特征来表征降雨阈值
    x = layers.Dense(16, activation='sigmoid')(x)
    # # 一维化，为全连接层做准备
    # x = layers.Flatten()(x)
    # 特征拼接
    x = layers.concatenate([x, static_input])
    # 添加全连接层01，激活函数为relu
    x = layers.Dense(param["num_dense_layer1"], activation='relu')(x)
    x = layers.Dropout(0.5)(x) # 泛化，避免过拟合
    # 添加全连接层02，激活函数为relu
    x = layers.Dense(param["num_dense_layer2"], activation='relu')(x)
    # x = layers.Dropout(0.5)(x)  # 泛化，避免过拟合
    # 分类层03 the layer03 outputing the features extracted from the rainfall sequence
    # output = layers.Dense(1, activation='sigmoid')(x)
    output = layers.Dense(2, activation='softmax')(x)
    model = Model(inputs=[dynamic_input, static_input], outputs=[output])
    # model.compile(loss='mean_squared_error', optimizer='adam')  # 评价函数mse，优化器adam
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=["acc"])  # 评价函数mse，优化器adam #用数字编码时，损失函数用这个
    return model


def get_Trained_lstm_for_static_and_dynamic_feature(X_train_dynamic, X_train_static, Y_train_static,
                                                    ipt_param_optimal, lstm_stepts, lstm_dims, static_dims, input_epochs):
    # 超参参数表
    param = {
        "num_units_lstm": int(11),
        # lstm层units 的数量
        "num_dense_layer1": int(128),
        # 静动特征结合部分，全连接层1的隐藏神经元数量
        "num_dense_layer2": int(32),
        # 静动特征结合部分，全连接层2的隐藏神经元数量
        "activate_dense_layers": "relu" # 全连接层的特征 tanh relu
        }  # 参数表
    param = ipt_param_optimal
    # 依据超参获取构建的模型
    model = get_lstm_for_static_and_dynamic_feature(param, lstm_stepts, lstm_dims, static_dims)
    # input_epochs = 10
    model.fit([X_train_dynamic, X_train_static], Y_train_static, epochs=input_epochs, verbose=2)  # 10次迭代
    best_model = model
    return best_model

# 构建动静特征项结合的lstm模型，用于泥石流的动态危险性预测
def get_lstm_for_static_and_dynamic_gsd(ipt_param,lstm_stepts,lstm_dims,static_dims):
    # 超参参数表
    param = {
        "num_units_lstm": int(11),
        # lstm层units 的数量
        "num_dense_layer1": int(64),
        # 静动特征结合部分，全连接层1的隐藏神经元数量
        "num_dense_layer2": int(16),
        # 静动特征结合部分，全连接层1的隐藏神经元数量
        "num_dense_layer3": int(16),
        # 静动特征结合部分，全连接层2的隐藏神经元数量
        "activate_dense_layers": "relu" # 全连接层的特征 tanh relu
        }  # 参数表
    param = ipt_param
    # 声明输入特征的数据结构
    dynamic_input = Input(shape=(lstm_stepts, lstm_dims), dtype='float32', name='dynamic_input')
    static_input = Input(shape=(static_dims), dtype='float32', name='static_input')
    # lstm部分构建，用于提取降雨时序序列中的特征
    x = layers.LSTM(units=param["num_units_lstm"], activation='tanh')(dynamic_input)
    # 添加全连接层，输出维度为1，用于表征从降雨序列中提取到一个综合特征来表征降雨阈值
    x = layers.Dense(16, activation='sigmoid')(x)
    # # 一维化，为全连接层做准备
    # x = layers.Flatten()(x)
    # 特征拼接
    x = layers.concatenate([x, static_input])
    # 添加全连接层01，激活函数为relu
    x = layers.Dense(param["num_dense_layer1"], activation='relu')(x)
    x = layers.Dropout(0.5)(x) # 泛化，避免过拟合
    # 添加全连接层02，激活函数为relu
    x = layers.Dense(param["num_dense_layer2"], activation='relu')(x)
    # x = layers.Dropout(0.5)(x)  # 泛化，避免过拟合
    # 分类层03 the layer03 outputing the features extracted from the rainfall sequence
    output = layers.Dense(1, activation='sigmoid')(x)
    # output = layers.Dense(2, activation='softmax')(x) # #用数字编码时，输出层激活函数用这个，输出结果符合概率特征
    model = Model(inputs=[dynamic_input, static_input], outputs=[output])
    model.compile(loss='mean_squared_error', optimizer='adam')  # 评价函数mse，优化器adam
    # model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=["acc"])  #  优化器adam #用数字编码时，损失函数用这个
    return model


def get_Trained_lstm_for_static_and_dynamic_gsd(X_train_dynamic, X_train_static, Y_train_static,
                                                    ipt_param_optimal, lstm_stepts, lstm_dims, static_dims, input_epochs):
    # 超参参数表
    param = {
        "num_units_lstm": int(11),
        # lstm层units 的数量
        "num_dense_layer1": int(128),
        # 静动特征结合部分，全连接层1的隐藏神经元数量
        "num_dense_layer2": int(32),
        # 静动特征结合部分，全连接层2的隐藏神经元数量
        "activate_dense_layers": "relu" # 全连接层的特征 tanh relu
        }  # 参数表
    param = ipt_param_optimal
    # 依据超参获取构建的模型
    model = get_lstm_for_static_and_dynamic_gsd(param, lstm_stepts, lstm_dims, static_dims)
    # input_epochs = 10
    model.fit([X_train_dynamic, X_train_static], Y_train_static, epochs=input_epochs, verbose=2)  # 10次迭代
    best_model = model
    return best_model
# </editor-fold>

# <editor-fold desc="SVC模型">

def SVC_trainModel(X_train, Y_train):
    # 4. 训练SVC模型
    svcmodel = SVC(C=0.8, kernel='linear', decision_function_shape='ovo', probability=True)
    svcmodel.fit(X_train, Y_train)
    return svcmodel
def get_SVC_trainModel(_c,_gamma,_kernel,_decision_function_shape):
    # 4. 训练SVC模型
    # svcmodel = SVC(C=0.8, kernel='linear', decision_function_shape='ovo', probability=True)
    svcmodel = SVC(C=_c, kernel=_kernel, decision_function_shape=_decision_function_shape, probability=True, gamma=_gamma)
    return svcmodel
def get_SVC_GridSearch():
    # 4. 训练SVC模型
    # svcmodel = SVC(C=0.8, kernel='linear', decision_function_shape='ovo', probability=True)
    svcmodel = SVC(probability=True, kernel="rbf")
    return svcmodel

def get_Trained_SVC_GridSearch(X_train, Y_train, c, gamma, n_splits):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    # c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    cv = StratifiedShuffleSplit
    # n_splits = 10
    this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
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
    model = get_SVC_GridSearch()
    # gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc = GridSearchCV(model, param_grid=param)  # 交叉验证

    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    # Y_prob = best_model.predict(X_test)
    # mse = mean_squared_error(Y_test, Y_prob)
    # num = num + 1
    # print(str(num_))
    # print('best_c:', c, '   ', 'best_gamma:', gamma)
    # print('mean_squared_error: ', mse)
    return best_model


def get_SVR_GridSearch_regressor():
    # 4. 训练SVC模型
    # svcmodel = SVC(C=0.8, kernel='linear', decision_function_shape='ovo', probability=True)
    svcmodel = SVR()
    return svcmodel

def get_Trained_SVR_GridSearch_regressor(X_train, Y_train, c, gamma):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    # c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    # cv = StratifiedShuffleSplit
    # n_splits = 10
    # this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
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
        # "probability": [False],
        # 取值范围为：(0,1]
        # "decision_function_shape": ["ovo"],
        # 原始的SVM只适用于二分类问题，如果要将其扩展到多类分类，就要采取一定的融合策略，这里提供了三种选择。
        # ‘ovo’ 一对一，为one v one，即将类别两两之间进行划分，用二分类的方法模拟多分类的结果，决策所使用的返回的是（样本数，类别数*(类别数-1)/2）；
        # ‘ovr’ 一对多，为one v rest，即一个类别与其他类别进行划分，返回的是(样本数，类别数)，或者None，就是不采用任何融合策略。
        # 默认是ovr，因为此种效果要比oro略好一点。
        "gamma": [gamma]}  # 参数表
    model = get_SVR_GridSearch_regressor()
    # gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc = GridSearchCV(model, param_grid=param)  # 交叉验证

    gc.fit(X_train, Y_train.ravel())
    # gc.fit(X_train, Y_train)
    best_model = gc.best_estimator_
    # Y_prob = best_model.predict(X_test)
    # mse = mean_squared_error(Y_test, Y_prob)
    # num = num + 1
    # print(str(num_))
    # print('best_c:', c, '   ', 'best_gamma:', gamma)
    # print('mean_squared_error: ', mse)
    return best_model

# </editor-fold>

# <editor-fold desc="RandomForest模型相关的函数">
def randomForest_TrainModel(X_train, Y_train):
    model = RandomForestClassifier()
    model.fit(X_train, Y_train)
    print(model.feature_importances_)
    return model
def get_randomForest_trainModel(min_samples_split, _max_depth, _n_estimators,_min_samples_leaf):
    # criterion’ = ‘gini   max_depth’ = 18  n_estimators’ = 250  oob_score’ = True
    # model = RandomForestClassifier(criterion="gini", max_depth= 16, n_estimators=100, noob_score=True)
    # model = RandomForestClassifier(criterion=_criterion, max_depth=_max_depth, n_estimators=_n_estimators, noob_score=True)
    model = RandomForestClassifier(max_depth=_max_depth, n_estimators=_n_estimators,min_samples_leaf = _min_samples_leaf, min_samples_split = min_samples_split)
    return model
def get_randomForest_GridSearch():
    model = RandomForestClassifier()
    return model
def get_randomForest_GridSearch__Regressor():
    model = RandomForestRegressor()
    return model
def get_Trained_RF_GridSearch(X_train, Y_train,  n_estimators_optimal, max_depth_optimal, n_splits):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    # c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    cv = StratifiedShuffleSplit
    # n_splits = 10
    this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 设置搜索方式

    # 设置搜索方式
    param = {
        "n_estimators": [n_estimators_optimal],
        "max_depth": [max_depth_optimal],
        "min_samples_split": [2],
        "min_samples_leaf": [15]}  # 参数表
    # 模型声明
    model = get_randomForest_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    # Y_prob = best_model.predict(X_test)
    # mse = mean_squared_error(Y_test, Y_prob)
    # num = num + 1
    # print(str(num_))
    # print('best_c:', c, '   ', 'best_gamma:', gamma)
    # print('mean_squared_error: ', mse)
    return best_model

def get_Trained_RF_GridSearch_Regressor(X_train, Y_train,  n_estimators_optimal, max_depth_optimal):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    # c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    # cv = StratifiedShuffleSplit
    # n_splits = 10
    # this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 设置搜索方式

    # 设置搜索方式
    param = {
        "n_estimators": [n_estimators_optimal],
        "max_depth": [max_depth_optimal],
        "min_samples_split": [2],
        "min_samples_leaf": [15]}  # 参数表
    # 模型声明
    model = get_randomForest_GridSearch__Regressor()
    gc = GridSearchCV(model, param_grid=param)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    return best_model

def get_logisticRegression_GridSearch():
    model = LogisticRegression()
    return model
def get_Trained_LR_GridSearch(X_train, Y_train,  C_optimal, n_splits):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # 交叉验证方式
    cv = StratifiedShuffleSplit
    this_cv = cv(n_splits=n_splits, random_state=6)
    # 设置搜索方式
    param = {
        # "penalty": ["l2"],
        "solver": ["liblinear"],
        "C": [C_optimal]
        }  # 参数表

    # 模型声明
    model = get_logisticRegression_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    return best_model

def get_MLP_GridSearch():
    model = MLPClassifier()
    return model
def get_Trained_MLP_GridSearch(X_train, Y_train,  num_cells_layer1, num_cells_layer2,n_splits):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # 交叉验证方式
    cv = StratifiedShuffleSplit
    this_cv = cv(n_splits=n_splits, random_state=6)
    # 设置搜索方式
    param = {
        "activation" : ["logistic", "tanh", "relu"],
        "max_iter" : [10000],
        "hidden_layer_sizes" : [(num_cells_layer1,num_cells_layer2)]}  # 参数表
    # 模型声明
    model = get_MLP_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    print("GridSearch 最优参数为：", gc.best_params_)
    return best_model

def get_gradientTreeBoosting_GridSearch():
    model = GradientBoostingClassifier()
    return model
def get_Trained_GTB_GridSearch(X_train, Y_train,  n_estimators_optimal, max_depth_optimal,learning_rate, n_splits):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # 交叉验证方式
    cv = StratifiedShuffleSplit
    # n_splits = 10
    this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 设置搜索方式

    # 设置搜索方式
    param = {
        "n_estimators": [n_estimators_optimal],
        "max_depth": [max_depth_optimal],
        "subsample": [0.8],
        "learning_rate": [learning_rate]}  # 参数表

    # 模型声明
    model = get_gradientTreeBoosting_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    return best_model
# </editor-fold>
# <editor-fold desc="LogisticRegression模型相关的函数">
def logis_TrainModel(X_train, Y_train):
    logreg = linear_model.LogisticRegression(C=1e5)
    logreg.fit(X_train, Y_train)
    return logreg
def get_logis_trainModel(X_train, Y_train):
    logreg = linear_model.LogisticRegression(C=1e5)
    logreg.fit(X_train, Y_train)
    return logreg

# <editor-fold desc="MLP模型">
def get_MLP_GridSearch_regressor():
    # 4. 训练SVC模型
    # svcmodel = SVC(C=0.8, kernel='linear', decision_function_shape='ovo', probability=True)
    mlp_model = MLPRegressor(random_state=1, max_iter=500)
    return mlp_model
def get_Trained_MLP_GridSearch_regressor_using_param(X_train, Y_train,ipt_param):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''

    # 设置搜索方式
    param = {
        "hidden_layer_sizes": [(32,16)], # activation='relu',max_iter=5000
        "activation": ['relu'],
        "learning_rate": ['constant'],
        "max_iter": [5000],
        "solver": ["sgd"], # ’sgd’ "adam" hidden_layer_sizes
        # ‘adam’ refers to a stochastic gradient-based optimizer proposed by Kingma, Diederik, and Jimmy Ba
        "alpha": [0.0001],
        # float, default=0.0001
        # Strength of the L2 regularization term. The L2 regularization term is divided by the sample size when added to the loss.
        "early_stopping": [True]}  # 参数表
    param = ipt_param
    model = get_MLP_GridSearch_regressor()
    gc = GridSearchCV(model, param_grid=param)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    return best_model
def get_Trained_MLP_GridSearch_regressor(X_train, Y_train,num_one,num_two):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''

    # 设置搜索方式
    param = {
        "hidden_layer_sizes": [(num_one,num_two)], # activation='relu',max_iter=5000
        "activation": ['relu'],
        "learning_rate": ['constant'],
        "max_iter": [5000],
        "solver": ["sgd"], # ’sgd’ "adam" hidden_layer_sizes
        # ‘adam’ refers to a stochastic gradient-based optimizer proposed by Kingma, Diederik, and Jimmy Ba
        "alpha": [0.0001],
        # float, default=0.0001
        # Strength of the L2 regularization term. The L2 regularization term is divided by the sample size when added to the loss.
        "early_stopping": [True]}  # 参数表
    model = get_MLP_GridSearch_regressor()
    gc = GridSearchCV(model, param_grid=param)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    return best_model

# </editor-fold>

# <editor-fold desc="XGBoost模型后处理函数">
def get_xgboost_GridSearch():
    # 设置参数
    model = XGBClassifier(objective='binary:logistic')
    # 训练
    return model
def get_Trained_XGB_GridSearch(X_train, Y_train,  n_estimators_optimal, max_depth_optimal, learning_rate_optimal, n_splits):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    # c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    cv = StratifiedShuffleSplit
    # n_splits = 10
    this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 设置搜索方式

    param = {
        "n_estimators": [n_estimators_optimal],
        # max_depth 树的深度越大，则对数据的拟合程度越高（过拟合程度也越高）。即该参数也是控制过拟合 通常取值：3-10
        "max_depth": [max_depth_optimal],

        # 以下为防治过拟合的参数
        # subsample 用于训练模型的子样本占整个样本集合的比例。如果设置为0.5则意味着XGBoost将随机的从整个样本集合中抽取出50%的子样本建立树模型，这能够防止过拟合。
        # 取值范围为：(0,1]
        "subsample": [0.8],
        # min_child_weight 孩子节点中最小的样本权重和。如果一个叶子节点的样本权重和小于min_child_weight则拆分过程结束。在现行回归模型中，这个参数是指建立每个模型所需要的最小样本数。
        # 该成熟越大算法越conservative。即调大这个参数能够控制过拟合。取值范围为: [0,∞]
        "learning_rate": [learning_rate_optimal]}  # 参数表

    # 模型声明
    model = get_xgboost_GridSearch()
    gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    # Y_prob = best_model.predict(X_test)
    # mse = mean_squared_error(Y_test, Y_prob)
    # num = num + 1
    # print(str(num_))
    # print('best_c:', c, '   ', 'best_gamma:', gamma)
    # print('mean_squared_error: ', mse)
    return best_model

def get_xgboost_GridSearch_Regressor():
    # 设置参数
    # model = XGBClassifier(objective='binary:logistic')
    model = XGBRegressor()
    # 训练
    return model
def get_Trained_XGB_GridSearch_Regressor(X_train, Y_train,  n_estimators_optimal, max_depth_optimal, learning_rate_optimal, ):
    '''
    This function has plenty of local minimum, with strong shocks
    global minimum at (0,0) with value 0
    '''
    # c is x1, gamma is x2
    # c, gamma = p
    # 获取SVC 模型

    # 交叉验证方式
    # cv = StratifiedShuffleSplit
    # n_splits = 10
    # this_cv = cv(n_splits=n_splits, random_state=6)
    # this_cv =cv
    # percentiles_classes = [0.5, 0.5]
    # 拟划分的组数
    # num_groups = 5
    # groups = get_groups(len(X_train), num_groups)
    # 设置搜索方式

    param = {
        "n_estimators": [n_estimators_optimal],
        # max_depth 树的深度越大，则对数据的拟合程度越高（过拟合程度也越高）。即该参数也是控制过拟合 通常取值：3-10
        "max_depth": [max_depth_optimal],

        # 以下为防治过拟合的参数
        # subsample 用于训练模型的子样本占整个样本集合的比例。如果设置为0.5则意味着XGBoost将随机的从整个样本集合中抽取出50%的子样本建立树模型，这能够防止过拟合。
        # 取值范围为：(0,1]
        "subsample": [0.5],
        # min_child_weight 孩子节点中最小的样本权重和。如果一个叶子节点的样本权重和小于min_child_weight则拆分过程结束。在现行回归模型中，这个参数是指建立每个模型所需要的最小样本数。
        # 默认值为1,。值越大，越容易欠拟合；值越小，越容易过拟合（值较大时，避免模型学习到局部的特殊样本）
        "min_child_weight": [0.5],
        "reg_alpha": [0.5],
        "reg_lambda": [0.5],
        "early_stopping_rounds": [10],
        # 该成熟越大算法越conservative。即调大这个参数能够控制过拟合。取值范围为: [0,∞]
        "learning_rate": [learning_rate_optimal]}  # 参数表

    # 模型声明
    model = get_xgboost_GridSearch_Regressor()
    # gc = GridSearchCV(model, param_grid=param, cv=this_cv)  # 交叉验证
    gc = GridSearchCV(model, param_grid=param)  # 交叉验证
    gc.fit(X_train, Y_train.ravel())
    best_model = gc.best_estimator_
    # Y_prob = best_model.predict(X_test)
    # mse = mean_squared_error(Y_test, Y_prob)
    # num = num + 1
    # print(str(num_))
    # print('best_c:', c, '   ', 'best_gamma:', gamma)
    # print('mean_squared_error: ', mse)
    return best_model



def xgboost_TrainModel(X_train, Y_train):
    # 算法参数
    params = {
        'booster': 'gbtree',
        'objective': 'binary:logistic',
        'num_class': 3,
        'gamma': 0.1,
        'max_depth': 6,
        'lambda': 2,
        'subsample': 0.7,
        'colsample_bytree': 0.7,
        'min_child_weight': 3,
        'slient': 1,
        'eta': 0.1,
        'seed': 1000,
        'nthread': 4,
    }
    plst = params.items()
    # 生成数据集格式
    dtrain = xgb.DMatrix(X_train, Y_train)
    num_rounds = 500
    # xgboost模型训练
    model = xgb.train(list(plst), dtrain, num_rounds)
    return model

def xgboost_TrainModel_Classifier(X_train, Y_train):
    # 设置参数
    m_class = xgb.XGBClassifier(
        learning_rate=0.1,
        n_estimators=1000,
        max_depth=5,
        gamma=0,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='binary:logistic',
        nthread=4,
        seed=27)
    # 训练
    m_class.fit(X_train, Y_train)
    return m_class

def get_xgboost_trainModel(_subsample, _max_depth, _n_estimators,_learning_rate):
    # 设置参数
    m_class = XGBClassifier(
        # learning_rate=0.1,
        # n_estimators=1000,
        # max_depth=5,
        learning_rate=_learning_rate,
        n_estimators=_n_estimators,
        max_depth=_max_depth,
        gamma=0.2,
        subsample=_subsample,
        colsample_bytree=1,
        # 与精度无关的参数
        objective='binary:logistic',
        nthread=4,
        # silent=0,
        silent=1,
        seed=6)
    # 训练
    return m_class


def xgboost_ROC_Parameters_Cal(Y_test, prepro):
    # ROC曲线
    # y真实prob预测
    accuracy = metrics.roc_auc_score(Y_test, prepro)
    print("验证集预测精度为："+str(accuracy))

    # 输出ROC坐标
    #ROC曲线绘制
    acu_curve(Y_test, prepro)
    fpr, tpr, threshold = roc_curve(Y_test, prepro)  ###计算真阳性率和假阳性率
    roc_auc = auc(fpr, tpr)  ###计算auc的值
    TEMLIST = np.zeros(shape=[len(fpr), 3], dtype='float32')
    TEMLIST[:, 0] = fpr
    TEMLIST[:, 1] = tpr
    TEMLIST[:, 2] = threshold
    save(TEMLIST, "XGBoost_ROC_resuts.xlsx")
    return fpr, tpr, roc_auc



# </editor-fold>

# <editor-fold desc="常见的模型后处理函数">

# save(TEMLIST, "ROC_resuts.xlsx")
# numpy的数组保存为excel
def save(data, path):
    wb = Workbook()
    ws = wb.active # 激活 worksheet
    [h, l] = data.shape  # h为行数，l为列数
    for i in range(h):
        row = []
        for j in range(l):
            row.append(data[i, j])
        ws.append(row)
    wb.save(path)
#Y_test 为真实的标签 0/1
# prepro 为预测的概率 0-1
def ROC_Parameters_Cal(Y_test, prepro):
    # ROC曲线
    # y真实prob预测
    acu_curve(Y_test, prepro)
    # 输出ROC坐标
    fpr, tpr, threshold = roc_curve(Y_test, prepro)  ###计算真阳性率和假阳性率
    roc_auc = auc(fpr, tpr)  ###计算auc的值
    TEMLIST = np.zeros(shape=[len(fpr), 3], dtype='float32')
    TEMLIST[:, 0] = fpr
    TEMLIST[:, 1] = tpr
    TEMLIST[:, 2] = threshold
    save(TEMLIST, "ROC_resuts.xlsx")
    return fpr, tpr, roc_auc

# </editor-fold>

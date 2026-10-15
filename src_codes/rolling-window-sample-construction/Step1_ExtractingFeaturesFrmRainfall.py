import sys
sys.path.append("../0_PythonPackage_JH")
import pandas as pd
import numpy as np
from pandas import DataFrame

# 执行tsfresh相关的库
import matplotlib.pylab as plt
from tsfresh import extract_features, extract_relevant_features, select_features
from tsfresh.utilities.dataframe_functions import impute
from tsfresh.utilities.dataframe_functions import roll_time_series
from tsfresh.feature_extraction import ComprehensiveFCParameters
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tsfresh.examples import robot_execution_failures

# 提取前期降雨量需要的库
from glob import glob
from DataControlTIFF import readTif
import os
import ExcelControl as excelCtl
import DateControl as ctldate

# 1. 获取降雨事件中间状态
def run_obtain_inter_state_frm_rainfall(ipt_excelPath, opt_excelPath, list_heads_oldExcel,flag_use_filedName,flag_use_value):
    # 1. 读取excel
    ini_yangben_hazard_rain = pd.read_excel(ipt_excelPath)
    yangben_hazard_rain = ini_yangben_hazard_rain[ini_yangben_hazard_rain[flag_use_filedName]==flag_use_value]
    # 2. 创建新的excel用于存储结果
    # 编号，沟名，英文名，泥石流暴发时间，降雨历时，平均雨强，降雨量字符串，泥石流发生标签
    #
    df = pd.DataFrame(
        {'id':[],'time':[],'rainfall_h':[],'流域编号': [], '沟名': [], '英文名': [], '泥石流暴发时刻': [], '降雨历时': [],
         '平均雨强': [], '降雨量字符串': [], '泥石流发生标签': [],"rainfall_index":[]})
    df.to_excel(opt_excelPath)
    # 读取新的excel
    new_yangben_hazard_rain = pd.read_excel(opt_excelPath)
    # 新excel的行索引
    index_newe_excel = 0

    # 3.遍历excel，将降雨量字符串按“,”转换为数组
    for index, row in yangben_hazard_rain.iterrows():
        #4. read the data in the rows of DF
        # 读取该行降雨量字符串
        tem_rainStr = str(yangben_hazard_rain.loc[index, list_heads_oldExcel[6]])
        # 降雨量字符串 转化 为数组
        tem_rainlist = tem_rainStr.split(",")
        # 获取泥石流暴发索引
        tem_index = int(yangben_hazard_rain.loc[index, list_heads_oldExcel[5]])
        # 新excel的降雨时间戳和id
        tem_id = yangben_hazard_rain.loc[index, list_heads_oldExcel[0]]
        tem_time = 0  # 时间顺序初始化
        # 其他信息
        tem_code = yangben_hazard_rain.loc[index, list_heads_oldExcel[1]]
        # 提取纯编号
        tem_codelist = tem_code.split("_")
        tem_code = tem_codelist[0]
        # 泥石流名字 发生时间
        tem_gullyname = yangben_hazard_rain.loc[index, list_heads_oldExcel[2]]
        tem_engname = yangben_hazard_rain.loc[index, list_heads_oldExcel[3]]
        tem_dfoccurtime = yangben_hazard_rain.loc[index, list_heads_oldExcel[4]]

        # 遍历降雨量数组，在泥石流暴发索引处停止遍历
        # 雨量字符串
        tem_rainStr_new = ""
        tem_rainfall_index = ""
        rem_rainAccu = 0
        tem_D = 0
        tem_I = 0
        tem_rainfall_h = 0.0
        falg_df_occur = False
        for i in range(len(tem_rainlist)):
            # 当前记录行在新excel的索引
            index_newe_excel = index_newe_excel + 1
            # 计算降雨事件过程中的累积降雨量
            tem_rainfall_h = tem_rainlist[i]
            if (i == 0):
                tem_rainStr_new = tem_rainlist[i]
                rem_rainAccu = float(tem_rainlist[i])
            else:
                tem_rainStr_new = tem_rainStr_new + "," + tem_rainlist[i]
                rem_rainAccu = rem_rainAccu + float(tem_rainlist[i])

            if i == tem_index:
                falg_df_occur = True

            # 计算time
            tem_time = i
            # 计算降雨历时
            tem_D = i + 1
            # 计算平均雨强
            tem_I = rem_rainAccu / tem_D
            # 编号，沟名，英文名，泥石流暴发时刻，降雨历时，平均雨强，降雨量字符串，泥石流发生标签
            tem_rainfall_index = "("+str(tem_id)+", "+str(tem_time)+")"
            # 数据写入新的excel
            new_yangben_hazard_rain.loc[index_newe_excel] = [index_newe_excel,tem_id,tem_time,tem_rainfall_h, tem_code, tem_gullyname, tem_engname,
                                                             tem_dfoccurtime, tem_D, tem_I, tem_rainStr_new,
                                                             falg_df_occur,tem_rainfall_index]
            # 跳出循环
            if falg_df_occur:
                break
    # excel 保存
    DataFrame(new_yangben_hazard_rain).to_excel(opt_excelPath, sheet_name='样本_降雨事件拆分',
                                                index=False, header=True)
    # 提示
    print("样本处理完成！，详细查看文件："+opt_excelPath)

# 2.1. 降雨事件特征提取(全特征提取与特征选择)
def run_rooled_time_series_data_simple(excel_filePath,sublist_fieldsName):
    # 读取excel
    df_total = pd.read_excel(excel_filePath)
    # 提取子df
    df_rainfall_series = df_total.loc[:, sublist_fieldsName]
    # 提取泥石流发生的标签
    # from tsfresh import extract_relevant_features

    # 1. 时间序列的的滚动化记录生成
    df_rolled = roll_time_series(df_rainfall_series, column_id=sublist_fieldsName[0], column_sort=sublist_fieldsName[1])
    # 2. 根据df数据字框架提取特征
    extracted_features = extract_features(df_rolled, column_id=sublist_fieldsName[0], column_sort=sublist_fieldsName[1])
    impute(extracted_features) # 替换无值参数
    # y = np.array(df["y"].tolist())
    list_y = np.array(df_total[label_fieldName].tolist())
    features_filtered = select_features(extracted_features, list_y)

    # 2. 降雨特征输出
    # excel 保存
    DataFrame(features_filtered).to_excel(opt_excel_filePath, sheet_name='rainfall_features_frm_tsfresh',
                                                index=False, header=True)
    # 提示
    print("样本处理完成！，详细查看文件：" + opt_excel_filePath)

# 2.2. 根据赵岩的研究，提取降雨事件特征
def run_rooled_time_series_data_according_ZhaoYan(excel_filePath,sublist_fieldsName):
    # 读取excel
    df_total = pd.read_excel(excel_filePath)
    # 提取子df
    df_rainfall_series = df_total.loc[:, sublist_fieldsName]
    # 提取泥石流发生的标签
    # from tsfresh import extract_relevant_features
    # 0. 需要提取的降雨序列特征
    param_cwt = [{"widths": tuple([2,5,10,20]), "coeff":0, "w":20}]
    fc_parameters_triggering_debrisflow = {"abs_energy": None,
                                           "sum_values": None,
                                           "approximate_entropy": [{"m": 2, "r": 0.3}],
                                           "cwt_coefficients": param_cwt,
                                           "autocorrelation": [{'lag': 1}],
                                           "change_quantiles": [{"ql": 0.4, "qh": 1.0, "isabs": True, "f_agg": "var"},
                                                                {"ql": 0.0, "qh": 1.0,"isabs": True, "f_agg": "var"}]
                                           }

    kind_to_fc_parameters = {"rainfall_h": fc_parameters_triggering_debrisflow}

    # 1. 时间序列的的滚动化记录生成
    df_rolled = roll_time_series(df_rainfall_series, column_id=sublist_fieldsName[0], column_sort=sublist_fieldsName[1])
    # 2. 根据df数据字框架提取特征
    extracted_features = extract_features(df_rolled, column_id=sublist_fieldsName[0],
                                          column_sort=sublist_fieldsName[1],
                                          kind_to_fc_parameters=kind_to_fc_parameters)
    impute(extracted_features) # 替换空值为0
    # 提取index 列表并输出
    list_index = extracted_features.index
    extracted_features["rainfall_index"] = list_index.to_numpy()
    extracted_features.to_excel(opt_excel_filePath, sheet_name='rainfall_features_frm_tsfresh_zhaoyan',
                     index=False, header=True)
    df_extracted_features = pd.read_excel(opt_excel_filePath)
    # 2. 添加降雨特征
    # excel 列向拼接
    new_pad = df_total.merge(df_extracted_features, on='rainfall_index')
    # excel 保存
    new_pad.to_excel(opt_excel_filePath, sheet_name='rainfall_features_frm_tsfresh_zhaoyan',
                                                index=False, header=True)
    # 提示
    print("样本处理完成！，详细查看文件：" + opt_excel_filePath)

# 平面坐标转换为行列号索引
def xy2RowCoum_single(x,y, cellsize, x_min, y_max):
    # 行号转化
    tem_X = x
    tem_Y = y
    tem_Row = int((y_max-tem_Y)/cellsize)
    tem_Coum = int((tem_X-x_min)/cellsize)
    return tem_Row, tem_Coum
def get_precFileName(tem_preStr, dirPath, input_ID_Str):
    # Z_SURF_C_BABJ_20210601002546_P_CMPA_RT_BCCD_0P01_HOR-PRE-2021060100.tif
    dirPath = dirPath # E:\JH\4 【论文写作】\【SCI】\【2 不同来源的降雨数据对泥石流危险性预测精度的影响_凉山地区】\0_Data\3_Prec\Pre_DPS_2021\pre_box #
    ID_Str = input_ID_Str # "2021060100.tif"
    tem_preStr = tem_preStr # "Z_SURF_C_BABJ_"
    # path = r'E:\dose_data\train\20181208'
    pathrtss1 = glob(f'{dirPath}/'+tem_preStr+'*'+ID_Str+'*.tif', recursive=True)
    if len(pathrtss1)==0:
        pathrtss ="nosuchfile"
    else:
        pathrtss = pathrtss1[0]
    return pathrtss
# 从小于1小时为间隔的字符串序列中获取一小时间隔的字符串序列
def get_RainSeries_by_Hours(str_list_rainSerise,numIntervels):
    """
    str_list_rainSerise 以逗号为间隔的降雨序列字符串
    numIntervels 序列的间隔数，即半小时为间隔的话，该值为2
    """
    list_rainSerise = str_list_rainSerise.split(",")
    list_rainfall_hour = []
    for idx in range(int(len(list_rainSerise)/2)):
        rainfall_hour = 0
        for jdx in range(numIntervels):
            rainfall_hour = rainfall_hour + float(list_rainSerise[numIntervels * idx+jdx])
        list_rainfall_hour.append(str(rainfall_hour))
    return list_rainfall_hour

def GMP_precCalculation(input_T,input_day_hours,ipt_cellsize,tif_x_min,tif_x_max,ipt_effective_constant,
                        ipt_nodata_value,ipt_name_studyarea,flag_use):
    # 初始参数声明
    filePath_moniterPoints = 'input\DisastersInventory\样本_降雨事件_汶川_Ori_for_ProPre.xlsx'
    FilePath_PRC = r'input\Rainfall_GPM'
    prestr_tif = "" #20030801-S060000_0.tif
    filetype = ".tif"
    # fieldsName = ["Name", "X", "Y"]
    day_hours = input_day_hours
    hours_before = input_T  # 168 144 120 96 72 48 24
    hours_after = 24
    delta_hours = 0.5 # 半小时
    # 输入的tif基本信息
    cellsize = ipt_cellsize
    x_min = tif_x_min
    y_max = tif_x_max
    effective_constant = ipt_effective_constant
    nodata_value = ipt_nodata_value
    name_studyarea = ipt_name_studyarea

    # 1 read table to obtain the ID x y of the station startTime endTime
    # 读取监测点数据记录（筛选后的可用记录）
    ini_Df_MoniterPointsTable = pd.read_excel(filePath_moniterPoints)
    Df_MoniterPointsTable = ini_Df_MoniterPointsTable[ini_Df_MoniterPointsTable['flag_use'] == flag_use]
    # # 监测点信息转为矩阵
    # list_monitorsInfo = excelCtl.convertDFtoArray(Df_MoniterPointsTable, fieldsName)

    for index, row in Df_MoniterPointsTable.iterrows():
        StartTimeStr = str(Df_MoniterPointsTable.loc[index, "StartTime"])
        # EndTimeStr = str(Df_MoniterPointsTable.loc[index, "EndTime"])
        # OccurTimeStr = str(Df_MoniterPointsTable.loc[index, "OccurTime"])
        # 2 generate the Timeseris according to the startTime endTime
        timeList_before = ctldate.make_before_daytime_list_by_datenode_sudo(StartTimeStr, hours_before, delta_hours)
        # timeList_after = ctldate.make_after_daytime_list_by_datenode(OccurTimeStr, hours_after)

        # 3 change the X Y to the colNum and rowNum
        x_moniter = float(Df_MoniterPointsTable.loc[index, "X"])
        y_moniter = float(Df_MoniterPointsTable.loc[index, "Y"])
        rowNum, colNum = xy2RowCoum_single(x_moniter, y_moniter, cellsize, x_min, y_max)
        Df_MoniterPointsTable.loc[index, "RowNum"] = rowNum
        Df_MoniterPointsTable.loc[index, "ColNum"] = colNum

        # 4 scan the moniters points to get the precs
        preStr = ""
        afterStr = ""
        tem_flag = True # 记录是否是第一次记录降雨序列
        falg_Nodata = False
        for i in range(len(timeList_before)):
            # before
            tem_year = str(timeList_before[i])[:4]  # 2020-08-01 22:00:00
            tem_mon = str(timeList_before[i])[5:7]
            tem_day = str(timeList_before[i])[8:10]
            tem_hour = str(timeList_before[i])[11:13]
            tem_min = str(timeList_before[i])[14:16]
            input_ID_Str = tem_year + tem_mon + tem_day +"-S"+ tem_hour+tem_min ##20030801-S060000_0.tif
            input_FilePath_PRC = FilePath_PRC+"//**//"
            tem_FilePath = get_precFileName(prestr_tif, input_FilePath_PRC, input_ID_Str)
            print(index,"处理进度：",round(100*i/len(timeList_before),2),"%")
            if not os.path.exists(tem_FilePath):
                falg_Nodata = True
                # 数据缺失的处理方式
                tem_prec = nodata_value
                if tem_flag:
                    preStr = str(tem_prec)
                    # afterStr = str(dem_total_ater[rowNum, colNum])
                    tem_flag = False
                else:
                    preStr = preStr + "," + str(tem_prec)
                    # afterStr = afterStr + "," + str(dem_total_ater[rowNum, colNum])
                continue
            dem_total, dem_dataset = readTif(tem_FilePath)
            tem_prec = dem_total[rowNum, colNum]
            if tem_prec == nodata_value:
                falg_Nodata = True
            if tem_flag:
                preStr = str(dem_total[rowNum, colNum])
                # afterStr = str(dem_total_ater[rowNum, colNum])
                tem_flag = False
            else:
                preStr = preStr + "," + str(dem_total[rowNum, colNum])
                # afterStr = afterStr + "," + str(dem_total_ater[rowNum, colNum])
        # 降雨序列转为小时序列
        list_pre = get_RainSeries_by_Hours(preStr, 2)
        preStr_hour = ",".join(list_pre)
        Df_MoniterPointsTable.loc[index, "PrecSeries_before"] = preStr_hour
        # 前期有效降雨量计算
        Df_MoniterPointsTable.loc[index, "EffectivePrec_before"] = excelCtl.get_effective_prec_before(preStr_hour, day_hours,
                                                                                                      effective_constant,
                                                                                                      nodata_value)
        Df_MoniterPointsTable.loc[index, "Exits_Nodata"] = falg_Nodata
        # Df_MoniterPointsTable.loc[index, "PrecSeries_after"] = afterStr
        # print the process
        # print("灾害发生时间：", OccurTimeStr)
    # excel 输出
    Df_MoniterPointsTable.to_excel(r"output\result_extractingPrec_" + str(name_studyarea) + "_" + str(hours_before) + ".xlsx", index=False)

if __name__ == '__main__':
    flag_obtain_inter_state_frm_rainfall = False
    flag_extracting_rainfall_features = False
    flag_rooled_time_series_data_according_ZhaoYan = False
    flag_extracting_pro_effective_rainfallACC = True
    # 1、 降雨序列中间状态生成
    if flag_obtain_inter_state_frm_rainfall:
        # 筛选降雨事件的字段名和值
        flag_use, flag_use_value = "flag_use", 1
        # ipt_excelPath = r'input\DisastersInventory\样本_降雨事件_汶川_测试.xlsx'
        ipt_excelPath = r'input\DisastersInventory\样本_降雨事件_汶川_Original.xlsx'
        opt_excelPath = r'output\yangben_rainfallevents_Wenchuan_before_tsfresh.xlsx'
        # "序号,编号,沟名,英文名,降雨事件开始时间,降雨事件结束时间,泥石流暴发时刻	降雨历时,平均诱发雨强/(mm/h),泥石流暴发时位置索引,降雨量数组"
        list_heads_oldExcel = ['序号', '流域编号', '沟名', '英文名', '泥石流暴发时刻', '泥石流暴发时位置索引', '降雨量数组']
        list_heads_newExcel = ['id', 'time', 'rainfall_h', '流域编号', '沟名', '英文名', '泥石流暴发时刻', '降雨历时', '平均雨强', '降雨量字符串',
                               '泥石流发生标签']
        # 执行降雨事件拆分
        run_obtain_inter_state_frm_rainfall(ipt_excelPath, opt_excelPath, list_heads_oldExcel, flag_use, flag_use_value)

    # 2.1、降雨事件特征提取(暂时未使用)
    if flag_extracting_rainfall_features:
        excel_filePath = r'output\yangben_rainfallevents_Wenchuan_before_tsfresh.xlsx'
        opt_excel_filePath = r'output\yangben_rainfallevents_Wenchuan_after_tsfresh.xlsx'
        sublist_fieldsName = ['id','time','rainfall_h']
        label_fieldName = "泥石流发生标签"
        run_rooled_time_series_data_simple(excel_filePath, sublist_fieldsName)

    # 2.2、根据赵岩的研究成果提取降雨序列特征，降雨序列信息整合进入事件中间状态表
    if flag_rooled_time_series_data_according_ZhaoYan:
        excel_filePath = r'output\yangben_rainfallevents_Wenchuan_before_tsfresh.xlsx'
        opt_excel_filePath = r'output\yangben_rainfallevents_Wenchuan_after_tsfresh.xlsx'
        sublist_fieldsName = ['id', 'time', 'rainfall_h']
        label_fieldName = "泥石流发生标签"
        run_rooled_time_series_data_according_ZhaoYan(excel_filePath, sublist_fieldsName)

    # 3、 前期降雨量提取
    if flag_extracting_pro_effective_rainfallACC:
        T_list = [24, 48, 72, 96, 120, 144, 168]
        day_hours = 24
        cellsize = 0.10
        x_min = 102.05
        y_max = 32.45
        effective_constant = 0.84
        nodata_value = 9999
        flag_use = 1
        name_studyarea = "wenchuan"
        for i_index in range(len(T_list)):
            tem_T = T_list[i_index]
            GMP_precCalculation(tem_T, day_hours, cellsize, x_min, y_max, effective_constant, nodata_value,
                                name_studyarea, flag_use)


#from osgeo import ogr,osr,gdal
#import cv2
import numpy as np
import pandas as pd
from ReadGisData import readTif, ReadVectorFile
from DataPreDrocessingControl import statistics_major,statistics_mean,statistics_gullymouth_mean,statistics_dif_max_min,statistics_dif_max_min_within_flag


#zaishi = pd.read_excel('灾史1.xls', encoding='gbk')
zaishi = pd.read_excel('input\Catchments\CatchmentsWithCode.xlsx')

padnum = int(400)

# #气候海拔
# dadu_dem_total, dadu_dem_dataset = readTif('原始数据//DEM//FillDEM1.0_Sd1.tif')
# #岩土因子
# dadu_houdu_total, dadu_houdu_dataset = readTif('原始数据//土壤厚度//DDH_trhd_30m_Sd1.tif')
# dadu_Tao_total, dadu_Tao_dataset = readTif('原始数据//土体强度//Tao_30m_RtSoil_Sd1.tif')
# #生态因子
# dadu_hezai_total, dadu_hezai_dataset = readTif('原始数据//植被荷载//植被荷载_Sd1.tif')
# dadu_xingtai_total, dadu_xingtai_dataset = readTif('原始数据//根系形态//根系形态_Sd1.tif')
# #地形因子
# dadu_liantongdu_total, dadu_liantongdu_dataset = readTif('原始数据//地形连通//IC_Final_301.tif')
# #dadu_fugaidu_total, dadu_fugaidu_dataset = readTif('原始数据//覆盖度//植被覆盖度.tif')
# dadu_chuanbogailv_total, dadu_chuanbogailv_dataset = readTif('原始数据//传播概率//Susceptibility_Sd1.tif')
# #汇流累积量
# dadu_flowAccu_total, dadu_flowAccu_dataset = readTif('原始数据//汇流累积//FlowAcc.tif')

# 岩性 距断裂距离
dadu_geology_total, dadu_geology_dataset = readTif(r'input\EnvFactors\Geology1.tif')
dadu_dstFrmFault_total, dadu_dstFrmFault_dataset = readTif(r'input\EnvFactors\DistFromFault_2.tif')
# 土壤厚度 土壤侵蚀
dadu_soilDepth_total, dadu_soilDepth_dataset = readTif(r'input\EnvFactors\SoilDepth.tif')
dadu_soilErosion_total, dadu_soilErosion_dataset = readTif(r'input\EnvFactors\SoilErosin.tif')
# 相对高差（沟口与源头）
dadu_Relif_total, dadu_Relif_dataset = readTif(r'input\EnvFactors\DEM_30m_Clip.tif')
# Mean annual temperature
dadu_temperature_total, dadu_temperature_dataset = readTif(r'input\EnvFactors\TADEM.tif')
# Annual precipitation
dadu_precipitation_total, dadu_precipitation_dataset = readTif(r'input\EnvFactors\AnnualPrec.tif')
# Aridity index
dadu_aridity_total, dadu_aridity_dataset = readTif(r'input\EnvFactors\AritidyIndex.tif')
# 道路密度、人口密度
dadu_roadDensity_total, dadu_roadDensity_dataset = readTif(r'input\EnvFactors\Density_Roads.tif')
dadu_popuDensity_total, dadu_popuDensity_dataset = readTif(r'input\EnvFactors\Population.tif')
# NDVI 和 土地利用
dadu_NDVI_total, dadu_NDVI_dataset = readTif(r'input\EnvFactors\NDVI_30m_clip.tif')
dadu_landuse_total, dadu_landuse_dataset = readTif(r'input\EnvFactors\Landcover.tif')
# 距震中距离(mean)
# 地震峰值加速度
dadu_dstFrmEC_total, dadu_dstFrmEC_dataset = readTif(r'input\EnvFactors\DistToEC.tif')
dadu_ErthA_total, dadu_ErthA_dataset = readTif(r'input\EnvFactors\Earthquake_A_Clip.tif')
dadu_channelFlag_total, dadu_channelFlag_dataset = readTif(r'input\EnvFactors\channel_id_flag.tif')



# # 边缘填补边缘值
# dadu_dem_total = np.pad(dadu_dem_total, ((padnum,padnum),(padnum,padnum)),'edge')
# dadu_houdu_total = np.pad(dadu_houdu_total, ((padnum,padnum),(padnum,padnum)),'edge')
# dadu_Tao_total = np.pad(dadu_Tao_total, ((padnum,padnum),(padnum,padnum)),'edge')
# #dadu_fugaidu_total=np.pad(dadu_fugaidu_total, ((padnum,padnum),(padnum,padnum)),'edge')
# dadu_chuanbogailv_total = np.pad(dadu_chuanbogailv_total, ((padnum,padnum),(padnum,padnum)),'edge')
# dadu_liantongdu_total=np.pad(dadu_liantongdu_total,((padnum,padnum),(padnum,padnum)),'edge')
# dadu_xingtai_total=np.pad(dadu_xingtai_total, ((padnum,padnum),(padnum,padnum)),'edge')
# dadu_hezai_total=np.pad(dadu_hezai_total, ((padnum,padnum),(padnum,padnum)),'edge')
# dadu_flowAccu_total = np.pad(dadu_flowAccu_total, ((padnum,padnum),(padnum,padnum)),'edge')

# 边缘填补边缘值
dadu_geology_total = np.pad(dadu_geology_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_dstFrmFault_total = np.pad(dadu_dstFrmFault_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_soilDepth_total = np.pad(dadu_soilDepth_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_soilErosion_total = np.pad(dadu_soilErosion_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_Relif_total = np.pad(dadu_Relif_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_temperature_total = np.pad(dadu_temperature_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_precipitation_total = np.pad(dadu_precipitation_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_aridity_total = np.pad(dadu_aridity_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_roadDensity_total = np.pad(dadu_roadDensity_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_popuDensity_total = np.pad(dadu_popuDensity_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_NDVI_total = np.pad(dadu_NDVI_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_landuse_total = np.pad(dadu_landuse_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_dstFrmEC_total = np.pad(dadu_dstFrmEC_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_ErthA_total = np.pad(dadu_ErthA_total, ((padnum,padnum),(padnum,padnum)),'edge')
dadu_channelFlag_total = np.pad(dadu_channelFlag_total, ((padnum,padnum),(padnum,padnum)),'edge')



#dadu_jiangshui_total,dadu_jiangshui_dataset=readTif('原始数据//自然地理环境_气象_水文_降雨//大渡河30年均降水量插值.tif')

#读取栅格灾史
dadu_liuyu_total, dadu_liuyu_dataset = readTif(r'input\Catchments\RasterID_1.tif')
#获取栅格数据的仿射变换
Geoinfo = dadu_liuyu_dataset.GetGeoTransform()
# 边缘填补边缘值
dadu_liuyu_total = np.pad(dadu_liuyu_total, ((padnum, padnum), (padnum, padnum)), 'edge')


#获取流域中心点对应的行列号ccnum为列号，xrnum为行号。
for index, row in zaishi.iterrows():
    zaishi.loc[index, 'ccnum'] = int((zaishi.loc[index, 'X']-Geoinfo[0])/30)
    zaishi.loc[index, 'crnum'] = int((Geoinfo[3]-zaishi.loc[index, 'Y'])/30)
#初始化样本张量
traindata = np.zeros(shape=[801, 801, 15], dtype='float32')
statistics_factors = np.zeros(shape=[15], dtype='float32')
# tem_flowAccu_masked = np.zeros(shape=[801, 801], dtype='float32')


#zaishi.to_excel('灾史1.xls', encoding='gbk')
# zaishi.to_excel(r'output\statistics_catchments_tem.xlsx')
#遍历灾史
for index, row in zaishi.iterrows():
    #由于边缘填补400，可使索引减小400，可保证流域位于801*801的矩阵的中间
    #行号范围
    lu = int(zaishi.loc[index, 'crnum'])
    ru = int(zaishi.loc[index, 'crnum']+801)
    #列号范围
    lb = int(zaishi.loc[index, 'ccnum'])
    rb = int(zaishi.loc[index, 'ccnum']+801)
    #重编流域索引
    zaishi.loc[index, 'renumber'] = index
    #获取大小为801*801的掩膜矩阵
    filtermask = (dadu_liuyu_total[lu:ru, lb:rb] == np.array(zaishi.loc[index, 'ID_Value'], dtype='int16'))

    traindata[:,:,0] = dadu_geology_total[lu:ru, lb:rb]*filtermask
    traindata[:,:,1] = dadu_dstFrmFault_total[lu:ru, lb:rb]*filtermask
    traindata[:,:,2] = dadu_soilDepth_total[lu:ru, lb:rb]*filtermask
    traindata[:, :, 3] = dadu_soilErosion_total[lu:ru, lb:rb]*filtermask
    traindata[:,:,4] = dadu_Relif_total[lu:ru,lb:rb]*filtermask
    traindata[:,:,5] = dadu_temperature_total[lu:ru,lb:rb]*filtermask
    traindata[:,:,6] = dadu_precipitation_total[lu:ru,lb:rb]*filtermask
    traindata[:, :, 7] = dadu_aridity_total[lu:ru, lb:rb] * filtermask
    traindata[:, :, 8] = dadu_roadDensity_total[lu:ru, lb:rb] * filtermask
    traindata[:, :, 9] = dadu_popuDensity_total[lu:ru, lb:rb] * filtermask
    traindata[:, :, 10] = dadu_NDVI_total[lu:ru, lb:rb] * filtermask
    traindata[:, :, 11] = dadu_landuse_total[lu:ru, lb:rb] * filtermask
    traindata[:, :, 12] = dadu_dstFrmEC_total [lu:ru, lb:rb] * filtermask
    traindata[:, :, 13] = dadu_ErthA_total[lu:ru, lb:rb] * filtermask
    traindata[:, :, 14] = dadu_channelFlag_total[lu:ru, lb:rb] * filtermask


    # 获取个指标的统计值 major,mean,dif_max_min
    nodata = 0
    # statistics_factors[0] = statistics_gullymouth_mean(traindata[:, :, 3], tem_flowAccu_masked, 10, nodata)
    statistics_factors[0] = statistics_major(traindata[:, :, 0], nodata,10000) # geology
    statistics_factors[1] = round(statistics_mean(traindata[:, :, 1], nodata),4) # dstFrmFault
    statistics_factors[2] = round(statistics_mean(traindata[:, :, 2], nodata),4) # soilDepth
    # statistics_factors[3] = statistics_major(traindata[:, :, 6], nodata,1000000)
    statistics_factors[3] = statistics_major(traindata[:, :, 3], nodata,10000) # soilErosion
    statistics_factors[4] = round(statistics_dif_max_min(traindata[:, :, 4], nodata),1) # 求差 Relif
    statistics_factors[5] = round(statistics_mean(traindata[:, :, 5], nodata)/10,1) # temperature
    statistics_factors[6] = round(statistics_mean(traindata[:, :, 6], nodata)/10,1) # precipitation
    statistics_factors[7] = round(statistics_mean(traindata[:, :, 7], nodata)/10000,4) #aridity
    statistics_factors[8] = round(statistics_mean(traindata[:, :, 8], nodata),4) # roadDensity
    statistics_factors[9] = round(statistics_mean(traindata[:, :, 9], nodata),4) # popuDensity
    statistics_factors[10] = round(statistics_mean(traindata[:, :, 10], nodata)/10000,4) # NDVI
    statistics_factors[11] = statistics_major(traindata[:, :, 11], nodata,10000) # landuse
    statistics_factors[12] = round(statistics_mean(traindata[:, :, 12], nodata),4) # dstFrmEC
    statistics_factors[13] = round(statistics_major(traindata[:, :, 13], nodata, 10000),4) # ErthA

    channel_dif = statistics_dif_max_min_within_flag(traindata[:,:,4], nodata, traindata[:, :, 14])
    channel_length = float(zaishi.loc[index, 'channelDepth'])
    statistics_factors[14] = round(channel_dif/channel_length, 3)  # channelGradient

    # 统计量赋值
    fields_list =["geology","dstFrmFault","soilDepth","soilErosion","Relif","temperature","precipitation","aridity","roadDensity","popuDensity","NDVI","landuse","dstFrmEC","ErthA", "channelGradient"]
    for tem_i in range(len(fields_list)):
        zaishi.loc[index, fields_list[tem_i]] = statistics_factors[tem_i]
    #
    # np.save("特征张量//traindata."+str(zaishi.loc[index, 'renumber'])+".npy", traindata)
    print("已完成第"+str(index+1)+"个流域特征统计！")

zaishi.to_excel(r'output\statistics_catchments.xlsx', sheet_name='Resutls', index=False, header=True)




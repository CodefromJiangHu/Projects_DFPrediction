from osgeo import ogr, osr, gdal
import cv2
import numpy as np
#import geopandas
# 读取参考参考栅格图层，返回其行列宽度、投影、和同样大小的二维矩阵
def readTif(fileName):
    #dataset = gdal.Open('原始数据//dem//FillDEM1.0.tif')
    driver = gdal.GetDriverByName('GTiff')
    driver.Register()
    #dataset = gdal.Open('dem/FillDEM1.0.tif')
    dataset = gdal.Open(fileName)
    im_width = dataset.RasterXSize #栅格矩阵的列数
    im_height = dataset.RasterYSize #栅格矩阵的行数
    im_bands = dataset.RasterCount #波段数
    im_geotrans = dataset.GetGeoTransform()
    band = dataset.GetRasterBand(1)

    im_data = dataset.ReadAsArray(0, 0, im_width, im_height)
    return im_data, dataset
# 读取所有小流域数据
def ReadVectorFile(fliepath):

    strVectorFile =fliepath
    #ds = ogr.Open("Watershed_DaduRiver_Mended.shp",False)
    # 注册所有的驱动
    ogr.RegisterAll()

    #打开数据
    ds = ogr.Open(strVectorFile, 0)

    # 获取该数据源中的图层个数，一般shp数据图层只有一个，如果是mdb、dxf等图层就会有多个
    iLayerCount = ds.GetLayerCount()

    # 获取第一个图层
    oLayer = ds.GetLayerByIndex(0)
    if oLayer == None:
           print("获取第%d个图层失败！\n", 0)
           return

    # 对图层进行初始化，如果对图层进行了过滤操作，执行这句后，之前的过滤全部清空
    oLayer.ResetReading()


    # 通过指定的几何对象对图层中的要素进行筛选
    #oLayer.SetSpatialFilter()

    # 通过指定的四至范围对图层中的要素进行筛选
    #oLayer.SetSpatialFilterRect()

    # 获取图层中的属性表表头并输出
    print("属性表结构信息：")
    oDefn = oLayer.GetLayerDefn()
    iFieldCount = oDefn.GetFieldCount()
    for iAttr in range(iFieldCount):
           oField = oDefn.GetFieldDefn(iAttr)
           print( "%s: %s(%d.%d)" % ( \
                             oField.GetNameRef(),\
                             oField.GetFieldTypeName(oField.GetType() ), \
                             oField.GetWidth(),\
                             oField.GetPrecision()))
           #oField.GetGeometryRef()
    # 输出图层中的要素个数
    print("要素个数 = %d", oLayer.GetFeatureCount(0))


    oFeature = oLayer.GetNextFeature()
    #下面开始遍历图层中的要素
    while oFeature is not None:
        print("当前处理第%d个: \n属性值：", oFeature.GetFID())
        # 获取要素中的属性表内容
        for iField in range(iFieldCount):
               oFieldDefn = oDefn.GetFieldDefn(iField)
               line =  " %s (%s) = " % ( \
                                  oFieldDefn.GetNameRef(),\
                                  ogr.GetFieldTypeName(oFieldDefn.GetType()))

               if oFeature.IsFieldSet( iField ):
                        line = line+ "%s" % (oFeature.GetFieldAsString( iField ) )
               else:
                        line = line+ "(null)"

               print(line)

        # 获取要素中的几何体
        oGeometry =oFeature.GetGeometryRef()

        # 为了演示，只输出一个要素信息
        break

        print(oGeometry)

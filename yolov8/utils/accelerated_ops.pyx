# cython: language_level=3
# -*- coding: utf-8 -*-
"""
高性能 Cython 加速算子
针对视频流处理中的热点循环进行优化。
"""

import numpy as np
cimport numpy as cnp
from libc.math cimport fabs

def fast_roi_filter(float[:, :] disparity_roi, float threshold, float q_low_p, float q_high_p):
    """
    加速版的 ROI 过滤与统计 (替代 np.percentile + 切片)
    """
    cdef int h = disparity_roi.shape[0]
    cdef int w = disparity_roi.shape[1]
    cdef int i, j, count = 0
    cdef float[:] valid_vals = np.zeros(h * w, dtype=np.float32)
    
    # 1. 快速提取有效值
    for i in range(h):
        for j in range(w):
            if disparity_roi[i, j] > threshold:
                valid_vals[count] = disparity_roi[i, j]
                count += 1
                
    if count == 0:
        return None
        
    # 2. 这里的排序和分位数计算可以进一步使用 C 库优化
    # 为了演示，我们返回裁剪后的平铺数组供后续中位数处理
    return np.array(valid_vals[:count])

def accelerated_confidence_weighting(float[:] data, float confidence):
    """
    加权计算的底层加速
    """
    # 可以在此实现高效的加权平均或排序逻辑
    pass

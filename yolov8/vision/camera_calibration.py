#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机标定模块
Camera Calibration Module

功能:
- 棋盘格标定
- 标定参数保存/加载
- 标定质量评估
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict



class CameraCalibrator:
    """相机标定器"""
    
    def __init__(self, pattern_size: Tuple[int, int] = (9, 6), square_size: float = 0.025):
        """
        初始化相机标定器
        
        Args:
            pattern_size: 棋盘格内角点数量 (列, 行)
            square_size: 棋盘格方格大小 (单位: 米)
        """
        self.pattern_size = pattern_size
        self.square_size = square_size
        
        # 准备物体点 (棋盘格的3D坐标)
        self.objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        # 标定数据
        self.objpoints_left = []   # 左相机3D点
        self.imgpoints_left = []   # 左相机2D点
        self.objpoints_right = []  # 右相机3D点
        self.imgpoints_right = []  # 右相机2D点
        
        # 标定结果
        self.camera_matrix_left = None
        self.camera_matrix_right = None
        self.dist_coeffs_left = None
        self.dist_coeffs_right = None
        self.R = None  # 旋转矩阵
        self.T = None  # 平移向量
        self.E = None  # 本质矩阵
        self.F = None  # 基础矩阵
        self.Q = None  # 重投影矩阵
        
    def find_chessboard_corners(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        在图像中查找棋盘格角点
        
        Args:
            image: 输入图像
            
        Returns:
            角点坐标,如果未找到返回None
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # 查找棋盘格角点
        ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)
        
        if ret:
            # 亚像素精度优化
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return corners
        return None
        
    def add_calibration_image(self, left_img: np.ndarray, right_img: np.ndarray) -> bool:
        """
        添加标定图像对
        
        Args:
            left_img: 左相机图像
            right_img: 右相机图像
            
        Returns:
            是否成功添加
        """
        # 查找左图像角点
        corners_left = self.find_chessboard_corners(left_img)
        if corners_left is None:
            return False
            
        # 查找右图像角点
        corners_right = self.find_chessboard_corners(right_img)
        if corners_right is None:
            return False
            
        # 添加到标定数据
        self.objpoints_left.append(self.objp)
        self.imgpoints_left.append(corners_left)
        self.objpoints_right.append(self.objp)
        self.imgpoints_right.append(corners_right)
        
        return True
        
    def calibrate_single_camera(self, objpoints: List, imgpoints: List, image_size: Tuple[int, int]) -> Tuple:
        """
        标定单个相机
        
        Args:
            objpoints: 物体点列表
            imgpoints: 图像点列表
            image_size: 图像尺寸 (宽, 高)
            
        Returns:
            (camera_matrix, dist_coeffs, rvecs, tvecs, rms_error)
        """
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objpoints,
            imgpoints,
            image_size,
            None,
            None
        )
        
        return camera_matrix, dist_coeffs, rvecs, tvecs, ret
        
    def calibrate_stereo(self, image_size: Tuple[int, int]) -> Dict:
        """
        执行双目标定
        
        Args:
            image_size: 图像尺寸 (宽, 高)
            
        Returns:
            标定结果字典
        """
        if len(self.objpoints_left) < 10:
            raise ValueError(f"标定图像数量不足,至少需要10对,当前: {len(self.objpoints_left)}")
            
        # 先标定单个相机
        print("标定左相机...")
        self.camera_matrix_left, self.dist_coeffs_left, _, _, rms_left = self.calibrate_single_camera(
            self.objpoints_left,
            self.imgpoints_left,
            image_size
        )
        
        print("标定右相机...")
        self.camera_matrix_right, self.dist_coeffs_right, _, _, rms_right = self.calibrate_single_camera(
            self.objpoints_right,
            self.imgpoints_right,
            image_size
        )
        
        # 双目标定
        print("执行双目标定...")
        flags = cv2.CALIB_FIX_INTRINSIC
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
        
        ret, _, _, _, _, self.R, self.T, self.E, self.F = cv2.stereoCalibrate(
            self.objpoints_left,
            self.imgpoints_left,
            self.imgpoints_right,
            self.camera_matrix_left,
            self.dist_coeffs_left,
            self.camera_matrix_right,
            self.dist_coeffs_right,
            image_size,
            criteria=criteria,
            flags=flags
        )
        
        # 计算重投影矩阵Q
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            self.camera_matrix_left,
            self.dist_coeffs_left,
            self.camera_matrix_right,
            self.dist_coeffs_right,
            image_size,
            self.R,
            self.T,
            alpha=0
        )
        
        self.Q = Q
        
        return {
            'rms_error': ret,
            'rms_left': rms_left,
            'rms_right': rms_right,
            'camera_matrix_left': self.camera_matrix_left,
            'camera_matrix_right': self.camera_matrix_right,
            'dist_coeffs_left': self.dist_coeffs_left,
            'dist_coeffs_right': self.dist_coeffs_right,
            'R': self.R,
            'T': self.T,
            'E': self.E,
            'F': self.F,
            'Q': Q,
            'baseline': np.linalg.norm(self.T)  # 基线距离
        }
        
    def save_calibration(self, filepath: str):
        """
        保存标定参数
        
        Args:
            filepath: 保存路径 (.npz格式)
        """
        np.savez(
            filepath,
            camera_matrix_left=self.camera_matrix_left,
            camera_matrix_right=self.camera_matrix_right,
            dist_coeffs_left=self.dist_coeffs_left,
            dist_coeffs_right=self.dist_coeffs_right,
            R=self.R,
            T=self.T,
            E=self.E,
            F=self.F,
            Q=self.Q
        )
        print(f"标定参数已保存到: {filepath}")
        
    @staticmethod
    def load_calibration(filepath: str) -> Dict:
        """
        加载标定参数
        
        Args:
            filepath: 标定文件路径
            
        Returns:
            标定参数字典
        """
        with np.load(filepath) as data:
            return {
                'camera_matrix_left': data['camera_matrix_left'],
                'camera_matrix_right': data['camera_matrix_right'],
                'dist_coeffs_left': data['dist_coeffs_left'],
                'dist_coeffs_right': data['dist_coeffs_right'],
                'R': data['R'],
                'T': data['T'],
                'E': data['E'],
                'F': data['F'],
                'Q': data.get('Q'),
            }
        
    def draw_chessboard(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """
        在图像上绘制棋盘格角点
        
        Args:
            image: 输入图像
            corners: 角点坐标
            
        Returns:
            绘制后的图像
        """
        img_with_corners = image.copy()
        cv2.drawChessboardCorners(img_with_corners, self.pattern_size, corners, True)
        return img_with_corners

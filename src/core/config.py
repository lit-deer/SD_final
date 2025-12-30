import cv2
import numpy as np

class Config:
    """
    全域設定檔：集中管理作業規定的參數
    """
    # ================= Q1 設定 =================
    BOARD_SIZE = (11, 8)
    # 作業規定: winSize=(5, 5), zeroZone=(-1, -1)
    SUBPIX_WINSIZE = (5, 5) 
    SUBPIX_ZEROZONE = (-1, -1)
    CALIB_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    CALIB_IMG_SIZE = (2048, 2048) # 作業 PDF p.8 提及
    
    # ================= Q2 設定 =================
    # 作業 PDF p.14 規定的六個字元位置 (3D 座標)
    AR_POSITIONS = [
        np.float32([7, 5, 0]), 
        np.float32([4, 5, 0]), 
        np.float32([1, 5, 0]), 
        np.float32([7, 2, 0]), 
        np.float32([4, 2, 0]), 
        np.float32([1, 2, 0])
    ]
    
    # ================= Q3 設定 =================
    # 作業 PDF p.19 規定
    STEREO_NUM_DISPARITIES = 432
    STEREO_BLOCK_SIZE = 25
    
    # ================= Q4 設定 =================
    SIFT_RATIO = 0.75
    # 作業 PDF p.22 規定 drawKeypoints 顏色
    SIFT_COLOR = (0, 255, 0) 
    
    # UI 顯示大小
    DISPLAY_SIZE = (1000, 800)
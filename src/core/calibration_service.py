import cv2
import numpy as np
from typing import List, Tuple, Generator
from src.core.interfaces import ICalibrationService
from src.core.data_models import CameraParameters
from src.core.config import Config

class OpenCVCalibrationService(ICalibrationService):
    """
    具體實作層：負責實際的 OpenCV 運算
    """
    def __init__(self):
        self.objpoints = [] # 3D points in real world space
        self.imgpoints = [] # 2D points in image plane
        
        # 預先定義棋盤格的世界座標 (使用 Config 中的常數)
        self._objp = np.zeros((Config.BOARD_SIZE[0] * Config.BOARD_SIZE[1], 3), np.float32)
        self._objp[:, :2] = np.mgrid[0:Config.BOARD_SIZE[0], 0:Config.BOARD_SIZE[1]].T.reshape(-1, 2)

    def find_corners(self, image_paths: List[str]) -> Generator[Tuple[str, np.ndarray], None, None]:
        self.objpoints.clear()
        self.imgpoints.clear()

        for path in image_paths:
            img = cv2.imread(path)
            if img is None: continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # 使用 Config 常數
            ret, corners = cv2.findChessboardCorners(gray, Config.BOARD_SIZE, None)

            if ret:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 
                            Config.CALIB_CRITERIA[0], Config.CALIB_CRITERIA[1])
                cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
                
                self.imgpoints.append(corners)
                self.objpoints.append(self._objp)
                
                img_draw = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                cv2.drawChessboardCorners(img_draw, Config.BOARD_SIZE, corners, ret)
                
                # Yield 結果給 UI 顯示，實現邏輯與顯示分離
                yield path, img_draw

    def calibrate(self) -> CameraParameters:
        if not self.objpoints:
            raise ValueError("No corners found. Please run corner detection first.")

        # 這裡假設圖片大小為標準值，或應從圖片動態讀取，此處示範使用
        # 實際專案中通常會記錄第一張圖的 shape
        h, w = 2048, 2048 
        
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, (w, h), None, None
        )
        
        if not ret:
            raise RuntimeError("Calibration failed.")

        # 回傳封裝好的 Data Class
        return CameraParameters(
            intrinsic=mtx,
            dist_coeffs=dist,
            rvecs=rvecs,
            tvecs=tvecs
        )
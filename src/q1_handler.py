import cv2
import numpy as np
import os
from PyQt5.QtWidgets import QMessageBox
from src.core.config import Config
from src.core.cv_services import OpenCVCalibrationService

class Q1_Handler:
    def __init__(self, main_window, base_data):
        self.ui = main_window 
        self.base = base_data 
        
        # 建立 Service 實例
        self.service = OpenCVCalibrationService()

    def find_corners(self):
        """1.1 Find Corners"""
        if not self.base.images:
            QMessageBox.warning(self.ui, "Warning", "Please load folder first.")
            return

        print("=1.1 Corner detection")
        # 呼叫 Service，UI 負責顯示
        for path, img_draw in self.service.find_corners(self.base.images):
            img_show = cv2.resize(img_draw, Config.DISPLAY_SIZE)
            cv2.imshow(os.path.basename(path), img_show)
            cv2.waitKey(500)
        
        cv2.destroyAllWindows()    
        print("Corner detection finished.")

    def find_intrinsic(self):
        """1.2 Find Intrinsic"""
        try:
            # [關鍵修正] 將結果存入 self.base.camera_params
            self.base.camera_params = self.service.calibrate()
            
            print("=1.2 Intrinsic:")
            print(self.base.camera_params.intrinsic)
            
            self._show_msg("Intrinsic", str(self.base.camera_params.intrinsic))
            
        except Exception as e:
            QMessageBox.warning(self.ui, "Error", str(e))

    def find_extrinsic(self):
        """1.3 Find Extrinsic"""
        # [關鍵修正] 檢查 self.base.camera_params
        if self.base.camera_params is None or not self.base.camera_params.is_calibrated:
            QMessageBox.warning(self.ui, "Warning", "Please run 1.2 Find Intrinsic first.")
            return

        try:
            # 取得 UI 輸入的圖片索引
            idx = self.ui.extrinsicSpinBox.value() - 1
            if idx < 0 or idx >= len(self.base.camera_params.rvecs):
                 QMessageBox.warning(self.ui, "Warning", "Index out of range.")
                 return

            rvec = self.base.camera_params.rvecs[idx]
            tvec = self.base.camera_params.tvecs[idx]
            
            # 計算外部參數矩陣
            R, _ = cv2.Rodrigues(rvec)
            extrinsic = np.column_stack((R, tvec))

            print(f'=1.3 Extrinsic {idx+1}:')
            print(extrinsic)
            self._show_msg(f"Extrinsic {idx+1}", str(extrinsic))
            
        except Exception as e:
            print(f"Error: {e}")
            QMessageBox.warning(self.ui, "Error", str(e))

    def find_distortion(self):
        """1.4 Find Distortion"""
        if self.base.camera_params is None:
            QMessageBox.warning(self.ui, "Warning", "Please run 1.2 Find Intrinsic first.")
            return
            
        print("=1.4 Distortion:")
        print(self.base.camera_params.dist_coeffs)
        self._show_msg("Distortion", str(self.base.camera_params.dist_coeffs))

    def show_result(self):
        """1.5 Show Undistorted Result"""
        if self.base.camera_params is None:
            QMessageBox.warning(self.ui, "Warning", "Please run 1.2 Find Intrinsic first.")
            return

        idx = self.ui.extrinsicSpinBox.value() - 1
        if idx < 0 or idx >= len(self.base.images):
            return

        img_path = self.base.images[idx]
        img = cv2.imread(img_path)
        if img is None:
            return

        h, w = img.shape[:2]
        
        # 計算新的相機矩陣並進行去畸變
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
            self.base.camera_params.intrinsic, 
            self.base.camera_params.dist_coeffs, 
            (w,h), 1, (w,h)
        )
        dst = cv2.undistort(
            img, 
            self.base.camera_params.intrinsic, 
            self.base.camera_params.dist_coeffs, 
            None, 
            newcameramtx
        )

        # 顯示並排結果
        img_s = cv2.resize(img, (500, 400))
        dst_s = cv2.resize(dst, (500, 400))
        
        cv2.imshow("Result", np.hstack([img_s, dst_s]))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def _show_msg(self, title, text):
        """Helper method to show dialog"""
        msg = QMessageBox()
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.exec_()
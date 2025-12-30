import cv2
import numpy as np
from PyQt5.QtWidgets import QMessageBox, QFileDialog
from src.core.cv_services import OpenCVSIFTService
from src.ui_util import ImageWindow

class Q4_Handler:
    def __init__(self, main_window):
        self.ui = main_window
        self.service = OpenCVSIFTService()
        
        # 狀態暫存 (用於匹配第二張圖)
        self.img1 = None
        self.kp1 = None
        self.des1 = None
        
        self.img2 = None
        self.kp2 = None
        self.des2 = None

    def load_image1(self):
        path, _ = QFileDialog.getOpenFileName(self.ui, "Open Image", "", "Images (*.png *.jpg *.bmp)")
        if path:
            # 呼叫 Service 取得關鍵點
            self.img1, self.kp1, self.des1 = self.service.detect_keypoints(path)
            print(f"Loaded Image 1: {len(self.kp1)} keypoints")

    def load_image2(self):
        path, _ = QFileDialog.getOpenFileName(self.ui, "Open Image", "", "Images (*.png *.jpg *.bmp)")
        if path:
            self.img2, self.kp2, self.des2 = self.service.detect_keypoints(path)
            print(f"Loaded Image 2: {len(self.kp2)} keypoints")

    def get_keypoints(self):
        if self.img1 is None: return
        
        # 繪製單張圖的 Keypoints
        out = cv2.drawKeypoints(self.img1, self.kp1, None, color=(0,255,0))
        ImageWindow(out, "Keypoints")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def matched_keypoint(self):
        if self.img1 is None or self.img2 is None: return
        
        # 呼叫 Service 進行匹配與繪圖
        img_match = self.service.match_features(
            self.img1, self.kp1, self.des1,
            self.img2, self.kp2, self.des2
        )
        
        ImageWindow(img_match, "Matched")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
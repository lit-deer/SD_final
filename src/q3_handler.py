import cv2
from PyQt5.QtWidgets import QMessageBox
from src.core.cv_services import OpenCVStereoService
from src.ui_util import ImageWindow

class Q3_Handler:
    def __init__(self, main_window, base_data):
        self.ui = main_window
        self.base = base_data
        self.service = OpenCVStereoService()

    def stereo_disparity(self):
        if self.base.imageL is None or self.base.imageR is None:
            QMessageBox.warning(self.ui, "Warning", "Please load L and R images.")
            return

        try:
            print("=3.1 Stereo Disparity Map")
            # 呼叫 Service
            raw_disp, norm_disp = self.service.compute_disparity(
                self.base.imageL, self.base.imageR
            )
            
            # 顯示結果 (使用既有的 ImageWindow 工具)
            ImageWindow(norm_disp, "3.1 Disparity")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        except Exception as e:
            QMessageBox.critical(self.ui, "Error", str(e))
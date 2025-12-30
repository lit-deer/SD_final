import cv2
import os
from PyQt5.QtWidgets import QMessageBox
from src.core.cv_services import OpenCVARService

class Q2_Handler:
    def __init__(self, main_window, base_data):
        self.ui = main_window
        self.base = base_data
        self.service = OpenCVARService()

    def _run_ar(self, vertical: bool):
        # 1. 取得使用者輸入
        text = self.ui.arTextBox.text()
        if not text:
            QMessageBox.warning(self.ui, "Warning", "Please enter text.")
            return

        # 2. 檢查校正 (依賴 Q1)
        if not hasattr(self.base, 'camera_params') or self.base.camera_params is None:
             QMessageBox.warning(self.ui, "Warning", "Please run Q1 Calibration first.")
             return

        # 3. 決定資料庫路徑 (作業規定在 Dataset 資料夾下)
        # 假設資料夾結構: [ImageFolder]/Q2_db/alphabet_db_onboard.txt
        db_name = "alphabet_db_vertical.txt" if vertical else "alphabet_db_onboard.txt"
        
        # 嘗試尋找路徑 (假設在圖片資料夾下的 Q2_db)
        # 如果您的作業檔案放在 src/core 下，請改成該路徑
        db_path = os.path.join(self.base.folder_path, "Q2_db", db_name) 
        
        # 若找不到，也可以嘗試預設路徑 (例如專案根目錄)
        if not os.path.exists(db_path):
             # Fallback 測試用
             db_path = db_name 
        
        if not os.path.exists(db_path):
            QMessageBox.critical(self.ui, "Error", f"Database file not found: {db_path}")
            return

        # 4. 執行 (作業規定 Q2 只畫前 5 張)
        images_to_process = self.base.images[:5]
        if not images_to_process:
             QMessageBox.warning(self.ui, "Warning", "No images (need at least 5 for Q2).")
             return

        print(f"Running AR ({'Vertical' if vertical else 'Onboard'})...")
        for i, img_path in enumerate(images_to_process):
            img_out = self.service.draw_word_on_board(
                img_path, 
                text, 
                self.base.camera_params,
                db_path # 傳入資料庫路徑
            )
            
            if img_out is not None:
                img_out = cv2.resize(img_out, (1000, 800))
                cv2.imshow(f"AR Result {i+1}", img_out)
                cv2.waitKey(1000)
        
        cv2.destroyAllWindows()

    def show_on_board(self):
        self._run_ar(vertical=False)

    def show_vertical(self):
        self._run_ar(vertical=True)
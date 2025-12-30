import glob
import os
from PyQt5.QtWidgets import QFileDialog

class BaseData:
    def __init__(self, parent_window):
        self.parent = parent_window 
        
        self.images = []       
        self.folder_path = ""  
        self.imageL = None     
        self.imageR = None     
        
        # [關鍵修正] 新增這個變數，用來傳遞 Q1 的校正結果給 Q2
        self.camera_params = None 

    def load_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self.parent, "Select Folder Containing Images")
        if folder_path:
            # 使用 os.path.join 確保路徑正確
            image_paths = glob.glob(os.path.join(folder_path, "*.bmp"))
            
            # 排序圖片 (確保順序正確 1.bmp, 2.bmp...)
            self.images = sorted(image_paths, key=lambda path: int(os.path.splitext(os.path.basename(path))[0]))
            
            self.folder_path = folder_path
            print(f"Loaded folder: {folder_path}")
            print(f"Found {len(self.images)} .bmp files.")
            
            # [關鍵修正] 載入新資料夾時，清空舊的校正參數
            self.camera_params = None

    def load_imageL(self):
        file_name, _ = QFileDialog.getOpenFileName(self.parent, "Open Image File", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_name:
            self.imageL = file_name
            print(f"Loaded Image_L: {file_name}")

    def load_imageR(self):
        file_name, _ = QFileDialog.getOpenFileName(self.parent, "Open Image File", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_name:
            self.imageR = file_name
            print(f"Loaded Image_R: {file_name}")
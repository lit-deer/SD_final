import cv2
import numpy as np
import os
from typing import List, Tuple, Generator, Optional

from src.core.interfaces import ICalibrationService, IARService, IStereoService, ISIFTService
from src.core.data_models import CameraParameters
from src.core.config import Config

# ==========================================
# Q1: 相機校正服務 (修正 winSize)
# ==========================================
class OpenCVCalibrationService(ICalibrationService):
    def __init__(self):
        self.objpoints = [] 
        self.imgpoints = [] 
        self._objp = np.zeros((Config.BOARD_SIZE[0] * Config.BOARD_SIZE[1], 3), np.float32)
        self._objp[:, :2] = np.mgrid[0:Config.BOARD_SIZE[0], 0:Config.BOARD_SIZE[1]].T.reshape(-1, 2)

    def find_corners(self, image_paths: List[str]) -> Generator[Tuple[str, np.ndarray], None, None]:
        self.objpoints.clear()
        self.imgpoints.clear()

        for path in image_paths:
            img = cv2.imread(path)
            if img is None: continue
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(gray, Config.BOARD_SIZE, None)

            if ret:
                # 修正: 使用 Config.SUBPIX_WINSIZE (5, 5)
                cv2.cornerSubPix(gray, corners, Config.SUBPIX_WINSIZE, Config.SUBPIX_ZEROZONE, Config.CALIB_CRITERIA)
                
                self.imgpoints.append(corners)
                self.objpoints.append(self._objp)
                
                img_draw = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                cv2.drawChessboardCorners(img_draw, Config.BOARD_SIZE, corners, ret)
                yield path, img_draw

    def calibrate(self) -> CameraParameters:
        if not self.objpoints:
            raise ValueError("No corners found.")

        # 修正: 使用 Config.CALIB_IMG_SIZE (2048, 2048)
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, Config.CALIB_IMG_SIZE, None, None
        )
        
        if not ret:
            raise RuntimeError("Calibration failed.")

        return CameraParameters(intrinsic=mtx, dist_coeffs=dist, rvecs=rvecs, tvecs=tvecs)

# ==========================================
# Q2: 擴增實境服務 (修正: 讀取 FileStorage 與 固定位置)
# ==========================================
class OpenCVARService(IARService):
    def draw_word_on_board(self, image_path: str, text: str, params: CameraParameters, db_path: str) -> Optional[np.ndarray]:
        """
        :param db_path: 字母資料庫的路徑 (.txt)
        """
        if not os.path.exists(db_path):
            print(f"Error: Database not found at {db_path}")
            return None

        # 使用 cv2.FileStorage 讀取作業提供的 .txt
        fs = cv2.FileStorage(db_path, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            print("Error: Could not open database file.")
            return None

        img = cv2.imread(image_path)
        if img is None: return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, Config.BOARD_SIZE, None)
        
        if not ret: 
            fs.release()
            return img

        # Q2 要求針對每張圖重新找角點並做 solvePnP
        cv2.cornerSubPix(gray, corners, Config.SUBPIX_WINSIZE, Config.SUBPIX_ZEROZONE, Config.CALIB_CRITERIA)

        objp = np.zeros((Config.BOARD_SIZE[0] * Config.BOARD_SIZE[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:Config.BOARD_SIZE[0], 0:Config.BOARD_SIZE[1]].T.reshape(-1, 2)
        
        _, rvec, tvec = cv2.solvePnP(objp, corners, params.intrinsic, params.dist_coeffs)

        # 繪製文字 (最多 6 個字)
        # 修正: 使用 Config.AR_POSITIONS 定義的 6 個固定位置
        text_len = min(len(text), 6)
        
        for i in range(text_len):
            char = text[i].upper()
            
            # 從 .txt 讀取字母座標 (作業 p.14)
            node = fs.getNode(char)
            if node.empty():
                continue
            
            ch_mat = node.mat() # 讀取矩陣
            ch_mat = np.float32(ch_mat).reshape(-1, 3)
            
            # 修正: 套用作業規定的位移 (Shift)
            # 每個字母加上對應的 Config.AR_POSITIONS[i]
            shift = Config.AR_POSITIONS[i]
            ch_mat_shifted = ch_mat + shift
            
            # 投影
            imgpts, _ = cv2.projectPoints(ch_mat_shifted, rvec, tvec, params.intrinsic, params.dist_coeffs)
            
            # 畫線 (將點連起來)
            # 作業的 alphabet database 通常是定義成 lines，每兩點一條線
            lines = imgpts.reshape(-1, 2).astype(int)
            for k in range(0, len(lines), 2):
                if k+1 < len(lines):
                    pt1 = tuple(lines[k])
                    pt2 = tuple(lines[k+1])
                    cv2.line(img, pt1, pt2, (0, 0, 255), 5) # 紅色粗線

        fs.release()
        return img

# ==========================================
# Q3: 立體視覺服務 (修正 numDisparities)
# ==========================================
class OpenCVStereoService(IStereoService):
    def compute_disparity(self, img_l_path: str, img_r_path: str) -> Tuple[np.ndarray, np.ndarray]:
        imgL = cv2.imread(img_l_path, cv2.IMREAD_GRAYSCALE)
        imgR = cv2.imread(img_r_path, cv2.IMREAD_GRAYSCALE)
        if imgL is None or imgR is None: raise FileNotFoundError("Missing images")

        # 修正: numDisparities=432 (PDF p.19)
        stereo = cv2.StereoBM_create(
            numDisparities=Config.STEREO_NUM_DISPARITIES, 
            blockSize=Config.STEREO_BLOCK_SIZE
        )
        disparity = stereo.compute(imgL, imgR)
        
        # 正規化
        norm_disp = cv2.normalize(disparity, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return disparity, norm_disp

# ==========================================
# Q4: SIFT 服務 (修正 drawKeypoints 顏色)
# ==========================================
class OpenCVSIFTService(ISIFTService):
    def __init__(self):
        self.sift = cv2.SIFT_create()

    def detect_keypoints(self, image_path: str):
        img = cv2.imread(image_path)
        if img is None: raise FileNotFoundError(f"Cannot read {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        
        # 修正: 繪製顏色為 (0, 255, 0)
        img_out = cv2.drawKeypoints(gray, kp, None, color=Config.SIFT_COLOR)
        return img_out, kp, des

    def match_features(self, img1, kp1, des1, img2, kp2, des2):
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)
        
        good = []
        for m, n in matches:
            if m.distance < Config.SIFT_RATIO * n.distance:
                good.append([m])
                
        # Flags=2 corresponds to NOT_DRAW_SINGLE_POINTS
        img_matches = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good, None, flags=2)
        return img_matches
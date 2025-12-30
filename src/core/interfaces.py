from abc import ABC, abstractmethod
from typing import List, Generator, Tuple, Optional
import numpy as np
from src.core.data_models import CameraParameters

# Q1: Calibration (既有的)
class ICalibrationService(ABC):
    @abstractmethod
    def find_corners(self, image_paths: List[str]) -> Generator[Tuple[str, np.ndarray], None, None]: pass
    @abstractmethod
    def calibrate(self) -> CameraParameters: pass

# Q2: Augmented Reality (新增)
class IARService(ABC):
    @abstractmethod
    def draw_word_on_board(self, image_path: str, text: str, params: CameraParameters) -> Optional[np.ndarray]:
        """將文字投影並繪製在棋盤格上"""
        pass

# Q3: Stereo Vision (新增)
class IStereoService(ABC):
    @abstractmethod
    def compute_disparity(self, img_l_path: str, img_r_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """計算視差圖，回傳 (原始視差圖, 正規化後的顯示圖)"""
        pass

# Q4: SIFT (新增)
class ISIFTService(ABC):
    @abstractmethod
    def detect_keypoints(self, image_path: str) -> Tuple[np.ndarray, list, np.ndarray]:
        """回傳 (圖片, 關鍵點, 描述子)"""
        pass
    
    @abstractmethod
    def match_features(self, img1: np.ndarray, kp1: list, des1: np.ndarray, 
                             img2: np.ndarray, kp2: list, des2: np.ndarray) -> np.ndarray:
        """回傳繪製好匹配線的圖片"""
        pass
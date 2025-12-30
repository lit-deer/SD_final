from dataclasses import dataclass
import numpy as np
from typing import List, Optional

@dataclass
class CameraParameters:
    """
    資料模型：解決 Data Clumps (資料泥團) 問題
    將內參、畸變、旋轉、平移向量封裝在一起。
    """
    intrinsic: np.ndarray       # 內參矩陣 (K)
    dist_coeffs: np.ndarray     # 畸變係數 (D)
    rvecs: List[np.ndarray]     # 旋轉向量 (R)
    tvecs: List[np.ndarray]     # 平移向量 (T)

    @property
    def is_calibrated(self) -> bool:
        return self.intrinsic is not None and self.dist_coeffs is not None
"""
[블록 1] 카메라 영상 입력부

버티포트에 설치된 카메라로부터 착륙 구역 영상을 취득하고,
영상 픽셀 좌표를 버티포트 지면(ENU) 좌표로 변환하는 지면 호모그래피를 제공한다.

입력 소스는 세 가지를 지원한다.
    - 실 카메라   : CameraInput.from_device(0)
    - 이미지/영상 : CameraInput.from_path("sample.jpg")
    - 시뮬레이션  : CameraInput.simulated()   (하드웨어 없이 전체 파이프라인 시험)
"""

from __future__ import annotations

import numpy as np

try:  # OpenCV 는 실 카메라/영상 입력에만 필요하다.
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from .schemas import CameraFrame


class GroundProjector:
    """픽셀 좌표 <-> 버티포트 지면 좌표 변환기.

    착륙 패드는 평면이므로 지면 z=0 평면에 대한 호모그래피 H 하나로
    픽셀 (u,v) -> 지면 (x,y) 변환이 가능하다.
    """

    def __init__(self, homography: np.ndarray):
        self.H = np.asarray(homography, dtype=float).reshape(3, 3)
        self.H_inv = np.linalg.inv(self.H)

    # ------------------------------------------------------------------
    @classmethod
    def from_nadir_camera(
        cls,
        image_size_px: tuple,
        height_m: float,
        fov_deg: float = 90.0,
        center_xy_m: tuple = (0.0, 0.0),
        yaw_rad: float = 0.0,
    ) -> "GroundProjector":
        """천정 방향(연직 하방) 설치 카메라용 호모그래피를 생성한다.

        버티포트 상공 height_m 에 수직 하방으로 설치된 카메라를 가정하며,
        지면 해상도(GSD)는 화각과 높이로부터 계산된다.

        Args:
            image_size_px : (width, height) 픽셀
            height_m      : 카메라 설치 높이 [m]
            fov_deg       : 수평 화각 [deg]
            center_xy_m   : 영상 중심이 바라보는 지면 좌표 [m]
            yaw_rad       : 카메라 방위 회전 [rad]
        """
        w_px, h_px = image_size_px
        # 수평 화각으로부터 지면상의 가로 폭 [m] 계산
        ground_width_m = 2.0 * height_m * np.tan(np.deg2rad(fov_deg) / 2.0)
        gsd = ground_width_m / w_px  # [m/px]

        c, s = np.cos(yaw_rad), np.sin(yaw_rad)
        R = np.array([[c, -s], [s, c]])
        # 픽셀 중심 기준 오프셋 -> 지면 오프셋
        #   영상 v 축은 아래로 증가하므로 북(y) 방향과 부호가 반대
        A = R @ np.array([[gsd, 0.0], [0.0, -gsd]])

        H = np.eye(3)
        H[:2, :2] = A
        H[:2, 2] = np.asarray(center_xy_m, dtype=float) - A @ np.array([w_px / 2.0, h_px / 2.0])
        return cls(H)

    @classmethod
    def from_point_correspondence(cls, pixel_pts: np.ndarray, ground_pts: np.ndarray) -> "GroundProjector":
        """실측 대응점 4쌍 이상으로 호모그래피를 추정한다 (현장 캘리브레이션용)."""
        pixel_pts = np.asarray(pixel_pts, dtype=np.float32)
        ground_pts = np.asarray(ground_pts, dtype=np.float32)
        if cv2 is not None:
            H, _ = cv2.findHomography(pixel_pts, ground_pts, method=0)
            return cls(H)
        # OpenCV 가 없을 때의 DLT 직접 구현
        A = []
        for (u, v), (x, y) in zip(pixel_pts, ground_pts):
            A.append([-u, -v, -1, 0, 0, 0, u * x, v * x, x])
            A.append([0, 0, 0, -u, -v, -1, u * y, v * y, y])
        _, _, Vt = np.linalg.svd(np.asarray(A, dtype=float))
        H = Vt[-1].reshape(3, 3)
        return cls(H / H[2, 2])

    # ------------------------------------------------------------------
    def pixel_to_ground(self, uv: np.ndarray) -> np.ndarray:
        """픽셀 좌표 (N,2) -> 지면 좌표 (N,2) [m]."""
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        ones = np.ones((uv.shape[0], 1))
        p = np.hstack([uv, ones]) @ self.H.T
        return p[:, :2] / p[:, 2:3]

    def ground_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        """지면 좌표 (N,2) [m] -> 픽셀 좌표 (N,2)."""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        ones = np.ones((xy.shape[0], 1))
        p = np.hstack([xy, ones]) @ self.H_inv.T
        return p[:, :2] / p[:, 2:3]

    def bbox_to_ground(self, bbox_px: tuple) -> tuple:
        """바운딩박스 (x1,y1,x2,y2) -> (중심 (x,y) [m], 크기 (w,h) [m])."""
        x1, y1, x2, y2 = bbox_px
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
        g = self.pixel_to_ground(corners)
        center = g.mean(axis=0)
        w = float(np.linalg.norm(g[1] - g[0]))
        h = float(np.linalg.norm(g[3] - g[0]))
        return (float(center[0]), float(center[1])), (w, h)


class CameraInput:
    """카메라 영상 입력부."""

    def __init__(self, projector: GroundProjector, cap=None, static_image: np.ndarray | None = None,
                 image_size_px: tuple = (1280, 720), source: str = "camera"):
        self.projector = projector
        self._cap = cap
        self._static = static_image
        self.image_size_px = image_size_px
        self.source = source
        self._frame_id = 0

    # ------------------------------------------------------------------
    @classmethod
    def from_device(cls, device: int = 0, height_m: float = 6.0, fov_deg: float = 90.0,
                    image_size_px: tuple = (1280, 720)) -> "CameraInput":
        """실 카메라(USB/IP)로부터 입력."""
        if cv2 is None:
            raise RuntimeError("실 카메라 입력에는 opencv-python 이 필요합니다.")
        cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            raise RuntimeError(f"카메라를 열 수 없습니다: device={device}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, image_size_px[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, image_size_px[1])
        proj = GroundProjector.from_nadir_camera(image_size_px, height_m, fov_deg)
        return cls(proj, cap=cap, image_size_px=image_size_px, source=f"device:{device}")

    @classmethod
    def from_path(cls, path: str, height_m: float = 6.0, fov_deg: float = 90.0) -> "CameraInput":
        """정지 영상 파일로부터 입력."""
        if cv2 is None:
            raise RuntimeError("영상 파일 입력에는 opencv-python 이 필요합니다.")
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"영상을 읽을 수 없습니다: {path}")
        size = (img.shape[1], img.shape[0])
        proj = GroundProjector.from_nadir_camera(size, height_m, fov_deg)
        return cls(proj, static_image=img, image_size_px=size, source=f"file:{path}")

    @classmethod
    def simulated(cls, image_size_px: tuple = (1280, 720), height_m: float = 6.0,
                  fov_deg: float = 90.0) -> "CameraInput":
        """하드웨어 없이 파이프라인을 시험하기 위한 가상 입력부."""
        proj = GroundProjector.from_nadir_camera(image_size_px, height_m, fov_deg)
        blank = np.zeros((image_size_px[1], image_size_px[0], 3), dtype=np.uint8)
        return cls(proj, static_image=blank, image_size_px=image_size_px, source="simulated")

    # ------------------------------------------------------------------
    def read(self) -> CameraFrame | None:
        """1 프레임 취득. 더 이상 읽을 수 없으면 None."""
        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok:
                return None
        else:
            frame = self._static.copy()
        self._frame_id += 1
        return CameraFrame(image=frame, frame_id=self._frame_id, source=self.source)

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False

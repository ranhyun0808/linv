"""
[블록 3] LiDAR 측정부 (거리·돌출 높이)

LiDAR 포인트 클라우드로부터
  1) 착륙 패드 지면 평면을 추정하고 (RANSAC)
  2) 평면 위로 돌출된 점들을 클러스터링하여
  3) 각 객체의 센서 거리와 지면 대비 돌출 높이를 측정한다.

돌출 높이는 특허 청구항의 위험도 산출 입력 중 하나로,
랜딩기어 타이어가 타고 넘을 수 있는 높이인지를 판별하는 근거가 된다.
"""

from __future__ import annotations

import numpy as np

from .schemas import LidarMeasurement


class GroundPlane:
    """지면 평면 z = a*x + b*y + c."""

    def __init__(self, a: float = 0.0, b: float = 0.0, c: float = 0.0):
        self.a, self.b, self.c = float(a), float(b), float(c)

    def height_above(self, points: np.ndarray) -> np.ndarray:
        """각 점의 평면 대비 높이 [m]."""
        pts = np.atleast_2d(points)
        return pts[:, 2] - (self.a * pts[:, 0] + self.b * pts[:, 1] + self.c)

    def __repr__(self):
        return f"GroundPlane(z = {self.a:.4f}x + {self.b:.4f}y + {self.c:.4f})"


def fit_ground_plane(points: np.ndarray, iterations: int = 120,
                     inlier_thresh_m: float = 0.02, seed: int | None = 0) -> GroundPlane:
    """RANSAC 으로 지면 평면을 추정한다.

    Args:
        points          : (N,3) 포인트 클라우드
        inlier_thresh_m : 평면 인라이어 판정 거리 [m]
    """
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 3:
        return GroundPlane(0.0, 0.0, float(np.median(pts[:, 2])) if pts.size else 0.0)

    rng = np.random.default_rng(seed)
    best_plane, best_inliers = GroundPlane(0.0, 0.0, float(np.median(pts[:, 2]))), -1

    for _ in range(iterations):
        idx = rng.choice(pts.shape[0], size=3, replace=False)
        p = pts[idx]
        A = np.column_stack([p[:, 0], p[:, 1], np.ones(3)])
        try:
            coef = np.linalg.solve(A, p[:, 2])
        except np.linalg.LinAlgError:
            continue
        plane = GroundPlane(*coef)
        n_in = int(np.sum(np.abs(plane.height_above(pts)) < inlier_thresh_m))
        if n_in > best_inliers:
            best_plane, best_inliers = plane, n_in

    # 최적 모델의 인라이어로 최소자승 재추정
    resid = np.abs(best_plane.height_above(pts))
    inliers = pts[resid < inlier_thresh_m]
    if inliers.shape[0] >= 3:
        A = np.column_stack([inliers[:, 0], inliers[:, 1], np.ones(inliers.shape[0])])
        coef, *_ = np.linalg.lstsq(A, inliers[:, 2], rcond=None)
        best_plane = GroundPlane(*coef)
    return best_plane


def cluster_xy(points: np.ndarray, eps_m: float = 0.08, min_points: int = 4) -> list:
    """XY 평면상 단순 거리 기반 클러스터링 (DBSCAN 유사, 의존성 없이 구현).

    Returns:
        각 클러스터의 인덱스 배열 리스트
    """
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n == 0:
        return []

    visited = np.zeros(n, dtype=bool)
    clusters = []
    xy = pts[:, :2]

    for i in range(n):
        if visited[i]:
            continue
        # 너비 우선 탐색으로 연결 요소를 확장한다.
        queue, member = [i], []
        visited[i] = True
        while queue:
            j = queue.pop()
            member.append(j)
            d = np.linalg.norm(xy - xy[j], axis=1)
            neigh = np.where((d < eps_m) & (~visited))[0]
            visited[neigh] = True
            queue.extend(neigh.tolist())
        if len(member) >= min_points:
            clusters.append(np.asarray(member, dtype=int))
    return clusters


class LidarModule:
    """LiDAR 측정부."""

    def __init__(self, sensor_position_m: tuple = (0.0, 0.0, 6.0),
                 min_height_m: float = 0.008, cluster_eps_m: float = 0.08,
                 min_points: int = 4, plane_thresh_m: float = 0.02):
        self.sensor_position_m = np.asarray(sensor_position_m, dtype=float)
        self.min_height_m = float(min_height_m)   # 이 높이 미만은 지면 잡음으로 간주
        self.cluster_eps_m = float(cluster_eps_m)
        self.min_points = int(min_points)
        self.plane_thresh_m = float(plane_thresh_m)
        self.ground_plane: GroundPlane | None = None

    # ------------------------------------------------------------------
    def measure(self, point_cloud: np.ndarray) -> list:
        """포인트 클라우드로부터 돌출 객체의 거리·높이를 측정한다.

        Args:
            point_cloud : (N,3) 버티포트 좌표계 포인트 클라우드
        Returns:
            LidarMeasurement[]
        """
        pts = np.asarray(point_cloud, dtype=float).reshape(-1, 3)
        if pts.shape[0] == 0:
            return []

        self.ground_plane = fit_ground_plane(pts, inlier_thresh_m=self.plane_thresh_m)
        heights = self.ground_plane.height_above(pts)
        above = pts[heights > self.min_height_m]
        above_h = heights[heights > self.min_height_m]
        if above.shape[0] == 0:
            return []

        measurements = []
        for idx in cluster_xy(above, self.cluster_eps_m, self.min_points):
            member = above[idx]
            member_h = above_h[idx]
            center = member[:, :2].mean(axis=0)
            # 돌출 높이는 클러스터 상위 90 퍼센타일로 (단일 튐값 방지)
            height = float(np.percentile(member_h, 90))
            rng_m = float(np.linalg.norm(member.mean(axis=0) - self.sensor_position_m))
            extent = member[:, :2].max(axis=0) - member[:, :2].min(axis=0)
            measurements.append(
                LidarMeasurement(
                    center_xy_m=(float(center[0]), float(center[1])),
                    range_m=rng_m,
                    height_m=height,
                    footprint_m=(float(extent[0]), float(extent[1])),
                    point_count=int(member.shape[0]),
                )
            )
        return measurements


# ---------------------------------------------------------------------------
# 시뮬레이션 지원 : 지정한 FOD 배치로부터 가상 포인트 클라우드를 생성
# ---------------------------------------------------------------------------
def synthesize_point_cloud(objects: list, pad_radius_m: float = 7.5,
                           ground_points: int = 4000, points_per_object: int = 90,
                           noise_std_m: float = 0.004, slope=(0.0, 0.0),
                           seed: int | None = 0) -> np.ndarray:
    """시험용 가상 LiDAR 포인트 클라우드 생성.

    Args:
        objects : [{"xy":(x,y), "size":(w,h), "height":0.03}, ...]
        slope   : 지면 기울기 (a, b) - 실제 패드의 미세 경사 모사
    """
    rng = np.random.default_rng(seed)
    a, b = slope

    # 지면
    ang = rng.uniform(0, 2 * np.pi, ground_points)
    rad = pad_radius_m * np.sqrt(rng.uniform(0, 1, ground_points))
    gx, gy = rad * np.cos(ang), rad * np.sin(ang)
    gz = a * gx + b * gy + rng.normal(0, noise_std_m, ground_points)
    cloud = [np.column_stack([gx, gy, gz])]

    # 돌출 객체
    for obj in objects:
        cx, cy = obj["xy"]
        w, h = obj.get("size", (0.05, 0.05))
        top = float(obj.get("height", 0.03))
        ox = rng.uniform(cx - w / 2, cx + w / 2, points_per_object)
        oy = rng.uniform(cy - h / 2, cy + h / 2, points_per_object)
        oz = a * ox + b * oy + top + rng.normal(0, noise_std_m, points_per_object)
        cloud.append(np.column_stack([ox, oy, oz]))

    return np.vstack(cloud)

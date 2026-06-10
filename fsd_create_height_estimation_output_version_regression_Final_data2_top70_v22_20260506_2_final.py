### code flow create to npy file for boundary and height estimation task
import os
import math
import json
import pickle
import re
import time
from scipy.spatial import cKDTree
import cv2
import pygeos
from PIL import Image, ImageDraw
import open3d as o3d
import numpy as np
from iqr_new import get_filtered_pc_points, get_filtered_pc_points_v4_ultra, run_poly_interpolation, get_filtered_pc_points_v5_optimized, is_inside_polygon_numba
from shapely.geometry import Polygon, MultiPolygon
import matplotlib.cm as cm
from numba import njit, prange


colormap = cm.get_cmap('jet')

CLASS_COLOR = {
    "FreeSpace": [0.2, 0.4, 1.0],
    "Vehicle": [0.2, 1.0, 0.2],
    "Manmade": [1.0, 0.2, 0.2],
    "Default": [0.7, 0.7, 0.7]
}

def build_interpolated_pcd(pcd_points_xy, z_values):
    valid_mask = np.isfinite(z_values)

    pts = np.column_stack((
        pcd_points_xy[valid_mask],
        z_values[valid_mask]
    ))

    interp_pcd = o3d.geometry.PointCloud()
    interp_pcd.points = o3d.utility.Vector3dVector(pts)

    return interp_pcd

def merge_raw_and_interp_pcd(raw_points, interp_pcd):
    raw_pcd = o3d.geometry.PointCloud()
    raw_pcd.points = o3d.utility.Vector3dVector(raw_points)

    # raw = 파랑
    raw_colors = np.tile([0, 0, 1], (len(raw_points), 1))
    raw_pcd.colors = o3d.utility.Vector3dVector(raw_colors)

    # interp = 노랑
    interp_colors = np.tile([1, 1, 0], (len(interp_pcd.points), 1))
    interp_pcd.colors = o3d.utility.Vector3dVector(interp_colors)

    merged = raw_pcd + interp_pcd
    return merged

def normalize_height(z, z_min=-1.0, z_max=2.0):
    z = np.clip(z, z_min, z_max)
    return (z - z_min) / (z_max - z_min)


# =========================================================
# 1. 거리 기반 적응형 경사 필터 (Spike 제거용)
# =========================================================
def apply_bidirectional_gradient_filter(point3d, max_down_slope=0.35, max_up_slope=0.18, max_z=1.5):
    """
    - max_up_slope를 0.18(약 10도)로 더 조였습니다. 웬만한 램프는 10도 이내입니다.
    - max_z를 1.5m로 낮췄습니다. (Ego Vehicle 간섭 차단 목적)
    """
    if point3d is None or len(point3d) == 0:
        return point3d

    x, y, z = point3d[:, 0], point3d[:, 1], point3d[:, 2]
    dist_2d = np.sqrt(x ** 2 + y ** 2)
    dist_calc = np.maximum(dist_2d, 1.0)
    slope = z / dist_calc
    
    print("slope stats:", np.percentile(slope, [1, 5, 10, 50, 90, 95, 99]))
    print("max_up_slope:", max_up_slope)
    print("ratio over threshold:", np.mean(slope > max_up_slope))
    

    # 1. 차량 근처(Ego 영역) 및 비정상 상향 포인트 제거
    # Z가 0.2m보다 높으면서 경사가 급하거나, 절대 높이가 1.5m 이상이면 삭제
    valid_up = (z <= 0.2) | ((slope <= max_up_slope) & (z <= max_z))

    # 2. 비정상 하향(땅꺼짐) 제거
    valid_down = (z >= -0.3) | (slope >= -max_down_slope)

    mask = valid_up & valid_down
    return point3d[mask]


# =========================================================
# 2. 지형 적응형 파라미터 결정 함수
# =========================================================
def get_adaptive_fs_params(point3d, base_iqr_params):
    if point3d is None or len(point3d) < 15:
        return base_iqr_params["alpha"], base_iqr_params["beta"], 30.0

    z_std = np.std(point3d[:, 2])
    z_range = np.ptp(point3d[:, 2])

    # 경사로 혹은 굴곡이 심한 지형 판단
    if z_std > 0.12 or z_range > 0.4:
        # 경사로: 필터 마진 확대 및 보간 유연성 강화
        adaptive_alpha = base_iqr_params["alpha"] * 1.6
        adaptive_beta = base_iqr_params["beta"] * 1.6
        adaptive_lambda = 15.0  # 지형 추종성 UP
    else:
        # 평지: 안정성 우선
        adaptive_alpha = base_iqr_params["alpha"]
        adaptive_beta = base_iqr_params["beta"]
        adaptive_lambda = 30.0

    return adaptive_alpha, adaptive_beta, adaptive_lambda


def remove_ego_interference_fs(point3d):
    if point3d is None or len(point3d) == 0:
        return point3d

    pts = np.asarray(point3d, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]

    # 1) 기본 ego box 제거
    keep = (np.abs(x) > 1.8) | (np.abs(y) > 1.2)

    # 2) 차량 근처 원형 영역 추가 제거
    dist = np.sqrt(x ** 2 + y ** 2)
    keep &= (dist > 2.2)

    # 3) 차량 전방 간섭 영역 제거
    front_wedge = (y > -0.5) & (y < 4.0) & (np.abs(x) < 2.5) & (z > -0.2)
    keep &= ~front_wedge

    return pts[keep]


def clip_fs_by_median_adaptive(point3d, max_dev_up=0.25, max_dev_down=0.35,
                                flat_threshold=0.08):
    if point3d is None or len(point3d) == 0:
        return point3d

    pts = np.asarray(point3d, dtype=np.float64)
    z = pts[:, 2]

    z_std = np.std(z)

    # 🔥 핵심: flat terrain에서만 clip 적용
    if z_std < flat_threshold:
        med = np.median(z)
        keep = (z >= med - max_dev_down) & (z <= med + max_dev_up)
        filtered = pts[keep]
        return filtered if len(filtered) > 0 else pts

    # slope / ramp 영역은 그대로 유지
    return pts
    
def clip_fs_by_median(point3d, max_dev_up=0.25, max_dev_down=0.35):
    if point3d is None or len(point3d) == 0:
        return point3d

    pts = np.asarray(point3d, dtype=np.float64)
    z = pts[:, 2]
    med = np.median(z)
    keep = (z >= med - max_dev_down) & (z <= med + max_dev_up)
    filtered = pts[keep]
    return filtered if filtered.shape[0] > 0 else pts


def suppress_fs_bumps(query_xy, res_z, radius=1.0, max_dev=0.20, min_neighbors=5):
    if res_z is None or len(res_z) == 0:
        return res_z

    query_xy = np.asarray(query_xy, dtype=np.float64)
    out = np.asarray(res_z, dtype=np.float64).copy()
    valid_mask = np.isfinite(out) & (out > -999.0)

    if np.sum(valid_mask) < max(min_neighbors, 10):
        return out

    tree = cKDTree(query_xy[valid_mask])
    valid_z = out[valid_mask]

    for idx in np.where(valid_mask)[0]:
        nn = tree.query_ball_point(query_xy[idx], r=radius)
        if len(nn) < min_neighbors:
            continue
        local_med = np.median(valid_z[nn])
        if out[idx] > local_med + max_dev:
            out[idx] = local_med
        elif out[idx] < local_med - max_dev:
            out[idx] = local_med

    return out

system_config = {
    213485: {"class_name": "Curbspace", "height_range": [-1, 0.2], "k": 200, "k_threshold": 20, "max_distance": 0.3,
             "use_default_threshold": True},
    213486: {"class_name": "FreeSpace", "height_range": [None, None], "k": 20, "k_threshold": 1, "max_distance": 2,
             "use_default_threshold": False},
    213487: {"class_name": "Other", "height_range": [-1, 0], "k": 200, "k_threshold": 20, "max_distance": 0.3,
             "use_default_threshold": True},
    213488: {"class_name": "Drivable Occlusion Space", "height_range": [-999, -999], "k": 200, "k_threshold": 30,
             "max_distance": 0.3,
             "use_default_threshold": True},
    213489: {"class_name": "Non Drivable Occlusion Space", "height_range": [-999, -999], "k": 200, "k_threshold": 30,
             "max_distance": 0.3,
             "use_default_threshold": True},
    213490: {"class_name": "Manmade", "height_range": [0, 2], "k": 65, "k_threshold": 2, "max_distance": 0.15,
             "use_default_threshold": False},

    213491: {"class_name": "Obstade", "height_range": [0.2, 1.5], "k": 5, "k_threshold": 1, "max_distance": 0.15,
             "use_default_threshold": False},
    213492: {"class_name": "Car", "height_range": [0.3, 1.6], "k": 20, "k_threshold": 3, "max_distance": 0.25,
             "use_default_threshold": False},
    213493: {"class_name": "Truck", "height_range": [0.3, 2], "k": 20, "k_threshold": 3, "max_distance": 0.3,
             "use_default_threshold": False},
    213494: {"class_name": "Bus", "height_range": [0.3, 2], "k": 20, "k_threshold": 3, "max_distance": 0.3,
             "use_default_threshold": False},
    213495: {"class_name": "Terrain", "height_range": [0, 0.5], "k": 10, "k_threshold": 1, "max_distance": 0.15,
             "use_default_threshold": False},
    213496: {"class_name": "Vegetation", "height_range": [0, 2], "k": 10, "k_threshold": 1, "max_distance": 0.2,
             "use_default_threshold": False},
    213497: {"class_name": "Pedestrian", "height_range": [0.2, 1.8], "k": 5, "k_threshold": 1, "max_distance": 0.15,
             "use_default_threshold": False},
    213498: {"class_name": "Child", "height_range": [0, 1.5], "k": 5, "k_threshold": 1, "max_distance": 0.15,
             "use_default_threshold": False},
    213499: {"class_name": "bicycle", "height_range": [0.2, 1.2], "k": 5, "k_threshold": 1, "max_distance": 0.15,
             "use_default_threshold": False},
    213500: {"class_name": "motorcycle", "height_range": [0.2, 1.5], "k": 5, "k_threshold": 1, "max_distance": 0.15,
             "use_default_threshold": False},
    213501: {"class_name": "Stopper", "height_range": [0, 0.25], "k": 3, "k_threshold": 1, "max_distance": 0.08,
             "use_default_threshold": False},
    213502: {"class_name": "Pillar", "height_range": [0.2, 2], "k": 10, "k_threshold": 1, "max_distance": 0.12,
             "use_default_threshold": False},

    213503: {"class_name": "Ego Vehicle", "height_range": [None, None], "k": 20, "k_threshold": 1, "max_distance": 0.3,
             "use_default_threshold": True},
    213504: {"class_name": "Drivable UnknownSpace", "height_range": [-1, 0], "k": 200, "k_threshold": 20,
             "max_distance": 0.3,
             "use_default_threshold": True},
    213505: {"class_name": "Non Drivable UnknownSpace", "height_range": [-1, 0], "k": 200, "k_threshold": 20,
             "max_distance": 0.3,
             "use_default_threshold": True},
    213506: {"class_name": "Downhill", "height_range": [-2, 0.1], "k": 200, "k_threshold": 3,
             "max_distance": 0.4,
             "use_default_threshold": False},
    213507: {"class_name": "Uphill", "height_range": [0.1, 2], "k": 200, "k_threshold": 3, "max_distance": 0.4,
             "use_default_threshold": False},
}

# system_config = {
#     213485: {"class_name": "Curbspace", "height_range": [-1, 0.2], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213486: {"class_name": "FreeSpace", "height_range": [None, None], "k": 20, "k_threshold": 1, "max_distance": 2,
#              "use_default_threshold": False},
#     213487: {"class_name": "Other", "height_range": [-1, 0], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213488: {"class_name": "Drivable Occlusion Space", "height_range": [-999, -999], "k": 200, "k_threshold": 30,
#              "max_distance": 0.3,
#              "use_default_threshold": True},
#     213489: {"class_name": "Non Drivable Occlusion Space", "height_range": [-999, -999], "k": 200, "k_threshold": 30,
#              "max_distance": 0.3,
#              "use_default_threshold": True},
#     213490: {"class_name": "Manmade", "height_range": [0, 2], "k": 65, "k_threshold": 2, "max_distance": 0.15,
#              "use_default_threshold": True},
#     213491: {"class_name": "Obstade", "height_range": [0.2, 1.5], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213492: {"class_name": "Car", "height_range": [0.3, 1.6], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": False},
#     213493: {"class_name": "Truck", "height_range": [0.3, 2], "k": 200, "k_threshold": 100, "max_distance": 0.3,
#              "use_default_threshold": False},
#     213494: {"class_name": "Bus", "height_range": [0.3, 2], "k": 200, "k_threshold": 100, "max_distance": 0.3,
#              "use_default_threshold": False},
#     213495: {"class_name": "Terrain", "height_range": [0, 0.2], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213496: {"class_name": "Vegetation", "height_range": [0, 2], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213497: {"class_name": "Pedestrian", "height_range": [0.2, 1.8], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213498: {"class_name": "Child", "height_range": [0, 1.5], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213499: {"class_name": "bicycle", "height_range": [0.2, 1.2], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213500: {"class_name": "motorcycle", "height_range": [0.2, 1.5], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213501: {"class_name": "Stopper", "height_range": [0, 0.25], "k": 10, "k_threshold": 8, "max_distance": 0.1,
#              "use_default_threshold": True},
#     213502: {"class_name": "Pillar", "height_range": [0.2, 2], "k": 200, "k_threshold": 20, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213503: {"class_name": "Ego Vehicle", "height_range": [None, None], "k": 20, "k_threshold": 1, "max_distance": 0.3,
#              "use_default_threshold": True},
#     213504: {"class_name": "Drivable UnknownSpace", "height_range": [-1, 0], "k": 200, "k_threshold": 20,
#              "max_distance": 0.3,
#              "use_default_threshold": True},
#     213505: {"class_name": "Non Drivable UnknownSpace", "height_range": [-1, 0], "k": 200, "k_threshold": 20,
#              "max_distance": 0.3,
#              "use_default_threshold": True},
#     213506: {"class_name": "Downhill", "height_range": [-2, 0.1], "k": 200, "k_threshold": 3, "max_distance": 0.4,
#              "use_default_threshold": False},
#     213507: {"class_name": "Uphill", "height_range": [0.1, 2], "k": 200, "k_threshold": 3, "max_distance": 0.4,
#              "use_default_threshold": False},
# }

class_to_id = {
    "Curbspace": 213485,
    "FreeSpace": 213486,
    "Other": 213487,
    "Drivable Occlusion Space": 213488,
    "Non Drivable Occlusion Space": 213489,
    "Manmade": 213490,
    "Obstade": 213491,
    "Car": 213492,
    "Truck": 213493,
    "Bus": 213494,
    "Terrain": 213495,
    "Vegetation": 213496,
    "Pedestrian": 213497,
    "Child": 213498,
    "bicycle": 213499,
    "motorcycle": 213500,
    "Stopper": 213501,
    "Pillar": 213502,
    "Ego Vehicle": 213503,
    "Drivable UnknownSpace": 213504,
    "Non Drivable UnknownSpace": 213505,
    "Downhill": 213506,
    "Uphill": 213507
}

TOP70_TARGET_CLASS_NAMES = {
    "Manmade",
    # "Obstade",
    "Car",
    "Truck",
    "Bus",
    "Pedestrian",
    "Child",
    "bicycle",
    "motorcycle",
    "Pillar"
}
TOP70_TARGET_CLASS_IDS = {class_to_id[name] for name in TOP70_TARGET_CLASS_NAMES}

TOP70_TARGET_CLASS_NAMES_IMPROVE_HEIGHT = {
    "Obstade"
}
TOP70_TARGET_CLASS_IDS_IMPROVE_HEIGHT = {class_to_id[name] for name in TOP70_TARGET_CLASS_NAMES_IMPROVE_HEIGHT}


class_map = {
    "Curbspace": {"id": 100, "color": (255, 255, 255)},
    "FreeSpace": {"id": 101, "color": (0, 255, 0)},
    "Other": {"id": 200, "color": (0, 255, 255)},
    "Drivable Occlusion Space": {"id": 111, "color": (255, 128, 128)},
    "Non Drivable Occlusion Space": {"id": 112, "color": (0, 0, 0)},
    "Manmade": {"id": 106, "color": (125, 125, 125)},
    "Obstade": {"id": 107, "color": (0, 0, 255)},
    "Car": {"id": 201, "color": (255,0,0)},
    "Truck": {"id": 202, "color": (255, 0, 255)},
    "Bus": {"id": 203, "color": (25, 100, 210)},
    "Terrain": {"id": 102, "color": (32, 128, 32)},
    "Vegetation": {"id": 103, "color": (0, 128, 128)},
    "Pedestrian": {"id": 204, "color": (130,130,255)},
    "Child": {"id": 205, "color": (153, 204, 255)},
    "bicycle": {"id": 206, "color": (255, 205, 255)},
    "motorcycle": {"id": 207, "color": (235, 200, 200)},
    "Stopper": {"id": 208, "color": (7, 7, 171)},
    "Pillar": {"id": 108, "color": (255,200,0)},
    "Ego Vehicle": {"id": 109, "color": (64, 0, 128)},
    "Drivable UnknownSpace": {"id": 104, "color": (255, 128, 0)},
    "Non Drivable UnknownSpace": {"id": 105, "color": (128, 0, 0)},
    "Downhill": {"id": 209, "color": (136, 98, 36)},
    "Uphill": {"id": 210, "color": (255, 192, 217)},
}


color_define = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 165, 255),
    (128, 0, 128),
    (0, 128, 0),
    (128, 0, 0),
    (0, 0, 128),
    (192, 192, 192),
    (105, 105, 105),
    (255, 192, 203),
    (203, 192, 255),
    (255, 255, 128),
    (153, 204, 255),
    (204, 255, 153),
    (153, 102, 204),
    (51, 153, 255),
    (255, 99, 71),
    (113, 114, 115),
    (55, 115, 225)
]

resolution = 0.025
x_range = [-20, 20]
y_range = [-20, 20]


prefix = "2025-04-22-12-21-04"
img_folder = r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//images".format(prefix)
coco_json_path = r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//{}_coco_import.json".format(prefix, prefix)
fish_eye_folder = r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//{}_fish_eye//".format(prefix, prefix)
pcd_folder = r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//pcd_color_122104".format(prefix)

class_remove = [class_to_id["Ego Vehicle"], class_to_id["Other"], class_to_id["Uphill"], class_to_id["Downhill"]]
list_pcd_file = os.listdir(pcd_folder)
list_img_fsd = sorted(os.listdir(img_folder))
pattern = r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}"
seq_name = re.findall(pattern, img_folder)[0]
num_rays_to_draw = 360
num_layers_to_draw = 800
image_size = 1600
distance = 3.16

dict_image_name_boundary = {}

height_output = "fsd_height_{}".format(seq_name)
os.makedirs(height_output, exist_ok=True)

height_estimation_output = "fsd_height_{}".format(seq_name)
os.makedirs(height_estimation_output, exist_ok=True)

vis_height_output = os.path.join(height_estimation_output, "cartesian_viz")
os.makedirs(vis_height_output, exist_ok=True)

VERBOSE_MAIN = True
VERBOSE_FRAME_SUMMARY = True


def log_main(*args, **kwargs):
    if VERBOSE_MAIN:
        print(*args, **kwargs)


def create_frame_log():
    return {
        "iqr": {},
        "sor": {}
    }


def add_iqr_log(frame_log, class_name, before_cnt, after_cnt, skipped=False):
    info = frame_log["iqr"].setdefault(class_name, {
        "count": 0,
        "before": 0,
        "after": 0,
        "skipped": 0
    })
    info["count"] += 1
    info["before"] += int(before_cnt)
    info["after"] += int(after_cnt)
    if skipped:
        info["skipped"] += 1


def add_sor_log(frame_log, class_name, before_cnt, after_cnt):
    info = frame_log["sor"].setdefault(class_name, {
        "count": 0,
        "before": 0,
        "after": 0
    })
    info["count"] += 1
    info["before"] += int(before_cnt)
    info["after"] += int(after_cnt)


def print_frame_summary(frame_log, img_name):
    if not VERBOSE_FRAME_SUMMARY:
        return

    print(f"[Frame Summary] {img_name}")

    if frame_log["iqr"]:
        print("  IQR:")
        for class_name, info in sorted(frame_log["iqr"].items()):
            print(
                f"    - {class_name}: "
                f"{info['count']} obj | "
                f"{info['before']} -> {info['after']} | "
                f"skipped={info['skipped']}"
            )

    if frame_log["sor"]:
        print("  SOR:")
        for class_name, info in sorted(frame_log["sor"].items()):
            print(
                f"    - {class_name}: "
                f"{info['count']} obj | "
                f"{info['before']} -> {info['after']}"
            )


# =========================================================
# IQR PARAMS
# =========================================================
MIN_POINTS_FOR_IQR = 20

IQR_CLASS_PARAMS = {
    "Curbspace": {"alpha": 1.5, "beta": 1.5},
    "FreeSpace": {"alpha": 2.0, "beta": 2.0},
    "Other": {"alpha": 1.5, "beta": 1.5},
    "Drivable Occlusion Space": {"alpha": 2.5, "beta": 2.5},
    "Non Drivable Occlusion Space": {"alpha": 2.5, "beta": 2.5},
    "Manmade": {"alpha": 1.5, "beta": 1.0},
    "Obstade": {"alpha": 1.4, "beta": 1.2},
    "Car": {"alpha": 1.5, "beta": 1.2},
    "Truck": {"alpha": 1.8, "beta": 1.4},
    "Bus": {"alpha": 1.8, "beta": 1.3},
    "Terrain": {"alpha": 2.0, "beta": 1.6},
    "Vegetation": {"alpha": 2.2, "beta": 2.2},
    "Pedestrian": {"alpha": 1.3, "beta": 1.4},
    "Child": {"alpha": 1.3, "beta": 1.4},
    "bicycle": {"alpha": 1.2, "beta": 1.3},
    "motorcycle": {"alpha": 1.3, "beta": 1.4},
    "Stopper": {"alpha": 1.1, "beta": 1.0},
    "Pillar": {"alpha": 1.2, "beta": 1.8},
    "Ego Vehicle": {"alpha": 2.0, "beta": 2.0},
    "Drivable UnknownSpace": {"alpha": 1.8, "beta": 1.5},
    "Non Drivable UnknownSpace": {"alpha": 1.8, "beta": 1.5},
    "Downhill": {"alpha": 3.0, "beta": 3.0},
    "Uphill": {"alpha": 3.0, "beta": 3.0},
}

class_to_id = {v["class_name"]: k for k, v in system_config.items()}


def process_frame_v21(all_points, cartesian_points, sorted_list, dict_boundary_fs, img_name):
    dict_z = {}
    resolution, h_img = 0.1, 1080
    x_range, y_range, distance = [-40, 40], [0, 80], 0.0
    point3d_ego = np.array([0, 0, 0])

    for segment in sorted_list:
        class_id = segment[0]
        class_name = system_config[class_id]["class_name"]

        if class_id == class_to_id["FreeSpace"]:
            # --- [FS 전용 처리 시작] ---
            coco_fs_polygon = np.array(segment[1], dtype=np.float64)
            list_point_in_roi = find_points_in_polygon_pygeos(cartesian_points, coco_fs_polygon)
            if not list_point_in_roi: continue

            # Support Point 추출
            support_poly = np.array(dict_boundary_fs.get(img_name, segment[1]), dtype=np.float64)
            px_s = support_poly[:, 0] * resolution + x_range[0]
            py_s = (h_img - support_poly[:, 1]) * resolution + y_range[0] + distance

            # [840라인 근처] 데이터 로드 직후
            _, point3d_raw = get_filtered_pc_points_v4_ultra(all_points, px_s, py_s, -1, 2.0, point3d_ego)

            # A. Ego Vehicle 영역 강제 제거 (차량 본체 포인트가 지면으로 오인되는 것 방지)
            if point3d_raw is not None and len(point3d_raw) > 0:
                # A. 차량 본체(Ego) 영역 강제 제거
                ego_mask = (np.abs(point3d_raw[:, 0]) > 1.5) | (np.abs(point3d_raw[:, 1]) > 1.0)
                temp_points = point3d_raw[ego_mask]

                # B. 양방향 경사 필터 적용
                point3d_clean = apply_bidirectional_gradient_filter(
                    temp_points,
                    max_down_slope=0.35,
                    max_up_slope=0.18,
                    max_z=1.5
                )

            # C. [중요] 이후 모든 필터(IQR, SOR)는 point3d_raw가 아닌 point3d_clean을 입력으로 받아야 함
            iqr_base = IQR_CLASS_PARAMS.get(class_name, 0.15)
            # 적응형 파라미터 계산 시에도 clean 사용
            dyn_alpha, dyn_beta, dyn_lambda = get_adaptive_fs_params(point3d_clean, iqr_base)

            # IQR/SOR 필터링 결과 업데이트
            point3d_f = apply_iqr_filter_ndarray(point3d_clean, class_name, alpha=dyn_alpha, beta=dyn_beta)
            point3d = apply_sor_filter_ndarray(point3d_f, class_name=class_name, frame_log=frame_log)

            if point3d is None or len(point3d) == 0: continue

            # D. Interpolation 그리드 준비
            points_array = np.array(list_point_in_roi, dtype=np.float64)
            px_pcd = points_array[:, 0] * resolution + x_range[0]
            py_pcd = (h_img - points_array[:, 1]) * resolution + y_range[0] + distance
            pcd_points = np.column_stack((px_pcd, py_pcd))

            # E. 적응형 보간 실행 (reg_lambda 가변 적용)
            smoothing_radius = max(0.8, min(1.2, dyn_lambda * 0.02))
            
            final_pcd = run_poly_interpolation(
            point3d,
            pcd_points,
            k=500,
            smoothing_radius=smoothing_radius,
            reg_lambda=dyn_lambda,
            alpha=dyn_alpha,
            beta=dyn_beta
            )
                
#            final_pcd = run_poly_interpolation(
#                point3d, pcd_points, k=500, smoothing_radius=5.0,
#                reg_lambda=dyn_lambda, alpha=dyn_alpha, beta=dyn_beta
#            )

            # F. 결과 매핑 및 NaN 보정 (기존 로직 유지)
            final_pcd_z = fill_nan_fs_with_nearest_raw(point3d, pcd_points, final_pcd[:, 2])

            # dict_z 업데이트 로직...
            # --- [FS 전용 처리 종료] ---

        else:
            # 기타 클래스 (기존 소스코드 로직 유지)
            pass

    return dict_z


IQR_MIN_REMAIN_RATIO = {
    "Curbspace": 0.75,
    "FreeSpace": 0.60,
    "Other": 0.70,
    "Drivable Occlusion Space": 0.40,
    "Non Drivable Occlusion Space": 0.40,
    "Manmade": 0.70,
    "Obstade": 0.75,
    "Car": 0.75,
    "Truck": 0.80,
    "Bus": 0.80,
    "Terrain": 0.60,
    "Vegetation": 0.50,
    "Pedestrian": 0.80,
    "Child": 0.80,
    "bicycle": 0.80,
    "motorcycle": 0.80,
    "Stopper": 0.85,
    "Pillar": 0.85,
    "Ego Vehicle": 0.60,
    "Drivable UnknownSpace": 0.65,
    "Non Drivable UnknownSpace": 0.65,
    "Downhill": 0.60,
    "Uphill": 0.60,
}


def get_iqr_params_by_class_name(class_name):
    return IQR_CLASS_PARAMS.get(class_name, {"alpha": 1.5, "beta": 1.5})


def get_iqr_min_remain_ratio(class_name):
    return IQR_MIN_REMAIN_RATIO.get(class_name, 0.70)


def apply_iqr_filter_ndarray(points_ndarray, class_name, frame_log=None, min_points=MIN_POINTS_FOR_IQR, alpha=None,
                             beta=None):
    if points_ndarray is None or len(points_ndarray) == 0:
        return points_ndarray

    pts = np.asarray(points_ndarray, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return points_ndarray

    if pts.shape[0] < min_points:
        if frame_log is not None:
            add_iqr_log(frame_log, class_name, pts.shape[0], pts.shape[0], skipped=True)
        return pts

    params = get_iqr_params_by_class_name(class_name)
    alpha = float(params["alpha"] if alpha is None else alpha)
    beta = float(params["beta"] if beta is None else beta)
    min_remain_ratio = float(get_iqr_min_remain_ratio(class_name))

    z = pts[:, 2]
    q1 = np.percentile(z, 25)
    q3 = np.percentile(z, 75)
    iqr = q3 - q1

    if iqr < 1e-6:
        if frame_log is not None:
            add_iqr_log(frame_log, class_name, pts.shape[0], pts.shape[0], skipped=True)
        return pts

    lower = q1 - alpha * iqr
    upper = q3 + beta * iqr

    mask = (z >= lower) & (z <= upper)
    filtered = pts[mask]

    if filtered.shape[0] == 0:
        if frame_log is not None:
            add_iqr_log(frame_log, class_name, pts.shape[0], pts.shape[0], skipped=True)
        return pts

    remain_ratio = filtered.shape[0] / pts.shape[0]
    if remain_ratio < min_remain_ratio:
        if frame_log is not None:
            add_iqr_log(frame_log, class_name, pts.shape[0], pts.shape[0], skipped=True)
        return pts

    if frame_log is not None:
        add_iqr_log(frame_log, class_name, pts.shape[0], filtered.shape[0], skipped=False)

    return filtered


def rotate_pcd_90_cw(input_file, output_file):
    try:
        pcd = o3d.io.read_point_cloud(input_file)
        angle_rad = np.pi / 2
        R = pcd.get_rotation_matrix_from_xyz((0, 0, angle_rad))
        pcd.rotate(R, center=(0, 0, 0))
        o3d.io.write_point_cloud(output_file, pcd)
    except Exception as e:
        print(f"❌ Lỗi xảy ra: {e}. Vui lòng kiểm tra tên tệp đầu vào.")


def expand_polygon(points, distance=2):
    poly = Polygon(points)
    expanded_poly = poly.buffer(distance, join_style=2)
    if expanded_poly.is_empty:
        return []
    return list(expanded_poly.exterior.coords)[:-1]


def shrink_polygon(points, distance=8):
    if points is None or len(points) < 3:
        return np.asarray(points, dtype=np.float64)

    try:
        poly = Polygon(points)
        if poly.is_empty or not poly.is_valid:
            poly = poly.buffer(0)

        if poly.is_empty:
            return np.asarray(points, dtype=np.float64)

        shrunk_poly = poly.buffer(-distance, join_style=2)

        if shrunk_poly.is_empty:
            return np.asarray(points, dtype=np.float64)

        if isinstance(shrunk_poly, Polygon):
            coords = list(shrunk_poly.exterior.coords)[:-1]
            if len(coords) >= 3:
                return np.asarray(coords, dtype=np.float64)
            return np.asarray(points, dtype=np.float64)

        if isinstance(shrunk_poly, MultiPolygon):
            largest_poly = max(shrunk_poly.geoms, key=lambda g: g.area, default=None)
            if largest_poly is not None and not largest_poly.is_empty:
                coords = list(largest_poly.exterior.coords)[:-1]
                if len(coords) >= 3:
                    return np.asarray(coords, dtype=np.float64)

        return np.asarray(points, dtype=np.float64)

    except Exception:
        return np.asarray(points, dtype=np.float64)


def apply_sor_filter_ndarray(points_ndarray, class_name=None, frame_log=None, nb_neighbors=500, std_ratio=5):
    if points_ndarray is None or len(points_ndarray) == 0:
        return points_ndarray

    if points_ndarray.shape[0] < max(5, nb_neighbors // 2):
        if frame_log is not None and class_name is not None:
            add_sor_log(frame_log, class_name, points_ndarray.shape[0], points_ndarray.shape[0])
        return points_ndarray

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_ndarray[:, :3])

    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )

    clean_points = points_ndarray[ind]

    if frame_log is not None and class_name is not None:
        add_sor_log(frame_log, class_name, points_ndarray.shape[0], clean_points.shape[0])

    return clean_points


def apply_basic_noise_filter_for_top70(point3d, class_id, class_name, frame_log=None):
    if point3d is None or point3d.shape[0] == 0:
        return point3d

    if class_id not in TOP70_TARGET_CLASS_IDS:
        return point3d

    n = point3d.shape[0]
    if n < 30:
        return point3d

    if class_id == class_to_id["Manmade"]:
        nb_neighbors = min(30, max(10, n // 10))
        std_ratio = 1.5
    elif class_id in [class_to_id["Pedestrian"], class_to_id["Child"], class_to_id["bicycle"],
                      class_to_id["motorcycle"]]:
        nb_neighbors = min(20, max(8, n // 12))
        std_ratio = 1.3
    else:
        nb_neighbors = min(50, max(12, n // 10))
        std_ratio = 1.5

    return apply_sor_filter_ndarray(
        point3d,
        class_name=class_name,
        frame_log=frame_log,
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )


def process_pcd_with_ego_filter(input_file, output_file, ego_center=(0, 0, 0), radius=5):
    try:
        pcd = o3d.io.read_point_cloud(input_file)

        angle_rad = np.pi / 2
        R = pcd.get_rotation_matrix_from_xyz((0, 0, angle_rad))
        pcd.rotate(R, center=(0, 0, 0))

        points = np.asarray(pcd.points)

        ego_x, ego_y, ego_z = ego_center

        dist_sq = (points[:, 0] - ego_x) ** 2 + (points[:, 1] - ego_y) ** 2
        is_inside_radius = dist_sq <= (radius ** 2)
        is_below_ego = points[:, 2] < ego_z

        points_to_remove = is_inside_radius & is_below_ego
        filtered_points = points[~points_to_remove]

        pcd.points = o3d.utility.Vector3dVector(filtered_points)

        o3d.io.write_point_cloud(output_file, pcd)
        log_main(f"✅ PCD processed: {output_file}")

    except Exception as e:
        print(f"❌ Lỗi: {e}")


def format_datetime_string(s):
    parts = s.split('-')
    date_part = "".join(parts[:3])
    time_part = "".join(parts[3:])
    return f"{date_part}_{time_part}"


def find_intersection(p1, p2, center, ray_end):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = center
    x4, y4 = ray_end

    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if den == 0:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den

    if 0 <= t <= 1 and u >= 0:
        intersection_x = x1 + t * (x2 - x1)
        intersection_y = y1 + t * (y2 - y1)
        return (intersection_x, intersection_y)
    return None


def draw_faded_polar_grid_with_mask(image_path, num_rays, list_polyline, resolution):
    try:
        base_image = Image.open(image_path).convert("RGBA")
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy tệp tại đường dẫn: {image_path}")
        return None
    except Exception as e:
        print(f"Lỗi khi mở hình ảnh: {e}")
        return None

    width, height = base_image.size
    center_x, center_y = int(width / 2), int(height / 2)
    center = (center_x, center_y)

    max_radius = min(center_x, center_y)
    intersections_coords = []

    if num_rays > 0:
        for angle_idx in range(num_rays):
            angle_deg = 270 + angle_idx * (360 / num_rays)
            normalized_angle_deg = angle_deg % 360
            angle_rad = math.radians(normalized_angle_deg)

            end_x_radius = center_x + max_radius * math.cos(angle_rad)
            end_y_radius = center_y - max_radius * math.sin(angle_rad)

            closest_intersection_info = None
            min_dist_sq = float('inf')

            for polyline_idx, polyline_points in enumerate(list_polyline):
                if len(polyline_points) > 1:
                    for i in range(len(polyline_points)):
                        if i == len(polyline_points) - 1:
                            seg_start = polyline_points[i]
                            seg_end = polyline_points[0]
                        else:
                            seg_start = polyline_points[i]
                            seg_end = polyline_points[i + 1]

                        intersection_point = find_intersection(seg_start, seg_end, center, (end_x_radius, end_y_radius))
                        if intersection_point:
                            dist_sq = (intersection_point[0] - center_x) ** 2 + (intersection_point[1] - center_y) ** 2
                            if dist_sq <= max_radius ** 2 and dist_sq < min_dist_sq:
                                min_dist_sq = dist_sq
                                closest_intersection_info = (
                                    intersection_point[0], intersection_point[1], polyline_idx
                                )

            if closest_intersection_info:
                inter_x, inter_y, _ = closest_intersection_info
            else:
                inter_x, inter_y = end_x_radius, end_y_radius

            intersections_coords.append((inter_x, inter_y))

    return intersections_coords


def save_highlighted_cluster_at_origin(input_path, output_path, target_points):
    """
    Trích xuất các điểm được highlight, đặt trọng tâm về (0,0,0) và lưu lại.
    """
    # 1. Load file pcd gốc
    pcd = o3d.io.read_point_cloud(input_path)
    if not pcd.has_points():
        print("Lỗi: Không thể load file hoặc file không có dữ liệu.")
        return

    # 2. Tìm các index của điểm gần với target_points nhất
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    selected_indices = []

    target_points = np.asarray(target_points)
    for pt in target_points:
        [k, idx, _] = pcd_tree.search_knn_vector_3d(pt, 1)
        if k > 0:
            selected_indices.append(idx[0])

    if not selected_indices:
        print("Không tìm thấy điểm nào khớp để trích xuất.")
        return

    # Loại bỏ index trùng lặp (nếu có)
    selected_indices = list(set(selected_indices))

    # 3. Tạo một PointCloud mới chỉ chứa các điểm đã chọn
    extracted_pcd = pcd.select_by_index(selected_indices)

    # Gán màu đỏ cho toàn bộ cụm điểm mới này
    # extracted_pcd.paint_uniform_color([1, 0, 0])

    # 4. Logic dịch chuyển về trọng tâm (Centroid)
    # Tính toán giá trị trung bình của tọa độ các điểm
    points = np.asarray(extracted_pcd.points)
    centroid = np.mean(points, axis=0)

    # Dịch chuyển (Translate): trừ đi tọa độ trọng tâm để đưa về (0,0,0)
    extracted_pcd.translate(-centroid)

    print(f"Trọng tâm cũ: {centroid}")
    print(f"Số lượng điểm trích xuất: {len(points)}")

    # 5. Lưu file pcd mới
    success = o3d.io.write_point_cloud(output_path, extracted_pcd)
    if success:
        print(f"Đã lưu cụm điểm tại: {output_path}")
    else:
        print("Lỗi khi lưu file.")

    # 6. Hiển thị kiểm tra (có thêm trục tọa độ để bạn thấy nó nằm ở gốc 0,0,0)
    # mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
    # o3d.visualization.draw_geometries([extracted_pcd, mesh_frame],
    #                                   window_name="Centroid at Origin",
    #                                   width=800, height=600)
def highlight_and_save_pcd(input_path, output_path, target_points):
    """
    input_path: Đường dẫn file pcd gốc
    output_path: Đường dẫn lưu file pcd mới (có màu)
    target_points: Danh sách các điểm cần highlight [[x, y, z], ...]
    """
    # 1. Load file pcd gốc
    pcd = o3d.io.read_point_cloud(input_path)
    if not pcd.has_points():
        print("Lỗi: Không thể load file hoặc file không có dữ liệu.")
        return

    # Khởi tạo màu nền (màu xám) cho tất cả các điểm
    # Điều này quan trọng vì nếu file gốc không có màu,
    # Open3D cần một mảng màu để lưu lại sau này.
    pcd.paint_uniform_color([0.7, 0.7, 0.7])

    # 2. Tìm các điểm gần nhất bằng KDTree
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    colors = np.asarray(pcd.colors)
    target_points = np.asarray(target_points)

    found_count = 0
    for pt in target_points:
        # Tìm 1 láng giềng gần nhất (k=1)
        [k, idx, _] = pcd_tree.search_knn_vector_3d(pt, 1)
        if k > 0:
            colors[idx[0]] = [1, 0, 0]  # Gán màu đỏ [R, G, B]
            found_count += 1

    # Cập nhật lại màu vào đối tượng pcd
    pcd.colors = o3d.utility.Vector3dVector(colors)
    print(f"Đã tìm thấy và highlight {found_count}/{len(target_points)} điểm.")

    # 3. Lưu file PCD mới (Lưu ý: định dạng này sẽ lưu cả tọa độ và màu sắc)
    # Bạn có thể lưu dạng .pcd hoặc .ply
    success = o3d.io.write_point_cloud(output_path, pcd)
    if success:
        print(f"Đã lưu file thành công tại: {output_path}")
    else:
        print("Lỗi khi lưu file.")

    # 4. Hiển thị kiểm tra
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Check Highlight & Saved PCD", width=1000, height=700)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.point_size = 4.0
    opt.background_color = np.asarray([0.05, 0.05, 0.05])

    vis.run()
    vis.destroy_window()


def visualize_polar_data_black_bg(npy_file_path, save_path, image_size=1600):
    try:
        height_data = np.load(npy_file_path)
    except Exception as e:
        print(f"Lỗi load file: {e}")
        return

    FIXED_MIN = -1
    FIXED_MAX = 2

    data_clipped = np.clip(height_data, FIXED_MIN, FIXED_MAX)
    norm_data_float = ((data_clipped.astype(np.float32) - FIXED_MIN) / (FIXED_MAX - FIXED_MIN) * 255.0)

    src_polar_img = norm_data_float.T
    center = (image_size // 2, image_size // 2)
    max_radius_pixels = image_size // 2

    cartesian_gray_float = cv2.warpPolar(
        src_polar_img,
        (image_size, image_size),
        center,
        max_radius_pixels,
        flags=cv2.WARP_INVERSE_MAP + cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR
    )

    cartesian_gray = cartesian_gray_float.astype(np.uint8)
    flipped_gray = cv2.flip(cartesian_gray, 0)
    rotated_gray = cv2.rotate(flipped_gray, cv2.ROTATE_90_CLOCKWISE)
    colored_image = cv2.applyColorMap(rotated_gray, cv2.COLORMAP_VIRIDIS)

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    cv2.circle(mask, center, max_radius_pixels, (255), thickness=-1)
    final_image = cv2.bitwise_and(colored_image, colored_image, mask=mask)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, final_image)
    log_main(f"✅ Radar view saved: {save_path}")

@njit(parallel=True, fastmath=True)
def numba_suppress_bumps_core(xy, z, valid_mask, radius, max_dev, min_neighbors):
    n = len(z)
    out = z.copy()

    # Bán kính bình phương để tránh tính căn bậc hai (tăng tốc độ)
    r_sq = radius ** 2

    # Duyệt song song trên các điểm hợp lệ (parallel=True)
    for i in prange(n):
        if not valid_mask[i]:
            continue

        # Thu thập các điểm lân cận trong bán kính
        # Lưu ý: Với tập điểm cực lớn, nên dùng Grid-Spatial-Hash để giới hạn số vòng lặp này
        neighbors_z = []
        for j in range(n):
            if not valid_mask[j]:
                continue

            dx = xy[i, 0] - xy[j, 0]
            dy = xy[i, 1] - xy[j, 1]
            dist_sq = dx * dx + dy * dy

            if dist_sq <= r_sq:
                neighbors_z.append(z[j])

        if len(neighbors_z) < min_neighbors:
            continue

        # Tính median thủ công (Numba hỗ trợ np.median nhưng tạo list động sẽ chậm hơn)
        # Chuyển sang mảng để tính toán
        neigh_arr = np.array(neighbors_z)
        local_med = np.median(neigh_arr)

        if z[i] > local_med + max_dev or z[i] < local_med - max_dev:
            out[i] = local_med

    return out


def suppress_fs_bumps_numba(query_xy, res_z, radius=1.0, max_dev=0.20, min_neighbors=5):
    if res_z is None or len(res_z) == 0:
        return res_z

    query_xy = np.asarray(query_xy, dtype=np.float64)
    res_z = np.asarray(res_z, dtype=np.float64)
    valid_mask = np.isfinite(res_z) & (res_z > -999.0)

    if np.sum(valid_mask) < max(min_neighbors, 10):
        return res_z.copy()

    # Gọi hàm đã được Jit biên dịch
    return numba_suppress_bumps_core(query_xy, res_z, valid_mask, radius, max_dev, min_neighbors)

def find_points_in_polygon_pygeos(points_list, polygon_vertices):
    poly = pygeos.polygons(polygon_vertices)
    points_array = np.array(points_list)
    points_geos = pygeos.points(points_array[:, 0], points_array[:, 1])
    contains_mask = pygeos.contains(poly, points_geos)
    points_inside = points_array[contains_mask]
    return [tuple(p) for p in points_inside]


def calculate_polar_grid_intersections(center, max_radius, num_layers, num_rays):
    center_x, center_y = center

    intersections_polar = []
    intersections_cartesian = []
    intersections_images = []

    dict_cartesian_index = {}
    dict_index_images = {}
    dict_images_index = {}

    radius_step = max_radius / num_layers
    angle_step_deg = 360 / num_rays
    start_angle_deg = 270

    for i in range(1, num_layers + 1):
        radius = i * radius_step
        for j in range(num_rays):
            angle_deg = (start_angle_deg + j * angle_step_deg) % 360
            angle_rad = math.radians(angle_deg)

            x_offset = radius * math.cos(angle_rad)
            y_offset = -radius * math.sin(angle_rad)

            x = center_x + x_offset
            y = center_y + y_offset

            x_img = int(round(center_x + x_offset))
            y_img = int(round(center_y + y_offset))

            intersections_cartesian.append((x, y))
            intersections_images.append((x_img, y_img))

            cartesian_key = (x, y)
            index_key = (i - 1, j)
            image_value = (x_img, y_img)

            dict_cartesian_index[cartesian_key] = index_key
            dict_index_images[index_key] = image_value
            dict_images_index[image_value] = index_key

    return intersections_polar, intersections_cartesian, dict_cartesian_index, dict_images_index, intersections_images, dict_index_images


def convert_list(original_list):
    original_list = original_list[0]
    converted_list = []

    for i in range(0, len(original_list) - (len(original_list) % 2), 2):
        converted_list.append((original_list[i], original_list[i + 1]))

    if len(original_list) % 2 != 0:
        log_main(f"Lưu ý: Danh sách ban đầu có số phần tử lẻ. Phần tử cuối cùng là: {original_list[-1]}")

    return converted_list


def load_coco_import_segment(coco_file, class_remove):
    object_dict = {}
    images_dict = {}
    categories_dict = {}
    categories_class_with_id = {}
    list_segment_annotations = {}
    list_segment_annotations_only_seg = {}
    segment_ego = None

    with open(coco_file, "r") as f:
        data = json.load(f)
        categories = data["categories"]

        for idx, item in enumerate(categories):
            categories_dict[item["id"]] = (item["name"], idx)
            categories_class_with_id[item["name"]] = item["id"]

        images = data["images"]
        for item in images:
            images_dict[item["id"]] = item["file_name"].split("/")[-1]

        annotations = data["annotations"]
        for item in annotations:
            image_name = images_dict[item["image_id"]]

            if image_name not in object_dict:
                object_dict[image_name] = []
                list_segment_annotations[image_name] = []
                list_segment_annotations_only_seg[image_name] = []

            if item["category_id"] not in class_remove:
                object_dict[image_name].append({
                    "class": categories_dict[item["category_id"]][0],
                    "segmentation": item["segmentation"],
                    "color": color_define[categories_dict[item["category_id"]][1]]
                })
                list_segment_annotations[image_name].append(
                    [item["category_id"], convert_list(item["segmentation"])]
                )

                if item["category_id"] != class_to_id["Drivable Occlusion Space"]:
                    list_segment_annotations_only_seg[image_name].append(
                        convert_list(item["segmentation"])
                    )

            if item["category_id"] == class_to_id["Ego Vehicle"]:
                segment_ego = convert_list(item["segmentation"])

    return object_dict, list_segment_annotations, list_segment_annotations_only_seg, categories_class_with_id, segment_ego


def get_height_lookup_for_class_ids(system_config, class_id_list):
    M = len(class_id_list)
    min_lookup = np.full(M, -1.0, dtype=np.float64)
    max_lookup = np.full(M, 2.0, dtype=np.float64)

    groups = {
        "Bus": ["Bus", "Truck", "Manmade", "Vegetation", "Pillar"],
        "Pedestrian": ["Pedestrian"],
        "Car": ["Car"],
        "Ego Vehicle": ["Ego Vehicle"],
        "Obstade": ["Obstade", "motorcycle"],
        "Child": ["Child", "bicycle"],
        "Terrain": ["Terrain"],
        "Curbspace": ["Curbspace", "Stopper"],
        "FreeSpace": ["FreeSpace", "Drivable UnknownSpace", "Non Drivable UnknownSpace"],
        "Drivable Occlusion Space": ["Drivable Occlusion Space", "Non Drivable Occlusion Space"],
        "Other": ["Other"],
        "Downhill": ["Downhill"],
        "Uphill": ["Uphill"]
    }

    for config_key, class_names in groups.items():
        ids = [class_to_id[name] for name in class_names if name in class_to_id]
        combined_mask = np.isin(class_id_list, ids)
        min_lookup[combined_mask] = system_config[class_to_id[config_key]]["height_range"][0]
        max_lookup[combined_mask] = system_config[class_to_id[config_key]]["height_range"][1]

    return min_lookup, max_lookup


def find_top70_knn_height_cumulative(system_config, points_3d, pcd_tree_2d, input_points_array,
                                     class_id_list, k=200, k_threshold=2,
                                     max_distance=0.3, use_default_threshold=0, keep_ratio=0.7):
    M = input_points_array.shape[0]
    num_source_points = points_3d.shape[0]

    # 1. Tìm kiếm KNN
    query_points_2d = input_points_array[:, :2]
    dists, indices = pcd_tree_2d.query(query_points_2d, k=k, distance_upper_bound=max_distance)

    invalid_mask = (indices == num_source_points)
    safe_indices = np.where(invalid_mask, 0, indices)
    z_neighbors = points_3d[safe_indices, 2].astype(np.float64)
    z_neighbors[invalid_mask] = np.nan

    # 2. Tính toán result_height cho từng điểm (KNN Mean Top 70%)
    result_height = np.full(M, np.nan, dtype=np.float64)
    min_lookup, max_lookup = get_height_lookup_for_class_ids(system_config, class_id_list)
    within_height_range = (z_neighbors >= min_lookup[:, None]) & (z_neighbors <= max_lookup[:, None])
    valid_neighbor_mask = (~invalid_mask) & within_height_range

    for i in range(M):
        valid_z = z_neighbors[i][valid_neighbor_mask[i]]
        if valid_z.size >= int(k_threshold):
            valid_z = np.sort(valid_z)
            cut_idx = int(np.floor(valid_z.size * (1.0 - keep_ratio)))
            top_z = valid_z[max(0, cut_idx):]
            result_height[i] = np.mean(top_z)

    # 3. Logic điều chỉnh theo yêu cầu của bạn: Cập nhật Max theo thứ tự
    # Tạo một bản sao để tìm Max lũy kế, thay thế NaN bằng giá trị rất nhỏ để không ảnh hưởng đến Max
    temp_heights = np.where(np.isnan(result_height), -999.0, result_height)

    # Tính Max lũy kế: tại vị trí i, giá trị là Max của đoạn [0...i]
    cum_max = np.maximum.accumulate(temp_heights)

    # 4. Gán giá trị
    low_neighbor_mask = np.isnan(result_height)

    if use_default_threshold:
        # Với những điểm NaN, lấy giá trị Max đã xuất hiện trước đó (hoặc tại chính nó nếu có nội suy)
        result_height[low_neighbor_mask] = cum_max[low_neighbor_mask]

        # Xử lý trường hợp đặc biệt: Nếu các điểm đầu tiên đều là NaN (chưa có Max nào)
        # thì dùng giá trị max_lookup làm fallback
        still_nan = np.isnan(result_height) | (result_height == -999.0)
        if np.any(still_nan):
            result_height[still_nan] = max_lookup[still_nan]
    else:
        # Giữ nguyên logic Nearest Neighbor nếu không bật default threshold
        valid_points_mask = ~low_neighbor_mask
        if np.any(low_neighbor_mask) and np.any(valid_points_mask):
            from scipy.spatial import cKDTree
            coords_good = input_points_array[valid_points_mask, :2]
            coords_bad = input_points_array[low_neighbor_mask, :2]
            tree = cKDTree(coords_good)
            _, idx = tree.query(coords_bad, k=1)
            result_height[low_neighbor_mask] = result_height[valid_points_mask][idx]

    return np.stack([result_height, result_height], axis=1)
def find_min_max_z_of_neighbors_optimized_new(system_config, points_3d, pcd_tree_2d, input_points_array,
                                              class_id_list, k=200, k_threshold=2,
                                              max_distance=0.3, use_default_threshold=0):
    M = input_points_array.shape[0]
    num_source_points = points_3d.shape[0]

    query_points_2d = input_points_array[:, :2]
    dists, indices = pcd_tree_2d.query(query_points_2d, k=k, distance_upper_bound=max_distance)

    if k == 1:
        indices = indices[:, None]
        dists = dists[:, None]

    invalid_mask = (indices == num_source_points)
    safe_indices = np.where(invalid_mask, 0, indices)

    z_neighbors = points_3d[safe_indices, 2].astype(np.float64)
    z_neighbors[invalid_mask] = np.nan

    min_lookup, max_lookup = get_height_lookup_for_class_ids(system_config, class_id_list)

    within_height_range = (z_neighbors >= min_lookup[:, None]) & (z_neighbors <= max_lookup[:, None])
    valid_neighbor_mask = (~invalid_mask) & within_height_range

    actual_neighbor_counts = np.sum(valid_neighbor_mask, axis=1)
    z_neighbors_filtered = np.where(valid_neighbor_mask, z_neighbors, np.nan)

    # --- [이 부분을 아래 내용으로 교체 및 추가] ---
    with np.errstate(all='ignore'):
        # 1. 모든 이웃이 NaN인 행(Row)을 미리 파악합니다.
        all_nan_rows = np.all(np.isnan(z_neighbors_filtered), axis=1)

        # 2. 결과 배열을 안전한 기본값(-999.0)으로 초기화합니다.
        res_min = np.full(M, -999.0)
        res_max = np.full(M, -999.0)

        # 3. 유효한 데이터가 있는 행에 대해서만 min/max를 계산합니다. (경고 발생 방지)
        valid_rows_mask = ~all_nan_rows
        if np.any(valid_rows_mask):
            res_min[valid_rows_mask] = np.nanmin(z_neighbors_filtered[valid_rows_mask], axis=1)
            res_max[valid_rows_mask] = np.nanmax(z_neighbors_filtered[valid_rows_mask], axis=1)

            # nanmin 결과가 Inf인 경우(매우 드문 케이스) 방어
            res_min[np.isinf(res_min)] = -999.0
            res_max[np.isinf(res_max)] = -999.0
    # --- [수정 끝] ---

    low_neighbor_threshold = int(k_threshold)
    low_neighbor_mask = actual_neighbor_counts < low_neighbor_threshold
    valid_points_mask = ~low_neighbor_mask

    # (이후 기존 로직 유지)
    if use_default_threshold:
        # 이 시점에서 res_min/max는 유효한 값 혹은 -999를 가짐
        res_min[low_neighbor_mask] = min_lookup[low_neighbor_mask]
        res_max[low_neighbor_mask] = max_lookup[low_neighbor_mask]

    else:
        # (이하 기존 로직 동일)
        if np.any(low_neighbor_mask) and np.any(valid_points_mask):
            coords_good = input_points_array[valid_points_mask, :2]
            coords_bad = input_points_array[low_neighbor_mask, :2]
            good_points_tree = cKDTree(coords_good)
            _, nearest_good_indices = good_points_tree.query(coords_bad, k=1)

            res_min[low_neighbor_mask] = res_min[valid_points_mask][nearest_good_indices]
            res_max[low_neighbor_mask] = res_max[valid_points_mask][nearest_good_indices]

    return np.stack([res_min, res_max], axis=1)



def find_min_max_z_of_neighbors_optimized_v2(system_config, points_3d, pcd_tree_2d, input_points_array,
                                             class_id_list, k=200, k_threshold=2,
                                             max_distance=0.3, use_default_threshold=0):
    M = input_points_array.shape[0]
    num_source_points = points_3d.shape[0]

    # 1. Tìm kiếm lân cận 2D
    query_points_2d = input_points_array[:, :2]
    dists, indices = pcd_tree_2d.query(query_points_2d, k=k, distance_upper_bound=max_distance)

    if k == 1:
        indices = indices[:, None]
        dists = dists[:, None]

    # 2. Xử lý mask hợp lệ
    invalid_mask = (indices == num_source_points)
    safe_indices = np.where(invalid_mask, 0, indices)

    z_neighbors = points_3d[safe_indices, 2].astype(np.float64)
    z_neighbors[invalid_mask] = np.nan

    # Lấy ngưỡng theo class để lọc noise
    min_lookup, max_lookup = get_height_lookup_for_class_ids(system_config, class_id_list)

    within_height_range = (z_neighbors >= min_lookup[:, None]) & (z_neighbors <= max_lookup[:, None])
    valid_neighbor_mask = (~invalid_mask) & within_height_range

    actual_neighbor_counts = np.sum(valid_neighbor_mask, axis=1)
    z_neighbors_filtered = np.where(valid_neighbor_mask, z_neighbors, np.nan)

    # 3. Tính toán Min/Max cho các vùng có dữ liệu
    res_min = np.full(M, -999.0)
    res_max = np.full(M, -999.0)

    with np.errstate(all='ignore'):
        all_nan_rows = np.all(np.isnan(z_neighbors_filtered), axis=1)
        valid_rows_mask = ~all_nan_rows

        if np.any(valid_rows_mask):
            res_min[valid_rows_mask] = np.nanmin(z_neighbors_filtered[valid_rows_mask], axis=1)
            res_max[valid_rows_mask] = np.nanmax(z_neighbors_filtered[valid_rows_mask], axis=1)

            # Dọn dẹp giá trị Inf nếu có
            res_min[np.isinf(res_min)] = -999.0
            res_max[np.isinf(res_max)] = -999.0

    # 4. Xử lý các khu vực không có PCD hoặc thiếu lân cận (Nội suy hoặc Gán giá trị cực đại)
    low_neighbor_mask = actual_neighbor_counts < int(k_threshold)
    valid_points_mask = ~low_neighbor_mask

    if np.any(low_neighbor_mask):
        if np.any(valid_points_mask):
            # A. Nếu có vùng dữ liệu tốt: Thực hiện nội suy từ láng giềng gần nhất
            coords_good = input_points_array[valid_points_mask, :2]
            coords_bad = input_points_array[low_neighbor_mask, :2]

            good_points_tree = cKDTree(coords_good)
            _, nearest_good_indices = good_points_tree.query(coords_bad, k=1)

            # Gán giá trị từ các điểm đã nội suy thành công
            interpolated_min = res_min[valid_points_mask][nearest_good_indices]
            interpolated_max = res_max[valid_points_mask][nearest_good_indices]

            if use_default_threshold:
                # CHIẾN LƯỢC MỚI: Gán bằng giá trị lớn nhất/nhỏ nhất tìm thấy trong toàn bộ các điểm đã nội suy
                # Thay vì gán min_lookup/max_lookup cố định
                res_min[low_neighbor_mask] = np.min(interpolated_min)
                res_max[low_neighbor_mask] = np.max(interpolated_max)
            else:
                # Giữ nguyên nội suy láng giềng (điểm nào gần thì lấy giá trị điểm đó)
                res_min[low_neighbor_mask] = interpolated_min
                res_max[low_neighbor_mask] = interpolated_max
        else:
            # B. Trường hợp xấu nhất: Không có bất kỳ điểm nào đạt chuẩn để nội suy
            # Lúc này bắt buộc phải dùng giá trị mặc định từ cấu hình hệ thống
            res_min[low_neighbor_mask] = min_lookup[low_neighbor_mask]
            res_max[low_neighbor_mask] = max_lookup[low_neighbor_mask]

    return np.stack([res_min, res_max], axis=1)


def find_top70_knn_height(system_config, points_3d, pcd_tree_2d, input_points_array,
                          class_id_list, k=200, k_threshold=2,
                          max_distance=0.3, use_default_threshold=0, keep_ratio=0.7):
    M = input_points_array.shape[0]
    num_source_points = points_3d.shape[0]

    query_points_2d = input_points_array[:, :2]
    dists, indices = pcd_tree_2d.query(query_points_2d, k=k, distance_upper_bound=max_distance)

    if k == 1:
        indices = indices[:, None]
        dists = dists[:, None]

    invalid_mask = (indices == num_source_points)
    safe_indices = np.where(invalid_mask, 0, indices)

    z_neighbors = points_3d[safe_indices, 2].astype(np.float64)
    z_neighbors[invalid_mask] = np.nan

    min_lookup, max_lookup = get_height_lookup_for_class_ids(system_config, class_id_list)

    within_height_range = (z_neighbors >= min_lookup[:, None]) & (z_neighbors <= max_lookup[:, None])
    valid_neighbor_mask = (~invalid_mask) & within_height_range

    result_height = np.full(M, np.nan, dtype=np.float64)
    # query 대상 XY 좌표
    query_points = input_points_array[:, :2]

    # 보간 결과는 보조 정보로만 사용하고, 실패 시 KNN 결과를 유지
    try:
        interp_result = run_poly_interpolation(
            points_3d,
            query_points,
            k=min(max(int(k), 20), 500),
            smoothing_radius=max(float(max_distance) * 5.0, 1.0),
            reg_lambda=30.0
        )
    except TypeError:
        interp_result = run_poly_interpolation(points_3d, query_points)

    res_z = None
    if interp_result is not None:
        interp_result = np.asarray(interp_result)
        if interp_result.ndim == 2 and interp_result.shape[1] >= 3:
            res_z = interp_result[:, 2].astype(np.float64)
        elif interp_result.ndim == 1:
            res_z = interp_result.astype(np.float64)

    if res_z is not None and len(res_z) > 0:
        res_z[(res_z > 1.5) | (res_z < -1.0)] = -999.0

    for i in range(M):
        valid_z = z_neighbors[i][valid_neighbor_mask[i]]
        if valid_z.size >= int(k_threshold):
            valid_z = np.sort(valid_z)
            cut_idx = int(np.floor(valid_z.size * (1.0 - keep_ratio)))
            if cut_idx >= valid_z.size:
                cut_idx = valid_z.size - 1
            top_z = valid_z[cut_idx:]
            result_height[i] = np.mean(top_z)

    low_neighbor_mask = np.isnan(result_height)
    valid_points_mask = ~low_neighbor_mask

    if use_default_threshold:
        result_height[low_neighbor_mask] = max_lookup[low_neighbor_mask]
    else:
        if np.any(low_neighbor_mask) and np.any(valid_points_mask):
            coords_good = input_points_array[valid_points_mask, :2]
            coords_bad = input_points_array[low_neighbor_mask, :2]
            good_points_tree = cKDTree(coords_good)
            _, nearest_good_indices = good_points_tree.query(coords_bad, k=1)
            result_height[low_neighbor_mask] = result_height[valid_points_mask][nearest_good_indices]

    return np.stack([result_height, result_height], axis=1)


def find_top70_knn_height_refined(system_config, points_3d, pcd_tree_2d, input_points_array,
                                  class_id_list, k=200, k_threshold=2,
                                  max_distance=0.3, use_default_threshold=0, keep_ratio=0.7):
    M = input_points_array.shape[0]
    num_source_points = points_3d.shape[0]

    # 1. Tìm kiếm láng giềng gần nhất
    query_points_2d = input_points_array[:, :2]
    dists, indices = pcd_tree_2d.query(query_points_2d, k=k, distance_upper_bound=max_distance)

    if k == 1:
        indices = indices[:, None]
        dists = dists[:, None]

    invalid_mask = (indices == num_source_points)
    safe_indices = np.where(invalid_mask, 0, indices)

    z_neighbors = points_3d[safe_indices, 2].astype(np.float64)
    z_neighbors[invalid_mask] = np.nan

    # 2. Lấy ngưỡng cao độ theo Class
    min_lookup, max_lookup = get_height_lookup_for_class_ids(system_config, class_id_list)
    within_height_range = (z_neighbors >= min_lookup[:, None]) & (z_neighbors <= max_lookup[:, None])
    valid_neighbor_mask = (~invalid_mask) & within_height_range

    result_height = np.full(M, np.nan, dtype=np.float64)

    # 3. Nội suy đa thức (Polynomial Interpolation)
    # Đây là nguồn để lấy giá trị cao nhất thay cho max_lookup
    try:
        interp_result = run_poly_interpolation(
            points_3d,
            query_points_2d,
            k=min(max(int(k), 20), 500),
            smoothing_radius=max(float(max_distance) * 5.0, 1.0),
            reg_lambda=30.0
        )
    except TypeError:
        interp_result = run_poly_interpolation(points_3d, query_points_2d)

    res_z = None
    if interp_result is not None:
        interp_result = np.asarray(interp_result)
        if interp_result.ndim == 2 and interp_result.shape[1] >= 3:
            res_z = interp_result[:, 2].astype(np.float64)
        elif interp_result.ndim == 1:
            res_z = interp_result.astype(np.float64)

    # Lọc nhiễu cho kết quả nội suy trước khi tìm Max
    if res_z is not None and len(res_z) > 0:
        res_z_clean = res_z[(res_z <= system_config[class_id]["height_range"][1]) & (res_z >= -1.0)]
        # Tìm giá trị cao nhất từ các điểm đã nội suy thành công
        max_interp_z = np.max(res_z_clean) if res_z_clean.size > 0 else np.nan
    else:
        max_interp_z = np.nan

    # 4. Tính toán Top 70% Mean Height
    for i in range(M):
        valid_z = z_neighbors[i][valid_neighbor_mask[i]]
        if valid_z.size >= int(k_threshold):
            valid_z = np.sort(valid_z)
            cut_idx = int(np.floor(valid_z.size * (1.0 - keep_ratio)))
            if cut_idx >= valid_z.size:
                cut_idx = valid_z.size - 1
            top_z = valid_z[cut_idx:]
            result_height[i] = np.mean(top_z)

    # 5. Xử lý các vùng không có dữ liệu (Fill Holes)
    low_neighbor_mask = np.isnan(result_height)
    valid_points_mask = ~low_neighbor_mask

    if use_default_threshold:
        # LOGIC MỚI: Thay vì dùng max_lookup, dùng max_interp_z
        # Nếu không có cả nội suy, lúc này mới dùng giá trị fallback cuối cùng (ví dụ max_lookup)
        if not np.isnan(max_interp_z):
            result_height[low_neighbor_mask] = max_interp_z
        else:
            result_height[low_neighbor_mask] = max_lookup[low_neighbor_mask]
    else:
        # Lan truyền từ các điểm láng giềng "tốt" gần nhất
        if np.any(low_neighbor_mask) and np.any(valid_points_mask):
            coords_good = input_points_array[valid_points_mask, :2]
            coords_bad = input_points_array[low_neighbor_mask, :2]
            good_points_tree = cKDTree(coords_good)
            _, nearest_good_indices = good_points_tree.query(coords_bad, k=1)
            result_height[low_neighbor_mask] = result_height[valid_points_mask][nearest_good_indices]

        # Nếu vẫn còn NaN (trường hợp không có điểm nào valid), dùng max_interp_z
        final_nan_mask = np.isnan(result_height)
        if np.any(final_nan_mask):
            result_height[final_nan_mask] = max_interp_z if not np.isnan(max_interp_z) else 0.0

    return np.stack([result_height, result_height], axis=1)

def fill_nan_fs_with_nearest_raw(point3d, pcd_points_xy, interp_z, max_distance=1.5):
    """
    FS interpolation 결과 NaN인 위치를 raw FS point의 nearest z로 채운다.
    point3d: (N,3)
    pcd_points_xy: (M,2)
    interp_z: (M,)
    """
    if point3d is None or len(point3d) == 0:
        return interp_z

    result_z = interp_z.copy()

    valid_raw_mask = np.isfinite(point3d[:, 2])
    raw_pts = point3d[valid_raw_mask]
    if raw_pts.shape[0] == 0:
        return result_z

    raw_tree = cKDTree(raw_pts[:, :2])

    nan_mask = ~np.isfinite(result_z)
    if not np.any(nan_mask):
        return result_z

    dists, idxs = raw_tree.query(
        pcd_points_xy[nan_mask],
        k=1,
        distance_upper_bound=max_distance
    )

    valid_fill_mask = np.isfinite(dists) & (idxs < raw_pts.shape[0])

    nan_indices = np.where(nan_mask)[0]
    fill_indices = nan_indices[valid_fill_mask]

    if fill_indices.shape[0] > 0:
        result_z[fill_indices] = raw_pts[idxs[valid_fill_mask], 2]

    return result_z
    
VERTICAL_STRUCTURE_CLASSES = {
    class_to_id["Manmade"],
    class_to_id["Pillar"],
}

def fill_empty_cells_with_same_class_height(
        result,
        pcd_points,
        raw_point3d,
        class_id,
        vertical_classes,
        max_distance=0.5,
        support_radius=0.8,
        min_support_points=5,
        default_min=None,
        default_max=None,
        use_default=False):

    if result is None or len(result) == 0:
        return result

    if raw_point3d is None or len(raw_point3d) == 0:
        return result

    result_new = result.copy()

    raw_xy = raw_point3d[:, :2]
    raw_z = raw_point3d[:, 2]

    tree = cKDTree(raw_xy)

    invalid_mask = ~np.isfinite(result_new[:, 1])

    if default_max is not None:
        invalid_mask = (
                ~np.isfinite(result_new[:, 1]) |
                (result_new[:, 1] <= -900)
        )

    invalid_indices = np.where(invalid_mask)[0]

    is_vertical = class_id in vertical_classes

    for idx in invalid_indices:

        query_xy = pcd_points[idx][:2]

        # ---------------------------------------------------
        # 주변 support 검사
        # ---------------------------------------------------
        neighbor_indices = tree.query_ball_point(
            query_xy,
            r=support_radius
        )

        support_count = len(neighbor_indices)

        # if support_count < min_support_points:
        #     # support 부족 → propagation 금지
        #     continue

        # ---------------------------------------------------
        # nearest point
        # ---------------------------------------------------
        dist, nn_idx = tree.query(query_xy, k=1)

        # ---------------------------------------------------
        # vertical structure
        # ---------------------------------------------------
        if is_vertical:

            # ==========================================
            # CASE 1
            # 주변 support 충분
            # -> robust percentile
            # ==========================================
            if support_count >= min_support_points:

                neighbor_z = raw_z[neighbor_indices]

                z_val = np.percentile(neighbor_z, 80)

            # ==========================================
            # CASE 2
            # support 부족
            # -> nearest raw point 사용
            # ==========================================
            else:

                if dist <= max_distance:

                    z_val = raw_z[nn_idx]

                # ======================================
                # CASE 3
                # nearest도 없음
                # -> default fallback
                # ======================================
                else:

                    if use_default and default_max is not None:

                        z_val = default_max

                    else:
                        continue

        # ---------------------------------------------------
        # surface structure
        # ---------------------------------------------------
        else:

            # surface는 기존 유지
            if dist > max_distance:

                if use_default and default_max is not None:

                    z_val = default_max

                else:
                    continue

            else:

                z_val = raw_z[nn_idx]
        # ---------------------------------------------------
        # clipping
        # ---------------------------------------------------
        if default_min is not None and default_max is not None:

            z_val = np.clip(
                z_val,
                default_min,
                default_max
            )

        result_new[idx, 0] = z_val
        result_new[idx, 1] = z_val

    return result_new


object_dicts, list_segment_annotations, list_segment_annotations_only_seg, categories_class_with_id, segment_ego = load_coco_import_segment(
    coco_json_path, class_remove
)

with open("dict_boundary_fs_{}.pkl".format(prefix), "rb") as f:
    dict_boundary_fs = pickle.load(f)

if __name__ == "__main__":
    for idx, img_name in enumerate(list_img_fsd[:1]):
        if img_name not in object_dicts:
        # if img_name not in object_dicts:
            continue

        frame_log = create_frame_log()
        dict_z = {}
        st = time.time()
        print("process img name: {}".format(img_name))

        pcd_path = os.path.join(pcd_folder, img_name.replace(".jpg", ".pcd").replace(".png", ".pcd"))
        pcd_path_rotated = pcd_path.replace(".pcd", "_rotated.pcd")

        log_main("PCD data processing...")
        process_pcd_with_ego_filter(pcd_path, pcd_path_rotated)
        height_estimation = np.full((num_layers_to_draw, num_rays_to_draw), -999, dtype=float)

        pcd = o3d.io.read_point_cloud(pcd_path_rotated)
        log_main("PCD data process done!")
        all_points = np.asarray(pcd.points)

        # 🔥 pcd 컬러맵 생성1 (class 기록용)
#        point_class_ids = np.full(all_points.shape[0], -1, dtype=np.int32)

        if os.path.isfile(pcd_path_rotated):
            os.remove(pcd_path_rotated)

        index_name = img_name.split(".")[0].split("_")[-1]
        img_path = os.path.join(img_folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Image load failed: {img_path}")
            continue

        h, w, c = img.shape
        center_point = (int(w / 2), int(h / 2))
        max_radius_value = max((int(w / 2), int(h / 2)))

        #==color debug 추가
        # 🔥 interpolation 누적
        # all_interp_points = []

        polar_points, cartesian_points, dict_cartesian_index, _, _, _ = \
            calculate_polar_grid_intersections(center_point, max_radius_value,
                                               num_layers_to_draw, num_rays_to_draw)

        h_img = h - 1
        priority_ids = [class_to_id["FreeSpace"]]

        sorted_list = sorted(
            list_segment_annotations[img_name],
            key=lambda x: priority_ids.index(x[0]) if x[0] in priority_ids else len(priority_ids)
        )
        #==color debug 추가

        log_main("process high for all object ...")
        intersections_coords = draw_faded_polar_grid_with_mask(
            img_path, num_rays_to_draw, list_segment_annotations_only_seg[img_name], resolution
        )
        dict_image_name_boundary[index_name] = intersections_coords

        segment_ego_expand = expand_polygon(segment_ego, distance=20)

        log_main("process find polygon have boundary done!")
        log_main("process find coordinate of 800x360 point ...")
        polar_points, cartesian_points, dict_cartesian_index, dict_images_index, images_point, dict_index_images = \
            calculate_polar_grid_intersections(center_point, max_radius_value, num_layers_to_draw, num_rays_to_draw)
        log_main("process find coordinate of 800x360 point done!")
        log_main("process height estimation ...")

        h_img = h - 1
        priority_ids = [class_to_id["FreeSpace"]]
        sorted_list = sorted(
            list_segment_annotations[img_name],
            key=lambda x: priority_ids.index(x[0]) if x[0] in priority_ids else len(priority_ids)
        )

        points_test = np.array(segment_ego_expand)
        px_pcd_array = points_test[:, 0] * resolution + x_range[0]
        py_pcd_array = (h_img - points_test[:, 1]) * resolution + y_range[0] + distance
        inside_pcd_ego, point3d_ego = get_filtered_pc_points(all_points, pcd, px_pcd_array, py_pcd_array, -1, 2)
        point3d_ego = apply_iqr_filter_ndarray(point3d_ego, "Ego Vehicle", frame_log=frame_log)

        for seg_idx, segment in enumerate(sorted_list):

            pcd_points1 = None
            points_array = None  # 🔥 추가

            class_id = segment[0]
            class_name = system_config[class_id]["class_name"]


            # 🔥 [추가] polygon → pcd 좌표 변환
            polygon = np.array(segment[1], dtype=np.float64)

            poly_px = polygon[:, 0] * resolution + x_range[0]
            poly_py = (h_img - polygon[:, 1]) * resolution + y_range[0] + distance

            polygon_pcd = np.column_stack((poly_px, poly_py))

            # 🔥 [추가] 해당 polygon 안에 있는 pcd index 찾기
            # mask = is_inside_polygon_numba(
            #     all_points[:, :2].astype(np.float64),
            #     polygon_pcd.astype(np.float64)
            # )
            #
            # point_indices = np.where(mask)[0]
            # point_class_ids[point_indices] = class_id

            base_points = None
            result = None


            if class_id == class_to_id["FreeSpace"]:
                # continue
                # -------------------------------------------------
                # 1) ROI는 coco FS 전체 사용
                # -------------------------------------------------
                coco_fs_polygon = np.array(segment[1], dtype=np.float64)
                list_point_in_roi = find_points_in_polygon_pygeos(cartesian_points, coco_fs_polygon)

                if not list_point_in_roi:
                    continue

                # -------------------------------------------------
                # 2) support point 추출은 boundary_fs 우선, 없으면 coco FS 사용
                # -------------------------------------------------
                if img_name in dict_boundary_fs and dict_boundary_fs[img_name] is not None and len(
                        dict_boundary_fs[img_name]) >= 3:
                    support_polygon_raw = np.array(dict_boundary_fs[img_name], dtype=np.float64)
                else:
                    support_polygon_raw = coco_fs_polygon

                support_polygon = shrink_polygon(support_polygon_raw, distance=8)
                if support_polygon is None or len(support_polygon) < 3:
                    support_polygon = np.array(support_polygon_raw, dtype=np.float64)

                points_test = np.array(support_polygon, dtype=np.float64)
                px_pcd_array = points_test[:, 0] * resolution + x_range[0]
                py_pcd_array = (h_img - points_test[:, 1]) * resolution + y_range[0] + distance

                # _, point3d_raw = get_filtered_pc_points_v4_ultra(
                #     all_points, px_pcd_array, py_pcd_array, -1, 2.0, point3d_ego
                # )
                _, point3d_raw = get_filtered_pc_points_v5_optimized(
                    all_points, px_pcd_array, py_pcd_array, -1, 2.0, point3d_ego
                )

                if point3d_raw is None or len(point3d_raw) == 0:
                    points_test = np.array(coco_fs_polygon, dtype=np.float64)
                    px_pcd_array = points_test[:, 0] * resolution + x_range[0]
                    py_pcd_array = (h_img - points_test[:, 1]) * resolution + y_range[0] + distance
                    _, point3d_raw = get_filtered_pc_points_v4_ultra(
                        all_points, px_pcd_array, py_pcd_array, -1, 2.0, point3d_ego
                    )

                point3d_clean = point3d_raw
                if point3d_raw is not None and len(point3d_raw) > 0:
                    point3d_clean = remove_ego_interference_fs(point3d_raw)
                    point3d_clean = apply_bidirectional_gradient_filter(
                        point3d_clean,
                        max_down_slope=0.22,
                        max_up_slope=0.12,
                        max_z=0.85
                    )
                    print("std before:", np.std(point3d_clean[:, 2]))
                    point3d_clip = clip_fs_by_median_adaptive(point3d_clean)
                    print("std after :", np.std(point3d_clip[:, 2]))
                    # 이후 pipeline은 clip된 결과로 진행
                    point3d_clean = point3d_clip

                if point3d_clean is None or len(point3d_clean) == 0:
                    continue

                iqr_base = IQR_CLASS_PARAMS.get(class_name, {"alpha": 2.0, "beta": 2.0})
                dyn_alpha, dyn_beta, dyn_lambda = get_adaptive_fs_params(point3d_clean, iqr_base)
                dyn_lambda = max(float(dyn_lambda), 60.0)

                point3d_f = apply_iqr_filter_ndarray(
                    point3d_clean,
                    class_name,
                    frame_log=frame_log,
                    alpha=dyn_alpha,
                    beta=dyn_beta
                )
                point3d = apply_sor_filter_ndarray(
                    point3d_f,
                    class_name=class_name,
                    frame_log=frame_log,
                    nb_neighbors=min(200, max(20, len(point3d_f) // 8)) if point3d_f is not None and len(
                        point3d_f) > 0 else 50,
                    std_ratio=2.0
                )

                if point3d is None or point3d.shape[0] == 0:
                    continue

                # -------------------------------------------------
                # 3) 결과를 써넣을 grid는 coco FS 전체
                # -------------------------------------------------
                points_array = np.array(list_point_in_roi, dtype=np.float64)
                px_pcd_array = points_array[:, 0] * resolution + x_range[0]
                py_pcd_array = (h_img - points_array[:, 1]) * resolution + y_range[0] + distance
                pcd_points = np.column_stack((px_pcd_array, py_pcd_array))
                
                smoothing_radius = max(0.8, min(1.2, dyn_lambda * 0.02))
                
                final_pcd = run_poly_interpolation(
                point3d,
                pcd_points,
                k=500,
                smoothing_radius=smoothing_radius,
                reg_lambda=dyn_lambda,
                alpha=dyn_alpha,
                beta=dyn_beta
                )

                if final_pcd is None:
                    continue

                final_pcd = np.asarray(final_pcd)
                if final_pcd.ndim != 2 or final_pcd.shape[1] < 3:
                    continue

                final_pcd_z = final_pcd[:, 2].astype(np.float64)
                
                # 🔥 여기 추가
                # class_max = system_config[class_id]["height_range"][1]
                # final_pcd_z = np.minimum(final_pcd_z, class_max)

                final_pcd_z[(final_pcd_z > 1.0) | (final_pcd_z < -1.0)] = np.nan

                # interpolation 실패(NaN)한 FS cell은 filtered FS point z로 보정
                final_pcd_z = fill_nan_fs_with_nearest_raw(
                    point3d=point3d,
                    pcd_points_xy=pcd_points,
                    interp_z=final_pcd_z,
                    max_distance=0.8
                )

                # 그래도 NaN 남으면 가장 가까운 valid interpolation 값으로 보정
                nan_mask = ~np.isfinite(final_pcd_z)
                valid_mask = np.isfinite(final_pcd_z)

                if np.any(nan_mask) and np.any(valid_mask):
                    good_tree = cKDTree(pcd_points[valid_mask])
                    _, nn_idx = good_tree.query(pcd_points[nan_mask], k=1)
                    final_pcd_z[nan_mask] = final_pcd_z[valid_mask][nn_idx]

                # final_pcd_z = suppress_fs_bumps(
                #     pcd_points,
                #     final_pcd_z,
                #     radius=1.2,
                #     max_dev=0.15,
                #     min_neighbors=6
                # )

                final_pcd_z = suppress_fs_bumps_numba(
                    pcd_points,
                    final_pcd_z,
                    radius=1.8,
                    max_dev=0.12,
                    min_neighbors=8
                )

                final_pcd_z[~np.isfinite(final_pcd_z)] = -999.0
                result = np.stack([final_pcd_z, final_pcd_z], axis=1)
            else:
                # if class_id != 213493 and class_id != 213492 and class_id != 213494:
                #     continue
                list_point_in_roi = find_points_in_polygon_pygeos(cartesian_points, segment[1])
                if not list_point_in_roi:
                    continue

                points_test = np.array(segment[1])
                px_pcd_array = points_test[:, 0] * resolution + x_range[0]
                py_pcd_array = (h_img - points_test[:, 1]) * resolution + y_range[0] + distance
                inside_pcd, point3d = get_filtered_pc_points(all_points, pcd, px_pcd_array, py_pcd_array,-1,2)

                # visualize point of object
                # save_highlighted_cluster_at_origin(pcd_path_rotated, "truck3.pcd", point3d)

                if point3d is None or point3d.shape[0] == 0:
                    continue

                point3d = apply_iqr_filter_ndarray(point3d, class_name, frame_log=frame_log)

                if point3d is None or point3d.shape[0] == 0:
                    continue

                if class_id in TOP70_TARGET_CLASS_IDS or class_id in TOP70_TARGET_CLASS_NAMES_IMPROVE_HEIGHT:
                    point3d = apply_basic_noise_filter_for_top70(
                        point3d,
                        class_id,
                        class_name,
                        frame_log=frame_log
                    )
                    if point3d is None or point3d.shape[0] == 0:
                        continue

                points_2d = point3d[:, :2].copy()
                pcd_tree_2d = cKDTree(points_2d)

                points_array = np.array(list_point_in_roi)
                px_pcd_array = points_array[:, 0] * resolution + x_range[0]
                py_pcd_array = (h_img - points_array[:, 1]) * resolution + y_range[0] + distance
                pz_pcd_array = np.full(px_pcd_array.shape, 0.2)
                pcd_points1 = np.column_stack((px_pcd_array, py_pcd_array, pz_pcd_array))
                class_id_list = np.full(pcd_points1.shape[0], class_id, dtype=np.int32)

                if class_id in TOP70_TARGET_CLASS_IDS:
                    result = find_top70_knn_height(
                        system_config, point3d, pcd_tree_2d, pcd_points1, class_id_list,
                        k=system_config[class_id]["k"],
                        k_threshold=system_config[class_id]["k_threshold"],
                        max_distance=system_config[class_id]["max_distance"],
                        use_default_threshold=system_config[class_id]["use_default_threshold"],
                        keep_ratio=0.7
                    )
                elif class_id in TOP70_TARGET_CLASS_IDS_IMPROVE_HEIGHT:
                    result = find_top70_knn_height_refined(
                        system_config, point3d, pcd_tree_2d, pcd_points1, class_id_list,
                        k=system_config[class_id]["k"],
                        k_threshold=system_config[class_id]["k_threshold"],
                        max_distance=system_config[class_id]["max_distance"],
                        use_default_threshold=system_config[class_id]["use_default_threshold"],
                        keep_ratio=0.7
                    )
                elif class_id in VERTICAL_STRUCTURE_CLASSES:

                    result = find_min_max_z_of_neighbors_optimized_new(
                        system_config,
                        point3d,
                        pcd_tree_2d,
                        pcd_points1,
                        class_id_list,
                        k=system_config[class_id]["k"],
                        k_threshold=system_config[class_id]["k_threshold"],
                        max_distance=system_config[class_id]["max_distance"],
                        use_default_threshold=system_config[class_id]["use_default_threshold"]
                    )

                    result = fill_empty_cells_with_same_class_height(
                        result=result,
                        pcd_points=pcd_points1,
                        raw_point3d=point3d,
                        class_id=class_id,
                        vertical_classes=VERTICAL_STRUCTURE_CLASSES,
                        max_distance=0.3,
                        support_radius=0.8,
                        min_support_points=5,
                        default_min=system_config[class_id]["height_range"][0],
                        default_max=system_config[class_id]["height_range"][1],
                        use_default=False  # <- 중요
                    )

                else:
                    try:
                        result = find_min_max_z_of_neighbors_optimized_new(
                            system_config, point3d, pcd_tree_2d, pcd_points1, class_id_list,
                            k=system_config[class_id]["k"],
                            k_threshold=system_config[class_id]["k_threshold"],
                            max_distance=system_config[class_id]["max_distance"],
                            use_default_threshold=system_config[class_id]["use_default_threshold"]
                        )
                    except Exception as e:
                        print("Interpolation debug error:", e)
                        result = None

            # =====================================
            # 🔥 DEBUG interpolation
            # # =====================================
            # if result is not None and pcd_points1 is not None and result.shape[0] > 0:
            #
            #     valid_mask = np.isfinite(result[:, 1])
            #
            #     if np.sum(valid_mask) > 0:
            #
            #         interp_xy = pcd_points1[valid_mask][:, :2]
            #         interp_z = result[valid_mask][:, 1]
            #
            #         interp_points = np.column_stack((interp_xy, interp_z))
            #
            #         raw_tree = cKDTree(all_points[:, :2])
            #         dist, _ = raw_tree.query(interp_xy, k=1)
            #
            #         # 🔥 테스트용
            #         interp_points_new = interp_points  # 먼저 이렇게 확인
            #
            #         if len(interp_points_new) > 0:
            #             all_interp_points.append(interp_points_new)
            #
            #             print("added:", len(interp_points_new))

            # =====================================
            # 🔥 result 안전 체크 (이거 중요)
            # =====================================
            if result is None or points_array is None or len(points_array) == 0:
                continue

            point_tuples = [tuple(p) for p in points_array]
            idx_point_list_tuples = [dict_cartesian_index.get(p) for p in point_tuples]
            idx_point_array = np.array(idx_point_list_tuples, dtype=np.int32)
            row_col_tuples = [(r, c) for r, c in idx_point_array]

            new_dict_z = {
                row_col_tuples[i]: (result[i, 0], result[i, 1])
                for i in range(len(row_col_tuples))
            }
            dict_z.update(new_dict_z)
        #
        # colors = np.zeros((all_points.shape[0], 3))
        #
        # for cid in np.unique(point_class_ids):
        #     if cid == -1:
        #         continue
        #
        #     class_name = system_config[cid]["class_name"]
        #
        #     if class_name in class_map:
        #         color_rgb = np.array(class_map[class_name]["color"]) / 255.0
        #     else:
        #         color_rgb = np.array([0.7, 0.7, 0.7])
        #
        #     mask = (point_class_ids == cid)
        #     colors[mask] = color_rgb

        log_main("process height estimation done!")
        print_frame_summary(frame_log, img_name)
        log_main("process save result ...")

        for i in range(num_layers_to_draw):
            for j in range(num_rays_to_draw):
                if (i, j) in dict_z:
                    height_estimation[i][j] = dict_z[(i, j)][1]
                else:
                    height_estimation[i][j] = -999

        # =====================================
        # 🔥 GRID → PCD point 변환 (핵심)
        # =====================================
        # grid_points = []
        # grid_colors = []
        #
        # for i in range(num_layers_to_draw):
        #     for j in range(num_rays_to_draw):
        #
        #         z = height_estimation[i][j]
        #
        #         if z == -999:
        #             continue  # 🔥 핵심: 그냥 버림
        #
        #         pt_img = dict_index_images.get((i, j))
        #         if pt_img is None:
        #             continue
        #
        #         x_img, y_img = pt_img
        #
        #         px = x_img * resolution + x_range[0]
        #         py = (h_img - y_img) * resolution + y_range[0] + distance
        #
        #         grid_points.append([px, py, z])
        #         grid_colors.append([0, 1, 1])  # 🟢 채워진 cell
        #
        #
        # if len(grid_points) > 0:
        #     grid_points = np.array(grid_points)
        #     grid_colors = np.array(grid_colors)
        # else:
        #     grid_points = np.zeros((0, 3))
        #     grid_colors = np.zeros((0, 3))

        # =====================================
        # 🔥 DEBUG merge (한 번만)
        # # =====================================
        # if len(all_interp_points) > 0:
        #     interp_points_all = np.vstack(all_interp_points)
        # else:
        #     interp_points_all = np.zeros((0, 3))
        #
        # interp_pcd = o3d.geometry.PointCloud()
        # interp_pcd.points = o3d.utility.Vector3dVector(interp_points_all)
        #
        # interp_colors = np.tile([1, 1, 0], (len(interp_points_all), 1))
        # interp_pcd.colors = o3d.utility.Vector3dVector(interp_colors)
        #
        # # FS 제거
        # non_fs_mask = point_class_ids != class_to_id["FreeSpace"]
        #
        # raw_pcd = o3d.geometry.PointCloud()
        # raw_pcd.points = o3d.utility.Vector3dVector(all_points[non_fs_mask])
        # raw_pcd.colors = o3d.utility.Vector3dVector(colors[non_fs_mask])
        #
        # grid_pcd = o3d.geometry.PointCloud()
        # grid_pcd.points = o3d.utility.Vector3dVector(grid_points)
        # grid_pcd.colors = o3d.utility.Vector3dVector(grid_colors)
        #
        # merged = raw_pcd + grid_pcd + interp_pcd
        #
        # o3d.io.write_point_cloud(
        #     f"debug_obstacle_interp_{img_name}.ply",
        #     merged
        # )

        height_estimation_np = np.array(height_estimation).astype(np.float64)
        height_estimation_np_clean = np.nan_to_num(height_estimation_np, nan=-999)

        vis_name = "PRK3_BEV_GT_FSD_" + format_datetime_string(seq_name) + "_1920x1080_15H_" + index_name + ".jpg"
        npy_name = "PRK3_BEV_GT_FSD_" + format_datetime_string(seq_name) + "_1920x1080_15H_" + index_name + ".npy"
        np.save(os.path.join(height_estimation_output, npy_name), height_estimation_np_clean)

        visualize_polar_data_black_bg(
            os.path.join(height_estimation_output, npy_name),
            os.path.join(vis_height_output, vis_name)
        )

        log_main("process save result done!")
        print("Total time: {}s".format(time.time() - st))
        print("-" * 100)

    f_boundary = "boundary_{}.json".format(prefix)
    with open(f_boundary, "w") as f:
        json.dump(dict_image_name_boundary, f, indent=4)
        
  
  
import math
import numpy as np
import yaml
import os, cv2


calib_file = "sensors.yaml"
with open(calib_file, 'r') as file:
    # yaml.safe_load
    data_calib = yaml.safe_load(file)
resolution = 0.025
x_range = [-20, 20]
y_range = [-20, 20]
camera_type = "fish_right_camera"
distance = 3.16
# img_path = "/home/thanhpt/Downloads/ahieu/bev_LD_curated/20250422_123149_LD_TOPVIEW_0012.jpg"
# image_fisheye = "/home/thanhpt/Downloads/ahieu/fish_right_camera_curated/20250422_123149_fish_right_0012.jpg"
# pcd_path = "/home/thanhpt/Project/data/MOBIS/pcd_color/20250422_121618_PCD_merged_0012_rotated.pcd"
# img_test = cv2.imread(img_path)
# h, w, c = img_test.shape
obj1_4_point_world = []
position_timestamp = []
index_with_fisheye = {}
pose_infos = {}
# pose_file = "BEV_pose.json"
# with open(pose_file, 'r') as f:
#     pose_info = json.load(f)
#     for item in pose_info["pose"].items():
#         pose_infos[item[0]] = item[1]

obj1_4_point_crop = [
    (916, 1092), (916, 1012), (916, 918)
]
# obj1_4_point_crop = [
#     (916, 1092-120), (916, 1012-120), (916, 918-120)
# ]
# for point in obj1_4_point_crop:
    # cv2.circle(img_test, (point[0], point[1]), 8, (0, 0, 255), -1)
# cv2.imwrite("cropped_check.jpg", img_test)
h = 0
for p in obj1_4_point_crop:
    px_pcd = p[0] * resolution + x_range[0]
    # py_pcd = (h - p[1] + 3/resolution) * resolution + y_range[0]
    py_pcd = (h - p[1]) * resolution + y_range[0]
    pz_pcd = 0.1  ### default
    obj1_4_point_world.append((px_pcd, py_pcd, pz_pcd))

# obj1_4_point_ego = []
# key_name = "1745291780799848192"
# for point in obj1_4_point_world:
#     xyz_c = world2ego(point[0], point[1], point[2], key_name, pose_infos)
#     obj1_4_point_ego.append((xyz_c[0][0], xyz_c[1][0], 0.2))

# show point in pcd world
# from pcd_visualize_2 import visualize_point_cloud_with_highlighted_point
# visualize_point_cloud_with_highlighted_point(pcd_path, obj1_4_point_world)

# projection
# get information of front camera

# data 1
fish_front = data_calib["sensors"]["camera"][2]["calibration"]
fish_left = data_calib["sensors"]["camera"][0]["calibration"]
fish_back = data_calib["sensors"]["camera"][3]["calibration"]
fish_right = data_calib["sensors"]["camera"][1]["calibration"]

# data 2
# fish_front = data_calib["sensors"]["camera"][6]["calibration"]
# fish_left = data_calib["sensors"]["camera"][1]["calibration"]
# fish_back = data_calib["sensors"]["camera"][7]["calibration"]
# fish_right = data_calib["sensors"]["camera"][2]["calibration"]
dict_camera_type = {
    "fish_left_camera": fish_left,
    "fish_right_camera": fish_right,
    "fish_front_camera": fish_front,
    "fish_back_camera": fish_back
}


def _rpy_to_R(roll, pitch, yaw, radians=True):
    """Build rotation R = Rz*Ry*Rx. If radians=False, converts degrees to radians."""
    if not radians:
        roll = np.deg2rad(roll)
        pitch = np.deg2rad(pitch)
        yaw = np.deg2rad(yaw)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)],
    ])
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)],
    ])
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1],
    ])
    return Rz @ Ry @ Rx


def get_rt_world_to_cam(x, y, z, roll, pitch, yaw, radians=True):
    """Return RT that maps world(base_link) -> camera frame.
    Assumes (x,y,z,roll,pitch,yaw) describe the camera pose in world (R_cw, t_cw).
    Then RT_w2c = [R_cw^T | -R_cw^T t_cw].
    """
    R_cw = _rpy_to_R(roll, pitch, yaw, radians=radians)
    Rt = R_cw.T
    t = np.array([[x], [y], [z]], dtype=float)
    RT = np.eye(4, dtype=float)
    RT[:3, :3] = Rt
    RT[:3, 3] = (-Rt @ t).ravel()
    return RT


def lidar2cam_v2(xl, yl, zl, RT):
    return RT @ np.array([[xl],
                          [yl],
                          [zl],
                          [1]])


def pixel_coordinate(fx, fy, cx, cy, skew, xd, yd):
    K = np.array([[fx, skew, cx],
                  [0, fy, cy],
                  [0, 0, 1]])
    return K @ np.array([[xd.item()], [yd.item()], [1]])


def point2image_plane(point_camera):
    x = point_camera[0] / point_camera[2]
    y = point_camera[1] / point_camera[2]
    return np.array([[x], [y]])


def apply_distoration(xi, yi, k1, k2, k3, k4, p1, p2, camera_model="pinhole"):
    xi = xi.item()
    yi = yi.item()
    r = math.sqrt(xi * xi + yi * yi)
    if camera_model == "pinhole":
        xd = xi * (1 + k1 * r ** 2 + k2 * r ** 4) + 2 * p1 * xi * yi + p2 * (r * r + 2 * xi ** 2)
        yd = yi * (1 + k1 * r ** 2 + k2 * r ** 4) + 2 * p2 * yi * xi + p1 * (r * r + 2 * yi ** 2)
    elif camera_model == "fisheye":
        # OpenCV fisheye: r = tan(theta), so theta = atan(r)
        if r == 0.0:
            return np.array([[0.0], [0.0]])
        theta = math.atan(r)
        poly = (theta + k1 * theta ** 3 + k2 * theta ** 5 + k3 * theta ** 7 + k4 * theta ** 9)
        scale = poly / r
        xd = xi * scale
        yd = yi * scale
    else:
        return None
    return np.array([[xd], [yd]])


def overlay2image(camera_info, pointList1, image_path, output_save, camera_type, type="boundary"):
    # print(image_path)
    # print(output_save)
    # image_path = image_path.replace("\", "/")
    # extrinsic parameter
    # x = camera_info["CameraExt"]['x']
    # y = camera_info["CameraExt"]['y']
    # z = camera_info["CameraExt"]['z']

    x = -camera_info["CameraExt"]['y']  ### because pcd was rotated 90 degree
    y = camera_info["CameraExt"]['x'] - distance  ### because pcd was rotated 90 degree
    z = camera_info["CameraExt"]['z']

    roll = camera_info["CameraExt"]['roll']
    pitch = camera_info["CameraExt"]['pitch']
    yaw = camera_info["CameraExt"]['yaw'] + math.pi / 2 ### because pcd was rotated 90 degree

    fx = camera_info["CameraIntMat"][0]
    fy = camera_info["CameraIntMat"][4]
    cx = camera_info["CameraIntMat"][2]
    cy = camera_info["CameraIntMat"][5]
    k1 = camera_info["DistCoeff"][0]
    k2 = camera_info["DistCoeff"][1]
    k3 = camera_info["DistCoeff"][2]
    k4 = camera_info["DistCoeff"][3]
    k5 = 0
    k6 = 0
    p1 = 0
    p2 = 0
    skew = 0

    img = cv2.imread(image_path)
    img_vis = img.copy()
    hi, wi, ci = img.shape
    # list_polygon1 = []

    # Sensors typically provide roll/pitch/yaw in radians; auto-detect unit
    max_abs = max(abs(roll), abs(pitch), abs(yaw))
    radians = True if max_abs <= np.pi * 2.0 else False
    RT = get_rt_world_to_cam(x, y, z, roll, pitch, yaw, radians=radians)
    for idx, point in enumerate(pointList1):
        xl, yl, zl = point[0], point[1], point[2]
        if xl != 0 and yl != 0 and zl != 0:
            # step1: convert lidar to camera coordinate
            # xyz_camera = lidar2cam(xl, yl, zl, x, y, z, w, tx, ty, tz)
            xyz_camera = lidar2cam_v2(xl, yl, zl, RT)
            # step2: normalize
            xy = point2image_plane(xyz_camera)
            # step3: fisheye distortion
            xy_d = apply_distoration(xy[0], xy[1], k1, k2, k3, k4, p1, p2, camera_model="fisheye")
            # step4: compute x,y value in image coordinate
            uv = pixel_coordinate(fx, fy, cx, cy, skew, xy_d[0], xy_d[1])
            if uv[0] < 0 or uv[0] > wi or uv[1] < 0 or uv[1] > hi:
                continue
            else:
                # list_polygon1.append([int(uv[0]), int(uv[1])])
                if type == "boundary":
                    cv2.circle(img_vis, (int(uv[0]), int(uv[1])), 4, (0, 0, 255), thickness=-1)
                if type == "height":
                    cv2.circle(img_vis, (int(uv[0]), int(uv[1])), 4, (0, 255, 255), thickness=-1)
    ext_name = image_path.split('//')[-1]
    print(ext_name)
    os.makedirs(os.path.join(output_save, camera_type), exist_ok=True)
    cv2.imwrite(os.path.join(output_save, ext_name), img_vis)


# overlay2image(dict_camera_type[camera_type], obj1_4_point_world, image_fisheye, "check2.jpg", camera_type, type="boundary")


def overlay2image_height(camera_info, pointList1, pointList2, image_path, output_save, camera_type, type="boundary"):
    # extrinsic parameter
    # x = camera_info["CameraExt"]['x']
    # y = camera_info["CameraExt"]['y']
    # z = camera_info["CameraExt"]['z']

    x = -camera_info["CameraExt"]['y']  ### because pcd was rotated 90 degree
    y = camera_info["CameraExt"]['x'] - distance   ### because pcd was rotated 90 degree
    z = camera_info["CameraExt"]['z']

    roll = camera_info["CameraExt"]['roll']
    pitch = camera_info["CameraExt"]['pitch']
    yaw = camera_info["CameraExt"]['yaw'] + math.pi / 2 ### because pcd was rotated 90 degree

    fx = camera_info["CameraIntMat"][0]
    fy = camera_info["CameraIntMat"][4]
    cx = camera_info["CameraIntMat"][2]
    cy = camera_info["CameraIntMat"][5]
    k1 = camera_info["DistCoeff"][0]
    k2 = camera_info["DistCoeff"][1]
    k3 = camera_info["DistCoeff"][2]
    k4 = camera_info["DistCoeff"][3]
    k5 = 0
    k6 = 0
    p1 = 0
    p2 = 0
    skew = 0

    img = cv2.imread(image_path)
    img_vis = img.copy()
    hi, wi, ci = img.shape
    # list_polygon1 = []

    # Sensors typically provide roll/pitch/yaw in radians; auto-detect unit
    max_abs = max(abs(roll), abs(pitch), abs(yaw))
    radians = True if max_abs <= np.pi * 2.0 else False
    RT = get_rt_world_to_cam(x, y, z, roll, pitch, yaw, radians=radians)
    for idx, point in enumerate(pointList1):
        uv = None
        uv1 = None
        # process for point in list 1
        xl, yl, zl = point[0], point[1], point[2]
        if xl != 0 and yl != 0 and zl != 0:
            # step1: convert lidar to camera coordinate
            # xyz_camera = lidar2cam(xl, yl, zl, x, y, z, w, tx, ty, tz)
            xyz_camera = lidar2cam_v2(xl, yl, zl, RT)
            # step2: normalize
            xy = point2image_plane(xyz_camera)
            # step3: fisheye distortion
            xy_d = apply_distoration(xy[0], xy[1], k1, k2, k3, k4, p1, p2, camera_model="fisheye")
            # step4: compute x,y value in image coordinate
            uv = pixel_coordinate(fx, fy, cx, cy, skew, xy_d[0], xy_d[1])
            if uv[0] < 0 or uv[0] > wi or uv[1] < 0 or uv[1] > hi:
                continue
            else:
                # list_polygon1.append([int(uv[0]), int(uv[1])])
                if type == "boundary":
                    cv2.circle(img_vis, (int(uv[0]), int(uv[1])), 2, (0, 0, 255), thickness=-1)
                # if type == "height":
                #     cv2.circle(img_vis, (int(uv[0]), int(uv[1])), 2, (0, 255, 255), thickness=-1)

        # process for point in list 2
        point = pointList2[idx]
        xl, yl, zl = point[0], point[1], point[2]
        if xl != 0 and yl != 0 and zl != 0:
            # step1: convert lidar to camera coordinate
            # xyz_camera = lidar2cam(xl, yl, zl, x, y, z, w, tx, ty, tz)
            xyz_camera = lidar2cam_v2(xl, yl, zl, RT)
            # step2: normalize
            xy = point2image_plane(xyz_camera)
            # step3: fisheye distortion
            xy_d = apply_distoration(xy[0], xy[1], k1, k2, k3, k4, p1, p2, camera_model="fisheye")
            # step4: compute x,y value in image coordinate
            uv1 = pixel_coordinate(fx, fy, cx, cy, skew, xy_d[0], xy_d[1])
            if uv1[0] < 0 or uv1[0] > wi or uv1[1] < 0 or uv1[1] > hi:
                continue
            else:
                # list_polygon1.append([int(uv[0]), int(uv[1])])
                if type == "boundary":
                    cv2.circle(img_vis, (int(uv1[0]), int(uv1[1])), 2, (0, 0, 255), thickness=-1)
                # if type == "height":
                #     cv2.circle(img_vis, (int(uv1[0]), int(uv1[1])), 2, (0, 255, 255), thickness=-1)
        # nối 2 điểm
        if uv is not None and uv1 is not None and abs(uv1[0]-uv[0]) < 300:
            cv2.line(img_vis, (int(uv[0]), int(uv[1])), (int(uv1[0]), int(uv1[1])), (0, 255, 255), thickness=3)
    ext_name = image_path.split('/')[-1]
    os.makedirs(os.path.join(output_save, camera_type), exist_ok=True)
    print(os.path.join(output_save, camera_type, ext_name))
    cv2.imwrite(os.path.join(output_save, ext_name), img_vis)

def fsd_projection(obj1_4_point_world, list_fish_eye_dict, index_name, output_save, type="boundary"):
    for item in obj1_4_point_world.items():
        camera_type = item[0]
        list_point = item[1]
        overlay2image(dict_camera_type[camera_type], list_point, list_fish_eye_dict[camera_type][index_name], output_save, camera_type, type)

def fsd_projection_height(obj1_4_point_world, obj1_4_point_world2, list_fish_eye_dict, index_name, output_save,  type="height"):
    for item in obj1_4_point_world.items():
        camera_type = item[0]
        list_point1 = item[1]
        list_point2 = obj1_4_point_world2[camera_type]
        overlay2image_height(dict_camera_type[camera_type], list_point1, list_point2, list_fish_eye_dict[camera_type][index_name], output_save, camera_type, type)
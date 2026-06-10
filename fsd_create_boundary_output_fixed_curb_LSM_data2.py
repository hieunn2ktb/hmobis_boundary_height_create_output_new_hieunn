import os
import pickle
import re
import cv2
import json
from PIL import Image, ImageDraw
from fsd_check_projection import fsd_projection
import math
import numpy as np


# clsID = {"categories": [
#     {"id": 213485, "name": "Curbspace"},
#     {"id": 213486, "name": "FreeSpace"},
#     {"id": 213487, "name": "Other"},
#     {"id": 213488, "name": "Drivable Occlusion Space"},
#     {"id": 213489, "name": "Non Drivable Occlusion Space"},
#     {"id": 213490, "name": "Manmade"},
#     {"id": 213491, "name": "Obstade"},
#     {"id": 213492, "name": "Car"},
#     {"id": 213493, "name": "Truck"},
#     {"id": 213494, "name": "Bus"},
#     {"id": 213495, "name": "Terrain"},
#     {"id": 213496, "name": "Vegetation"},
#     {"id": 213497, "name": "Pedestrian"},
#     {"id": 213498, "name": "Child"},
#     {"id": 213499, "name": "bicycle"},
#     {"id": 213500, "name": "motorcycle"},
#     {"id": 213501, "name": "Stopper"},
#     {"id": 213502, "name": "Pillar"},
#     {"id": 213503, "name": "Ego Vehicle"},
#     {"id": 213504, "name": "Drivable UnknownSpace"},
#     {"id": 213505, "name": "Non Drivable UnknownSpace"},
#     {"id": 213506, "name": "Downhill"},
#     {"id": 213507, "name": "Uphill"}
# ]}
clsID = {"categories": [
    {"id": 212953, "name": "Curbspace"},
    {"id": 212954, "name": "FreeSpace"},
    {"id": 212955, "name": "Other"},
    {"id": 212956, "name": "Drivable Occlusion Space"},
    {"id": 212957, "name": "Non Drivable Occlusion Space"},
    {"id": 212958, "name": "Manmade"},
    {"id": 212959, "name": "Obstade"},
    {"id": 212960, "name": "Car"},
    {"id": 212961, "name": "Truck"},
    {"id": 212962, "name": "Bus"},
    {"id": 212963, "name": "Terrain"},
    {"id": 212964, "name": "Vegetation"},
    {"id": 212965, "name": "Pedestrian"},
    {"id": 212966, "name": "Child"},
    {"id": 212967, "name": "bicycle"},
    {"id": 212968, "name": "motorcycle"},
    {"id": 212969, "name": "Stopper"},
    {"id": 212970, "name": "Pillar"},
    {"id": 212971, "name": "Ego Vehicle"},
    {"id": 212972, "name": "Drivable UnknownSpace"},
    {"id": 212973, "name": "Non Drivable UnknownSpace"},
    {"id": 212974, "name": "Downhill"},
    {"id": 212975, "name": "Uphill"}
]}

class_to_id = {}
for item in clsID["categories"]:
    class_to_id[item["name"]] = item["id"]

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


def convert_list(original_list):
    original_list = original_list[0]
    converted_list = []
    for i in range(0, len(original_list) - (len(original_list) % 2), 2):
        converted_list.append((original_list[i], original_list[i + 1]))

    if len(original_list) % 2 != 0:
        print(f"Lưu ý: Danh sách ban đầu có số phần tử lẻ. Phần tử cuối cùng là: {original_list[-1]}")

    return converted_list


def format_datetime_string(s):
    parts = s.split('-')
    date_part = "".join(parts[:3])
    time_part = "".join(parts[3:])
    result = f"{date_part}_{time_part}"
    return result


def load_coco_import_segment(coco_file, class_remove):
    """
    기존 curb polygon 전체 제거 로직 제거.
    ray별로 class 판단할 수 있도록 class 정보 포함하여 polygon 유지.
    """
    object_dict = {}
    images_dict = {}
    categories_dict = {}
    list_segment_annotations = {}

    with open(coco_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        categories = data["categories"]
        for idx, item in enumerate(categories):
            categories_dict[item["id"]] = (item["name"], idx)

        images = data["images"]
        for item in images:
            images_dict[item["id"]] = item["file_name"].split("/")[-1]

        annotations = data["annotations"]
        for item in annotations:
            img_name = images_dict[item["image_id"]]
            if img_name not in object_dict:
                object_dict[img_name] = []
                list_segment_annotations[img_name] = []

            cls_name = categories_dict[item["category_id"]][0]
            seg_pts = convert_list(item["segmentation"])

            if item["category_id"] not in class_remove:
                object_dict[img_name].append({
                    "class": cls_name,
                    "segmentation": item["segmentation"],
                    "color": color_define[categories_dict[item["category_id"]][1]]
                })
                list_segment_annotations[img_name].append({
                    "class": cls_name,
                    "points": seg_pts
                })

    return object_dict, list_segment_annotations


def find_intersection(p1, p2, center, ray_end):
    """
    선분과 ray의 교점 계산
    """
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


def deduplicate_intersections(intersections, dist_tol=1.0):
    """
    같은 polygon edge에서 중복으로 잡히는 교점 정리
    """
    if not intersections:
        return []

    intersections.sort(key=lambda x: x["dist_sq"])
    deduped = []
    for item in intersections:
        if not deduped:
            deduped.append(item)
            continue

        prev = deduped[-1]
        same_poly = (prev["polyline_idx"] == item["polyline_idx"])
        close_dist = abs(prev["dist_sq"] - item["dist_sq"]) <= dist_tol
        same_class = (prev["class_name"] == item["class_name"])

        if same_poly and close_dist and same_class:
            continue
        deduped.append(item)

    return deduped


def select_boundary_intersection(intersections):
    """
    ray별 class 판단 로직

    규칙:
    1) 첫 번째 class가 Curbspace -> 바로 boundary 사용
    2) 첫 번째 class가 Other -> Other skip
       그 다음이 Curbspace면 그것도 skip
       이후 다음 장애물/유효 객체를 boundary로 사용
    3) 첫 번째가 Curbspace/Other 외 class면 바로 boundary 사용
    """
    if not intersections:
        return None

    intersections = deduplicate_intersections(intersections)

    first_cls = intersections[0]["class_name"]

    # 첫 번째가 curb면 바로 채택
    if first_cls == "Curbspace":
        return intersections[0]

    # 첫 번째가 other면:
    # leading Other 전부 skip -> 바로 뒤 첫 Curbspace 1회 skip -> 그 다음 유효 객체 채택
    if first_cls == "Other":
        idx = 0

        # 1) leading Other skip
        while idx < len(intersections) and intersections[idx]["class_name"] == "Other":
            idx += 1

        # 2) 바로 뒤 첫 Curbspace 1회 skip
        if idx < len(intersections) and intersections[idx]["class_name"] == "Curbspace":
            idx += 1

        # 3) 이후 다시 Other/Curbspace가 연달아 나오면 계속 skip
        while idx < len(intersections) and intersections[idx]["class_name"] in ("Other", "Curbspace"):
            idx += 1

        if idx < len(intersections):
            return intersections[idx]
        return None

    # 첫 번째가 일반 장애물이면 바로 사용
    return intersections[0]


def draw_faded_polar_grid_with_mask_and_connector(image_path, num_rays, list_poly_info, resolution):
    """
    ray별 class 판단 적용 버전
    """
    try:
        base_image = Image.open(image_path).convert("RGBA")
        cv_img = cv2.imread(image_path)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy tệp tại đường dẫn: {image_path}")
        return None
    except Exception as e:
        print(f"Lỗi khi mở hình ảnh: {e}")
        return None

    dict_object_flag = {}
    width, height = base_image.size
    center_x, center_y = int(width / 2), int(height / 2)
    center = (center_x, center_y)

    max_radius = max(center_x, center_y)

    grid_layer = Image.new("RGBA", base_image.size, (0, 0, 0, 0))
    draw_on_grid = ImageDraw.Draw(grid_layer)

    result_distances = [0.00] * num_rays
    intersections_coords = []

    grid_color = (0, 0, 255, 180)
    line_width = 1
    marker_color = (255, 0, 0, 255)
    marker_radius = 2
    connector_color = (255, 0, 0, 255)
    connector_width = 2
    center_dot_color = (0, 255, 0, 255)
    center_dot_radius = 3

    if num_rays > 0:
        for angle_idx in range(num_rays):
            angle_deg = 270 + angle_idx * (360 / num_rays)
            normalized_angle_deg = angle_deg % 360
            angle_rad = math.radians(normalized_angle_deg)

            end_x_radius = center_x + max_radius * math.cos(angle_rad)
            end_y_radius = center_y - max_radius * math.sin(angle_rad)

            ray_intersections = []

            for polyline_idx, poly_info in enumerate(list_poly_info):
                class_name = poly_info["class"]
                polyline_points = poly_info["points"]

                if len(polyline_points) <= 1:
                    continue

                for i in range(len(polyline_points)):
                    if i == len(polyline_points) - 1:
                        seg_start = polyline_points[i]
                        seg_end = polyline_points[0]
                    else:
                        seg_start = polyline_points[i]
                        seg_end = polyline_points[i + 1]

                    intersection_point = find_intersection(
                        seg_start,
                        seg_end,
                        center,
                        (end_x_radius, end_y_radius)
                    )

                    if intersection_point:
                        dist_sq = (intersection_point[0] - center_x) ** 2 + (intersection_point[1] - center_y) ** 2

                        if dist_sq <= max_radius ** 2:
                            ray_intersections.append({
                                "class_name": class_name,
                                "dist_sq": dist_sq,
                                "point": (intersection_point[0], intersection_point[1]),
                                "polyline_idx": polyline_idx
                            })

            selected = select_boundary_intersection(ray_intersections)

            if selected is not None:
                inter_x, inter_y = selected["point"]
                distance = math.sqrt(selected["dist_sq"])
                sel_idx = selected["polyline_idx"]
                dict_object_flag[tuple(list_poly_info[sel_idx]["points"])] = True
            else:
                inter_x, inter_y = end_x_radius, end_y_radius
                distance = max_radius

            draw_on_grid.line([(center_x, center_y), (inter_x, inter_y)], fill=grid_color, width=line_width)
            intersections_coords.append((inter_x, inter_y))

            bbox = (
                inter_x - marker_radius,
                inter_y - marker_radius,
                inter_x + marker_radius,
                inter_y + marker_radius
            )
            draw_on_grid.ellipse(bbox, fill=marker_color)
            result_distances[angle_idx] = round(float(distance * resolution), 2)

    if len(intersections_coords) > 1:
        draw_on_grid.line(intersections_coords, fill=connector_color, width=connector_width)
        draw_on_grid.line([intersections_coords[-1], intersections_coords[0]], fill=connector_color, width=connector_width)

    bbox_center = (
        center_x - center_dot_radius,
        center_y - center_dot_radius,
        center_x + center_dot_radius,
        center_y + center_dot_radius
    )
    draw_on_grid.ellipse(bbox_center, fill=center_dot_color)

    black_fill = Image.new("RGBA", base_image.size, (0, 0, 0, 255))

    mask = Image.new("L", base_image.size, 0)
    draw_on_mask = ImageDraw.Draw(mask)

    bbox_circle = (
        center_x - max_radius,
        center_y - max_radius,
        center_x + max_radius,
        center_y + max_radius
    )
    draw_on_mask.ellipse(bbox_circle, fill=255)

    inverted_mask = Image.eval(mask, lambda a: 255 - a)
    masked_base_image = Image.composite(black_fill, base_image, inverted_mask)
    final_image = Image.alpha_composite(masked_base_image, grid_layer)

    return final_image.convert("RGB"), result_distances, dict_object_flag, intersections_coords


# =========================
# config
# =========================
# prefix = "2025-06-09-13-54-59"
# # img_folder = "E://00_Mobis_BEV/FSD_Error//new_height_boundary_final_v19_data2//boundary//2025-10-24-10-23-41//bev"
# # coco_json_path = "E://00_Mobis_BEV//FSD_Error//new_height_boundary_final_v19_data2//boundary//2025-10-24-10-23-41//20260406210159166_coco_import.json"
# # fish_eye_folder = "E://00_Mobis_BEV//FSD_Error//new_height_boundary_final_v19_data2//boundary//2025-10-24-10-23-41//fish_eye"
#
# img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
# coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
# fish_eye_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_fish_eye//".format(prefix, prefix)
# # pcd_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//pcd_color_104404".format(prefix)


# prefix = "2025-12-17-10-44-04"
# img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
# coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
# fish_eye_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_fish_eye//".format(prefix, prefix)
# pcd_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//pcd_color_104404".format(prefix)

prefix = "2025-04-22-12-21-04"
img_folder = "F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//images".format(prefix)
coco_json_path = "F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//{}_coco_import.json".format(prefix, prefix)
fish_eye_folder = "F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//{}_fish_eye//".format(prefix, prefix)
pcd_folder = "F:\FSD\hmobis_boundary_height_create_output_new_hieunn//hmobis_boundary_height_create_output_new_hieunn//{}//pcd_color_122104".format(prefix)

# prefix = "2025-04-22-12-33-17"
# img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
# coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
# fish_eye_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_fish_eye//".format(prefix, prefix)
# pcd_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//pcd_color_123317".format(prefix)

# boundary 계산에서 완전히 제외할 class
# Other는 이제 ray 로직에서 사용해야 하므로 제거 대상에서 빼야 함
class_remove = [
    class_to_id["Ego Vehicle"],
    class_to_id["Drivable Occlusion Space"],
    class_to_id["FreeSpace"],
    class_to_id["Non Drivable Occlusion Space"],
    class_to_id["Uphill"],
    class_to_id["Downhill"]
]

num_rays_to_draw = 360
resolution = 0.025
x_range = [-20, 20]
y_range = [-20, 20]

object_dicts, list_segment_annotations = load_coco_import_segment(coco_json_path, class_remove)

list_img_fsd = os.listdir(img_folder)
list_img_fsd = sorted(list_img_fsd)
pattern = r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}"
seq_name = re.findall(pattern, img_folder)[0]

# process fish eye images
fish_left = os.listdir(os.path.join(fish_eye_folder, "fish_left_camera"))
dict_left = {}
for img_n in fish_left:
    dict_left[img_n.split("_")[-1].split(".")[0]] = os.path.join(fish_eye_folder, "fish_left_camera", img_n)

fish_right = os.listdir(os.path.join(fish_eye_folder, "fish_right_camera"))
dict_right = {}
for img_n in fish_right:
    dict_right[img_n.split("_")[-1].split(".")[0]] = os.path.join(fish_eye_folder, "fish_right_camera", img_n)

fish_back = os.listdir(os.path.join(fish_eye_folder, "fish_back_camera"))
dict_back = {}
for img_n in fish_back:
    dict_back[img_n.split("_")[-1].split(".")[0]] = os.path.join(fish_eye_folder, "fish_back_camera", img_n)

fish_front = os.listdir(os.path.join(fish_eye_folder, "fish_front_camera"))
dict_front = {}
for img_n in fish_front:
    dict_front[img_n.split("_")[-1].split(".")[0]] = os.path.join(
        fish_eye_folder, "fish_front_camera", img_n
    )

list_fish_eye_dict = {
    "fish_left_camera": dict_left,
    "fish_right_camera": dict_right,
    "fish_front_camera": dict_front,
    "fish_back_camera": dict_back
}

boundary_output = f"fsd_boundary_{seq_name}"
os.makedirs(boundary_output, exist_ok=True)

boundary_output_projection = f"fsd_boundary_{seq_name}_projection"
os.makedirs(boundary_output_projection, exist_ok=True)

vis_boundary_output = os.path.join(boundary_output, "boundary_viz")
os.makedirs(vis_boundary_output, exist_ok=True)

dict_boundary_fs = {}

for idx, img_name in enumerate(list_img_fsd):
    if img_name in object_dicts:
        print(f"process file: {img_name}")
        index_name = img_name.split(".")[0].split("_")[-1]
        img_path = os.path.join(img_folder, img_name)
        img = cv2.imread(img_path)
        h, w, c = img.shape

        print("process get distance ...")
        faded_polar_image, distance, dict_object_flag, intersections_coords = draw_faded_polar_grid_with_mask_and_connector(
            img_path,
            num_rays_to_draw,
            list_segment_annotations[img_name],
            resolution
        )
        print("process get distance done!")

        vis_name = "PRK3_BEV_GT_FSD_" + format_datetime_string(seq_name) + "_1920x1080_15H_" + index_name + ".jpg"
        npy_name = "PRK3_BEV_GT_FSD_" + format_datetime_string(seq_name) + "_1920x1080_15H_" + index_name + ".npy"

        distance_npy = np.array(distance).reshape(1, 360)
        np.save(os.path.join(boundary_output, npy_name), distance_npy)

        faded_polar_image.save(os.path.join(vis_boundary_output, vis_name))

        print("Start projection check ...")
        intersections_coords_int = [(int(p[0]), int(p[1])) for p in intersections_coords]
        dict_boundary_fs[img_name] = intersections_coords_int

        for point in intersections_coords_int:
            cv2.circle(img, (point[0], point[1]), 8, (0, 0, 255), -1)
        cv2.imwrite("cropped_check_point.jpg", img)

        obj1_4_point_world = {
            "fish_left_camera": [],
            "fish_right_camera": [],
            "fish_front_camera": [],
            "fish_back_camera": []
        }

        padding = 0
        for p in intersections_coords_int:
            if p[0] > 850 and p[1] < 1600:
                px_pcd = p[0] * resolution + x_range[0]
                py_pcd = (h - p[1] + padding) * resolution + y_range[0]
                pz_pcd = 0.1
                obj1_4_point_world["fish_right_camera"].append((px_pcd, py_pcd, pz_pcd))

            if p[0] < 720 and p[1] < 1600:
                px_pcd = p[0] * resolution + x_range[0]
                py_pcd = (h - p[1] + padding) * resolution + y_range[0]
                pz_pcd = 0.1
                obj1_4_point_world["fish_left_camera"].append((px_pcd, py_pcd, pz_pcd))

            if p[0] < 1600 and p[1] < 600:
                px_pcd = p[0] * resolution + x_range[0]
                py_pcd = (h - p[1] + padding) * resolution + y_range[0]
                pz_pcd = 0.1
                obj1_4_point_world["fish_front_camera"].append((px_pcd, py_pcd, pz_pcd))

            if p[0] < 1600 and p[1] > 1000:
                px_pcd = p[0] * resolution + x_range[0]
                py_pcd = (h - p[1] + padding) * resolution + y_range[0]
                pz_pcd = 0.1
                obj1_4_point_world["fish_back_camera"].append((px_pcd, py_pcd, pz_pcd))

        fsd_projection(obj1_4_point_world, list_fish_eye_dict, index_name, boundary_output_projection)
        print("Projection check done!")

with open(f"dict_boundary_fs_{prefix}.pkl", "wb") as f:
    pickle.dump(dict_boundary_fs, f)

print("all done")
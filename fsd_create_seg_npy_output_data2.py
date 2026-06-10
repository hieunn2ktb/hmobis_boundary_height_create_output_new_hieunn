import os
import numpy as np
import re
import cv2
import json

### Input: segmentation information of each object
### segmentation define by many points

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
    "Pillar": {"id": 108, "color": (255,255,0)},
    "Ego Vehicle": {"id": 109, "color": (64, 0, 128)},
    "Drivable UnknownSpace": {"id": 104, "color": (255, 128, 0)},
    "Non Drivable UnknownSpace": {"id": 105, "color": (128, 0, 0)},
    "Downhill": {"id": 209, "color": (136, 98, 36)},
    "Uphill": {"id": 210, "color": (255, 192, 217)},
}

def rgb_to_bgr(color):
    return (color[2], color[1], color[0])

def convert_list(original_list):
    original_list = original_list[0]
    converted_list = []
    for i in range(0, len(original_list) - (len(original_list) % 2), 2):
        converted_list.append((original_list[i], original_list[i + 1]))
    if len(original_list) % 2 != 0:
        print(f"Lưu ý: Danh sách ban đầu có số phần tử lẻ. Phần tử cuối cùng là: {original_list[-1]}")
    return converted_list

def load_coco_import_segment(coco_file):
    object_dict = {}
    images_dict = {}
    categories_dict = {}
    list_segment_annotations = {}
    with open(coco_file, "r") as f:
        data = json.load(f)
        categories = data["categories"]
        list_class = [t["name"] for t in categories]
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

            class_name = categories_dict[item["category_id"]][0]
            object_dict[img_name].append({
                "class": class_name,
                "segmentation": item["segmentation"]
            })
            list_segment_annotations[img_name].append(convert_list(item["segmentation"]))
    return object_dict, list_segment_annotations, list_class

def visualize_npy_mask(file_path, height, width, output_image_path):
    try:
        flattened_mask = np.load(file_path)
        reshaped_mask = flattened_mask.reshape((height, width))

        colored_image = np.zeros((height, width, 3), dtype=np.uint8)
        for class_name, info in class_map.items():
            class_id = info["id"]
            color_bgr = rgb_to_bgr(info["color"])
            y_coords, x_coords = np.where(reshaped_mask == class_id)
            colored_image[y_coords, x_coords] = color_bgr

        cv2.imwrite(output_image_path, colored_image)
        print(f"Saved visualization: {output_image_path}")
    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except Exception as e:
        print(f"Error: {e}")

def format_datetime_string(s):
    parts = s.split('-')
    date_part = "".join(parts[:3])
    time_part = "".join(parts[3:])
    return f"{date_part}_{time_part}"

# --- MAIN ---
# img_folder = "C://Users//infiniq_vn_remote_01//Downloads//pack2327//boundary//2025-09-11-16-59-41//2025-09-11-16-59-41"
# coco_json_path = "C://Users//infiniq_vn_remote_01//Downloads//pack2327//boundary//2025-09-11-16-59-41//20260324185927365_coco_import.json"
#
# prefix = "2025-12-17-10-44-04"
# img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
# coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
# prefix = "2025-06-09-13-54-59"
# img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
# coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
# fish_eye_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_fish_eye//".format(prefix, prefix)


# prefix = "2025-04-22-12-33-17"
# img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
# coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
# fish_eye_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_fish_eye//".format(prefix, prefix)
# pcd_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//pcd_color_123317".format(prefix)
prefix = "2025-09-23-09-49-51"
img_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//images".format(prefix)
coco_json_path = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_coco_import.json".format(prefix, prefix)
fish_eye_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//{}_fish_eye//".format(prefix, prefix)
pcd_folder = "C://INFINIQ//Hmobis//hmobis_boundary_height_create_output_new//{}//pcd_color_094951".format(prefix)

object_dicts, list_segment_annotations, list_class = load_coco_import_segment(coco_json_path)

list_img_fsd = sorted(os.listdir(img_folder))
seq_name = re.findall(r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}", img_folder)[0]

seg_output = f"fsd_segment_{seq_name}"
os.makedirs(seg_output, exist_ok=True)
vis_seg_output = os.path.join(seg_output, "pcd_raw_viz")
os.makedirs(vis_seg_output, exist_ok=True)

for img_name in list_img_fsd:
    if img_name not in object_dicts:
        continue

    print(img_name)
    index_name = img_name.split(".")[0].split("_")[-1]
    img_path = os.path.join(img_folder, img_name)
    img = cv2.imread(img_path)
    h, w, c = img.shape

    mask = np.zeros((h, w), dtype=np.int32)
    for item in object_dicts[img_name]:
        polygon_obj = convert_list(item['segmentation'])
        class_name = item['class']
        class_id = class_map[class_name]["id"]

        # 한 번에 mask에 바로 채움 (temp_mask 제거)
        cv2.fillPoly(mask, [np.array(polygon_obj)], class_id)

    flattened_mask = mask.flatten()
    vis_name = f"PRK3_BEV_GT_FSD_{format_datetime_string(seq_name)}_1920x1080_15H_{index_name}.jpg"
    npy_name = f"PRK3_BEV_GT_FSD_{format_datetime_string(seq_name)}_1920x1080_15H_{index_name}.npy"

    np.save(os.path.join(seg_output, npy_name), flattened_mask)
    visualize_npy_mask(os.path.join(seg_output, npy_name), h, w, os.path.join(vis_seg_output, vis_name))

    print("done")
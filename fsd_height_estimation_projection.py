### code flow create to npy file for boundary and height estimation task
import json
import os
import math
import numpy as np
import re
from fsd_check_projection import fsd_projection_height
import cv2
from shapely.geometry import Point, Polygon


def is_point_in_polygon_shapely(point, polygon_coords):
    """
    Kiểm tra xem một điểm có nằm trong (hoặc trên biên) của một đa giác hay không
    sử dụng thư viện Shapely.

    Args:
        point (tuple): Điểm cần kiểm tra (x, y).
        polygon_coords (list): Danh sách các tuple (x, y) là tọa độ đỉnh của đa giác.

    Returns:
        bool: True nếu điểm nằm trong hoặc trên biên, False nếu không.
    """

    # 1. Tạo đối tượng Point từ điểm cần kiểm tra
    p = Point(point)

    # 2. Tạo đối tượng Polygon từ danh sách các đỉnh
    poly = Polygon(polygon_coords)

    # 3. Sử dụng phương thức 'contains' hoặc 'within'
    # * contains(other): Trả về True nếu đối tượng (polygon) chứa hoàn toàn 'other' (point).
    # * within(other): Trả về True nếu đối tượng (point) nằm hoàn toàn trong 'other' (polygon).

    # Lưu ý: Theo Shapely, 'contains' và 'within' không bao gồm biên.
    # Để bao gồm biên (như Ray Casting), ta dùng phương thức 'intersects'.
    # Tuy nhiên, cách phổ biến nhất để bao gồm biên là dùng 'touches' hoặc 'within' kết hợp với 'touches'.

    # Cách đơn giản và phổ biến (chỉ bao gồm bên trong):
    # return poly.contains(p)

    # Cách bao gồm biên (nội dung bài toán thường yêu cầu):
    return poly.contains(p) or poly.touches(p)


def visualize_polar_data_final_with_contour(npy_file_path, fsd_boundary_result_img_test, polygon_points, height_value, image_size=1600):
    """
    Chuyển đổi dữ liệu từ tọa độ cực sang ảnh MÀU, highlight điểm gần tâm nhất
    và nối các điểm này lại thành một đường bao (contour) màu xanh lá.
    """
    try:
        height_data = np.load(npy_file_path)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file tại đường dẫn {npy_file_path}")
        return
    except Exception as e:
        print(f"Lỗi khi đọc file .npy: {e}")
        return

    dict_projection = {}
    index_name = npy_file_path.split("_")[-1].split(".")[0]
    num_rings, num_angles = height_data.shape  # 800, 360
    center_x = image_size // 2
    center_y = int(image_size // 2)
    # center_y = int(image_size // 2)

    # 3. Tạo mảng ảnh 2D MÀU rỗng (3 kênh BGR)
    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)

    # Cài đặt Góc
    start_angle_degrees = 270
    angle_step_degrees = 360.0 / num_angles

    # Chuẩn bị Polygon cho kiểm tra ranh giới
    try:
        # Chuyển đổi list of tuples/list sang mảng NumPy và định hình lại
        # Nếu polygon_points là list of (x, y) tuples:
        polygon_array = np.array(polygon_points, dtype=np.int32)
        # Reshape thành dạng (N, 1, 2) nếu cần cho cv2
        if polygon_array.ndim == 2 and polygon_array.shape[1] == 2:
            polygon_array = polygon_array.reshape((-1, 1, 2))
        else:
            print("Lỗi: Dữ liệu polygon_points không đúng định dạng.")
            return

    except Exception as e:
        print(f"Lỗi khi chuẩn bị polygon: {e}")
        return

    # 4b. PASS 2: Highlight điểm gần tâm nhất (Closest Non-Zero Point) VÀ LƯU TỌA ĐỘ
    HIGHLIGHT_SIZE = 3
    RADIUS = HIGHLIGHT_SIZE // 2
    YELLOW_BGR = [0, 255, 255]

    # Khởi tạo danh sách để lưu tọa độ (x, y) của các điểm vàng
    closest_points = []
    polygon_points = [(750,750), (850,750), (850,950), (750,950)]
    # polygon_points = [(750, 623), (850, 623), (850, 723), (750, 723)]
    for a_idx in range(num_angles):
        # Duyệt từ tâm (r_idx=0) ra ngoài
        for r_idx in range(num_rings):
            if r_idx >= 10:
                if height_data[r_idx, a_idx] >= height_value:
                    # Tính toán tọa độ
                    pixel_radius = r_idx
                    angle_degrees = start_angle_degrees + (a_idx * angle_step_degrees)
                    angle_radians = math.radians(angle_degrees)

                    x_offset = pixel_radius * math.cos(angle_radians)
                    y_offset = - pixel_radius * math.sin(angle_radians)

                    x = int(center_x + x_offset)
                    y = int(center_y + y_offset)

                    # tính toán phạm vi xe ego để không visualize trong phạm vi xe ego
                    # xe có tâm tại vị trí (800, 800), 4 góc là (750,750), (850,750), (750,950), (850,950)
                    is_inside = is_point_in_polygon_shapely((x, y), polygon_points)
                    # if not is_inside:
                    #     print()
                    # --- HIGHLIGHT VÀ LƯU ---
                    # Hàm trả về: >0 (nằm trong), =0 (trên ranh giới), <0 (nằm ngoài)
                    # Ta muốn điểm phải nằm TRONG hoặc TRÊN ranh giới (>= 0)
                    delta = 0.0
                    distance = cv2.pointPolygonTest(polygon_array, (x, y), False)
                    if distance + delta >= 0:
                        dict_projection[(x, y)] = height_data[r_idx, a_idx]
                        if 0 <= x < image_size and 0 <= y < image_size and not is_inside:
                            # 1. Highlight hình vuông
                            y_start = max(0, y - RADIUS)
                            y_end = min(image_size, y + RADIUS + 1)
                            x_start = max(0, x - RADIUS)
                            x_end = min(image_size, x + RADIUS + 1)
                            image[y_start:y_end, x_start:x_end] = YELLOW_BGR
                            # 2. Lưu tọa độ điểm trung tâm (x, y)
                            closest_points.append((x, y))
                            break

                # 4c. PASS 3: Nối các điểm đã lưu thành đường bao
    CONTOUR_BGR = [0, 255, 255]  # Màu xanh lá cây (Green)
    THICKNESS = 2  # Độ dày của đường bao

    if len(closest_points) >= 2:
        # visualize into boundary image
        boundary_img = cv2.imread(fsd_boundary_result_img_test)
        # Nối điểm cuối với điểm đầu để tạo thành đường bao kín
        for i in range(len(closest_points)):
            p1_x, p1_y = closest_points[i]

            # Điểm tiếp theo (vòng lặp)
            p2_x, p2_y = closest_points[(i + 1) % len(closest_points)]

            # Vẽ đường thẳng giữa hai điểm
            cv2.line(boundary_img, (p1_x, p1_y), (p2_x, p2_y), CONTOUR_BGR, THICKNESS)

    # 5. Lưu ảnh vị trí điểm bắt đầu có độ cao
    # save_line_check = os.path.join(height_output_projection, "overlap_check_{}.jpg".format(index_name))
    # cv2.imwrite(save_line_check, boundary_img)

    # print(f"✅ Đã tạo ảnh 2D MÀU kích thước {image_size}x{image_size} thành công.")
    # print(f"Đã nối các điểm gần tâm nhất bằng đường màu xanh lá.")
    obj1_4_point_world = {
        "fish_left_camera": [],
        "fish_right_camera": [],
        "fish_front_camera": [],
        "fish_back_camera": []
    }
    obj1_4_point_world2 = {
        "fish_left_camera": [],
        "fish_right_camera": [],
        "fish_front_camera": [],
        "fish_back_camera": []
    }
    # check projection
    # 3/resolution is 3 meter (distance from front wheel axle to rear wheel axle)
    # image have center point is front wheel axle but pcd have center point is rear wheel axle
    h = image_size
    padding = 0
    for p in list(dict_projection.keys()):
        pz_pcd = 0.1
        if p[0] > 850 and p[1] < 1600:  ### remove point not in right direction
            px_pcd = p[0] * resolution + x_range[0]
            py_pcd = (h - p[1] + padding) * resolution + y_range[0]
            obj1_4_point_world["fish_right_camera"].append((px_pcd, py_pcd, pz_pcd))
            obj1_4_point_world2["fish_right_camera"].append((px_pcd, py_pcd, pz_pcd + dict_projection[(p[0], p[1])]))
        if p[0] < 720 and p[1] < 1600:  ### remove point not in left direction
            px_pcd = p[0] * resolution + x_range[0]
            py_pcd = (h - p[1] + padding) * resolution + y_range[0]
            obj1_4_point_world["fish_left_camera"].append((px_pcd, py_pcd, pz_pcd))
            obj1_4_point_world2["fish_left_camera"].append((px_pcd, py_pcd, pz_pcd + dict_projection[(p[0], p[1])]))
        if p[0] < 1600 and p[1] < 600:  ### remove point not in front direction
            px_pcd = p[0] * resolution + x_range[0]
            py_pcd = (h - p[1] + padding) * resolution + y_range[0]
            obj1_4_point_world["fish_front_camera"].append((px_pcd, py_pcd, pz_pcd))
            obj1_4_point_world2["fish_front_camera"].append((px_pcd, py_pcd, pz_pcd + dict_projection[(p[0], p[1])]))
        if p[0] < 1600 and p[1] > 1000:  ### remove point not in back direction
            px_pcd = p[0] * resolution + x_range[0]
            py_pcd = (h - p[1] + padding) * resolution + y_range[0]
            obj1_4_point_world["fish_back_camera"].append((px_pcd, py_pcd, pz_pcd))
            obj1_4_point_world2["fish_back_camera"].append((px_pcd, py_pcd, pz_pcd + dict_projection[(p[0], p[1])]))
    # projection
    fsd_projection_height(obj1_4_point_world, obj1_4_point_world2, list_fish_eye_dict, index_name, height_output_projection, type="height")


if __name__ == "__main__":
    # config
    resolution = 0.025
    x_range = [-20, 20]
    y_range = [-20, 20]
    HEIGHT_VALUE_CHECK_FROM = 0.1
    prefix = "2025-04-22-12-21-04"

    fsd_height_folder = (
        r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn\hmobis_boundary_height_create_output_new_hieunn"
        r"//fsd_height_{}//".format(prefix)
    )  ### folder contain .npy height file
    fsd_boundary_vis = (
        r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn\hmobis_boundary_height_create_output_new_hieunn"
        r"//fsd_boundary_{}//boundary_viz//".format(prefix)
    )  ### folder contain boundary visualize file
    with open(
        r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn\hmobis_boundary_height_create_output_new_hieunn"
        r"//boundary_{}.json".format(prefix),
        "r"
    ) as f:
        data = json.load(f)

    # process fish eye images
    fish_eye_folder = (
        r"F:\FSD\hmobis_boundary_height_create_output_new_hieunn\hmobis_boundary_height_create_output_new_hieunn"
        r"//fsd_boundary_{}_projection//".format(prefix)
    )  ### Fisheye folder to projection height
    pattern = r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}"
    seq_name = re.findall(pattern, fish_eye_folder)[0]
    height_output_projection = "fsd_height_{}_projection".format(seq_name)
    os.makedirs(height_output_projection, exist_ok=True)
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
            os.path.join(fish_eye_folder, "fish_front_camera", img_n))

    list_fish_eye_dict = {
        "fish_left_camera": dict_left,
        "fish_right_camera": dict_right,
        "fish_front_camera": dict_front,
        "fish_back_camera": dict_back
    }

    list_npy = os.listdir(fsd_height_folder)
    list_npy = sorted(list_npy)
    for item in list_npy:
        try:
            if ".npy" in item:
                npy_file_path = os.path.join(fsd_height_folder, item)
                print(npy_file_path)
                idx_name = npy_file_path.split("_")[-1].split(".")[0]
                fsd_boundary_result_img = fsd_boundary_vis + item.replace(".npy", ".jpg").replace("height", "boundary")
                visualize_polar_data_final_with_contour(npy_file_path, fsd_boundary_result_img, data[idx_name], HEIGHT_VALUE_CHECK_FROM, image_size=1600)
        except:
            continue

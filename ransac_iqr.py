import open3d as o3d
import numpy as np
from sklearn.linear_model import RANSACRegressor


def get_stable_road_metrics(file_path):
    # 1. Load file PCD
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points)

    # 2. Chuẩn bị dữ liệu cho RANSAC
    # Chúng ta dùng X, Y để dự đoán Z (mặt phẳng: Z = aX + bY + d)
    X = points[:, :2]
    y = points[:, 2]

    # 3. Cấu hình RANSACRegressor
    # random_state=42: Đảm bảo kết quả không đổi giữa các lần chạy
    # residual_threshold=0.1: Chỉ lấy các điểm lệch khỏi mặt phẳng tối đa 10cm
    ransac = RANSACRegressor(residual_threshold=0.1, random_state=42)
    ransac.fit(X, y)

    # 4. Trích xuất các điểm thuộc mặt đường (Inliers)
    inlier_mask = ransac.inlier_mask_
    road_z = y[inlier_mask]

    # visualize
    # ********************************************************************
    # outlier_mask = ~inlier_mask
    # # 4. Tạo 2 Point Cloud riêng biệt để tô màu
    # # --- Mặt đường (Inliers) ---
    # road_pcd = pcd.select_by_index(np.where(inlier_mask)[0])
    # road_pcd.paint_uniform_color([1, 0, 0])  # Tô màu ĐỎ [R, G, B]
    #
    # # --- Phần còn lại (Outliers) ---
    # other_pcd = pcd.select_by_index(np.where(outlier_mask)[0])
    # other_pcd.paint_uniform_color([0.6, 0.6, 0.6])  # Tô màu XÁM
    #
    # # 5. Visualize kết quả
    # print("Đang mở cửa sổ Visualize. Dùng chuột để xoay/thu phóng.")
    # o3d.visualization.draw_geometries([road_pcd, other_pcd],
    #                                   window_name="RANSAC Road Segmentation (Red: Road)")  # Điều chỉnh kích thước điểm
    # ****************************************************************************************

    # 5. Áp dụng bộ lọc IQR để loại bỏ nhiễu cực đoan (Outliers thống kê)
    q1 = np.percentile(road_z, 25)
    q3 = np.percentile(road_z, 75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Lọc lấy các điểm "sạch" cuối cùng
    final_z = road_z[(road_z >= lower_bound) & (road_z <= upper_bound)]

    # 6. Tính toán các giá trị yêu cầu
    z_min = np.min(final_z)
    z_max = np.max(final_z)
    z_mean = np.mean(final_z)
    z_std = np.std(final_z)

    thickness = z_max - z_min

    print(f"--- KẾT QUẢ ỔN ĐỊNH (Random State: 42) ---")
    print(f"Z Min : {z_min:.4f} m")
    print(f"Z Max : {z_max:.4f} m")
    print(f"Z Mean: {z_mean:.4f} m")
    print(f"Dải độ cao (Thickness): {thickness:.4f} m")
    print(f"------------------------------------------")

    return z_min, z_max, z_mean, z_std

# get_stable_road_metrics("/home/thanhpt/Project/data/hmobis_boundary_height_create_output/2025-10-24-09-35-04/pcd_color_4_side_not_top/20251024_093504_PCD_merged_0011.pcd")
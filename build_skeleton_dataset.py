import os
import csv
import cv2
from tqdm import tqdm
from yoloDeepSort.yolo_deepsort_object_tracker import YOLODeepSORTDetector
from skeleton_detector import SkeletonDetector

# ========== 初始化模型 ==========
detector_config = {
    "device": "cuda:0",
    "img_size": 640,
    "conf_thres": 0.25,
    "iou_thres": 0.45,
    "trailslen": 0,
    "source": "unused",
    "weights": "yoloDeepSort/weights/yolov7x.pt",
    "names": "yoloDeepSort/data/coco.names"
}
yolo_detector = YOLODeepSORTDetector(detector_config)
skeleton_detector = SkeletonDetector()

# ========== 数据集路径配置 ==========
DATASET_ROOT = "bone"  # 结构为 bone/stand/*.jpg, bone/sit/*.jpg
OUTPUT_CSV = "cat_pose_dataset.csv"

# 获取标签子文件夹
labels = sorted([d for d in os.listdir(DATASET_ROOT) if os.path.isdir(os.path.join(DATASET_ROOT, d))])

# ========== 写入 CSV ==========
with open(OUTPUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['image_path', 'label', 'keypoints'])  # 表头

    for label in labels:
        folder = os.path.join(DATASET_ROOT, label)
        for fname in tqdm(os.listdir(folder), desc=f"📂 Processing '{label}'"):
            img_path = os.path.join(folder, fname)
            if not img_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️ 跳过无效图像: {img_path}")
                continue

            # === 检测猫 ===
            result = yolo_detector.update_frame(img)
            bboxes = [d['box'] for d in result['detections'] if d['label'] == 'cat']
            if len(bboxes) == 0:
                print(f"❌ 未检测到猫: {img_path}")
                continue

            # === 提取骨架 ===
            keypoints_list = skeleton_detector.detect_keypoints(img, bboxes)
            if not keypoints_list:
                print(f"❌ 没有返回骨架: {img_path}")
                continue

            kps = keypoints_list[0].get('keypoints')
            if kps is None or len(kps) == 0:
                print(f"❌ 骨架为空: {img_path}")
                continue

            try:
                flat_kps = [int(float(x)) for kp in kps for x in kp]  # 转为一维整数列表
                writer.writerow([img_path, label, flat_kps])
            except Exception as e:
                print(f"🚫 写入失败: {img_path} 错误: {e}")
                continue

print(f"\n✅ 数据集构建完成，共处理标签类别: {labels}")

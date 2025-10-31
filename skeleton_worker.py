# skeleton_worker.py
import cv2
import numpy as np
from multiprocessing import Queue
from skeleton_detector import SkeletonDetector  # 你自己封装的类

def skeleton_worker(q_in, q_out):
    detector = SkeletonDetector()
    print("✅ SkeletonDetector 初始化完成，使用模型")

    while True:
        item = q_in.get()
        if item is None:
            break  # 收到结束信号

        frame, bboxes = item
        keypoints = detector.detect_keypoints(frame, bboxes)
        q_out.put(keypoints)

import cv2
import threading
import time
from multiprocessing import Process, Queue, freeze_support
from yoloDeepSort.yolo_deepsort_object_tracker import YOLODeepSORTDetector
from skeleton_worker import skeleton_worker
from catMeow.realTimeSoundDetector import RealTimeSoundEmotionDetector
from cat_posture_detector import CatPostureClassifier
from ensemble_detector import CatPostureEnsembleClassifier
import numpy as np

def main():
    # ========== 配置参数 ==========
    VIDEO_SOURCE = 0
    CLASS_NAMES_PATH = "yoloDeepSort/data/coco.names"
    YOLO_WEIGHTS_PATH = "yoloDeepSort/weights/yolov7x.pt"

    detector_config = {
        "device": "cuda:0",
        "img_size": 640,
        "conf_thres": 0.10,
        "iou_thres": 0.40,
        "trailslen": 64,
        "source": "unused_placeholder",
        "weights": YOLO_WEIGHTS_PATH,
        "names": CLASS_NAMES_PATH
    }

    yolo_tracker = YOLODeepSORTDetector(detector_config)
    sound_emotion_detector = RealTimeSoundEmotionDetector()
    posture_classifier = CatPostureEnsembleClassifier()

    # ========== 情绪识别线程 ==========
    cat_emotion = "not_cat"
    emotion_lock = threading.Lock()

    def sound_loop():
        nonlocal cat_emotion
        while True:
            result = sound_emotion_detector.listen_and_predict(duration=2)
            with emotion_lock:
                cat_emotion = result['class_name']
            print(f"[🎤] 猫咪情绪识别：{cat_emotion}")
            time.sleep(0.1)

    sound_thread = threading.Thread(target=sound_loop, daemon=True)
    sound_thread.start()

    # ========== 启动骨架子进程 ==========
    q_in = Queue(maxsize=1)
    q_out = Queue(maxsize=1)
    skeleton_proc = Process(target=skeleton_worker, args=(q_in, q_out))
    skeleton_proc.start()

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    frame_id = 0
    last_keypoints_results = []
    track_colors = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        result = yolo_tracker.update_frame(frame)
        detections = result['detections']
        cat_bboxes = [d['box'] for d in detections if d['label'] == 'cat']

        if frame_id % 5 == 0 and q_in.empty():
            q_in.put((frame.copy(), cat_bboxes))

        if not q_out.empty():
            last_keypoints_results = q_out.get()

        with emotion_lock:
            current_emotion = cat_emotion

        cat_kp_index = 0
        for det in detections:
            bbox = det['box']
            track_id = det['track_id']
            class_name = det['label']
            trail = det.get('trail', [])

            # 固定每只猫的颜色
            if class_name == 'cat':
                if track_id not in track_colors:
                    np.random.seed(track_id)
                    track_colors[track_id] = tuple(np.random.randint(100, 256, size=3).tolist())
                base_color = track_colors[track_id]
            else:
                base_color = (128, 128, 128)

            label = f"ID:{track_id} {class_name}"
            if class_name == 'cat' and current_emotion != 'not_cat':
                label += f" | {current_emotion}"

            # 猫体态识别
            if class_name == 'cat' and cat_kp_index < len(last_keypoints_results):
                kp_dict = last_keypoints_results[cat_kp_index]
                posture = posture_classifier.predict([kp_dict])[0]
                label += f" | {posture}"

                # 提取关键点坐标
                keypoints = kp_dict['keypoints']

                limb_indices = [4, 16]

                # 只画出前肢和后肢关键点
                for i in limb_indices:
                    x, y = keypoints[i]
                    cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 0), -1)  # 蓝色圆点

                cat_kp_index += 1

            # 画框和标签
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), base_color, 2)
            cv2.putText(frame, label, (bbox[0], bbox[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, base_color, 2)

            # 画猫轨迹（颜色同框，深→浅，半径大→小）
            if class_name == 'cat' and trail:
                trail_len = len(trail)
                for i in range(1, trail_len):
                    pt1, pt2 = trail[i - 1], trail[i]
                    if pt1 is None or pt2 is None:
                        continue

                    alpha = 1.0 - (i / trail_len)  # 越旧越浅
                    radius = int(6 * alpha + 1)    # 越旧越小
                    faded_color = tuple([int(c * alpha) for c in base_color])  # 同色系深浅变化

                    cv2.line(frame, pt1, pt2, faded_color, thickness=2)
                    cv2.circle(frame, pt2, radius, faded_color, -1)

        cv2.imshow("CatBot MultiModule", frame)
        # 保存当前帧图像
        cv2.imwrite(f"output_frames/frame_{frame_id:05d}.jpg", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    q_in.put(None)
    skeleton_proc.join()

if __name__ == "__main__":
    freeze_support()
    main()

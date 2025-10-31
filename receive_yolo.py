import paho.mqtt.client as mqtt
import numpy as np
import json
import cv2
import torch

from pathlib import Path

# 引入你前面写的 YOLOv7Detector 类
from my_yolov7_detector import YOLOv7Detector


# 初始化全局模型
detector = None


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to MQTT broker successfully.")
        client.subscribe("Group14/IMAGE/classify")
    else:
        print(f"Failed to connect, return code {rc}")


def classify_cat(filename, img_bgr):
    """
    用YOLOv7检测猫
    """
    print("Running YOLOv7 detection...")
    results = detector.detect_image(img_bgr)
    print("Detection done.")
    # 构造返回结果
    response = {
        "filename": filename,
        "detections": []
    }
    for det in results:
        response["detections"].append({
            "label": det["label"],
            "confidence": det["confidence"],
            "box": det["box"]
        })
    return response


def on_message(client, userdata, msg):
    print("Received message...")
    recv_dict = json.loads(msg.payload)
    image_data = np.array(recv_dict['data'], dtype=np.uint8)

    # 如果是扁平的数组，需要reshape
    if len(image_data.shape) == 1:
        image_data = np.array(recv_dict['data'], dtype=np.uint8)
        height, width = recv_dict['shape']
        image_data = image_data.reshape((height, width, 3))


    # 如果数据已经是 BGR ndarray，直接用
    result = classify_cat(recv_dict['filename'], image_data)

    print("Sending results...")
    client.publish("Group14/IMAGE/predict", json.dumps(result))


def setup(hostname):
    print("Connecting to MQTT broker...")
    client = mqtt.Client()
    client.username_pw_set("jch", "jch13195308022")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(hostname)
    print("Done connecting to MQTT broker.")
    client.loop_start()
    return client


def main():
    global detector
    print("Loading YOLOv7 model...")
    detector = YOLOv7Detector(
        weights_path="/home/jch/nus/baseline/yolov7/weights/cat_aug.pt",
        device="cuda",
        img_size=640,
        conf_thres=0.25,
        iou_thres=0.45
    )
    print("Model loaded successfully.")

    setup("127.0.0.1")

    while True:
        pass


if __name__ == "__main__":
    print("Starting MQTT client...")
    main()

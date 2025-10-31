import paho.mqtt.client as mqtt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import json
import os
import time
import matplotlib.pyplot as plt
from queue import Queue
from rich.console import Console
import cv2
import pyfiglet

console = Console()

# 全局
display_queue = Queue()


WATCH_FOLDER = "/mnt/c/users/markus/Downloads"#/mnt/c/users/markus/Downloads/
OUTPUT_FOLDER = "./annotated/"

PROCESSED_FILES = set()
WAITING_FOR_RESPONSE = False
CURRENT_FILE = None

# 不保存fig, ax，全局只用一个窗口名字
WINDOW_TITLE = "YOLO Detection Viewer"

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to MQTT broker successfully.")
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    global WAITING_FOR_RESPONSE, CURRENT_FILE

    print("Received prediction response:")
    resp = json.loads(msg.payload)
    print(json.dumps(resp, indent=2))

    if CURRENT_FILE is None:
        print("No current file to annotate.")
        WAITING_FOR_RESPONSE = False
        return

    # Load image
    img = Image.open(CURRENT_FILE).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Font
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size=20)
    except:
        font = ImageFont.load_default()

    # Sort detections by confidence
    detections = sorted(resp.get("detections", []), key=lambda d: d.get("confidence",0), reverse=True)

    # Draw detections
    for det in detections:
        label = det.get("label", "Unknown")
        confidence = det.get("confidence", 0)
        box = det.get("box", [0,0,0,0])

        x1,y1,x2,y2 = box
        draw.rectangle([x1,y1,x2,y2], outline="red", width=3)
        text = f"{label} ({confidence:.2f})"
        text_bbox = draw.textbbox((x1,y1), text, font=font)
        text_width = text_bbox[2]-text_bbox[0]
        text_height = text_bbox[3]-text_bbox[1]
        draw.rectangle([x1,y1 - text_height,x1 + text_width,y1], fill="red")
        draw.text((x1,y1 - text_height), text, fill="white", font=font)

    # Save annotated image
    OUTPUT_FOLDER = "/mnt/c/users/markus/Downloads/annotated/"
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    basename = os.path.basename(CURRENT_FILE)
    name, ext = os.path.splitext(basename)
    annotated_path = os.path.join(OUTPUT_FOLDER, f"{name}_annotated{ext}")
    img.save(annotated_path)
    print(f"Annotated image saved as: {annotated_path}")

    # 排好置信度
    detections = sorted(resp.get("detections", []), key=lambda d: d.get("confidence",0), reverse=True)

    # 输出最有可能类别
    if detections:
        top_label = detections[0].get("label", "Unknown")
        ascii_art = pyfiglet.figlet_format(top_label)
        console.print(ascii_art, style="bold cyan")

    # Convert to numpy for display
    img_np = np.asarray(img)
    display_queue.put(img_np)

    WAITING_FOR_RESPONSE = False
    CURRENT_FILE = None


def setup(hostname):
    client = mqtt.Client()
    client.username_pw_set("jch", "jch13195308022")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(hostname)
    client.subscribe("Group14/IMAGE/predict")  # Subscribe to prediction results
    client.loop_start()
    return client

def load_image(filename):
    img = Image.open(filename).convert("RGB")
    width, height = img.size
    img_array = np.array(img).astype(np.uint8)
    return img_array, (height, width)

def send_image(client, image_path):
    img_array, (height, width) = load_image(image_path)
    img_list = img_array.tolist()
    send_dict = {
        "filename": os.path.basename(image_path),
        "data": img_list,
        "shape": [height, width]
    }
    client.publish("Group14/IMAGE/classify", json.dumps(send_dict))
    print(f"Sent image {image_path} ({height}x{width})")

def display_loop():
    window_name = "YOLO Detection Viewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # 可以调节大小
    cv2.resizeWindow(window_name, 600, 400)         # 设置窗口大小为 800x600 像素

    while True:
        if not display_queue.empty():
            img_np = display_queue.get()

            # 如果Pillow生成的是RGB，需转BGR
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            cv2.imshow(window_name, img_bgr)

            # waitKey必须有，否则窗口不刷新
            key = cv2.waitKey(1)
            if key == 27:  # ESC键关闭
                cv2.destroyWindow(window_name)

        else:
            # 即使没有新图，也要调用waitKey以响应关闭事件
            cv2.waitKey(1)

def main():
    global WAITING_FOR_RESPONSE, CURRENT_FILE

    client = setup("127.0.0.1")
    print("Monitoring folder for new images...")

    import threading
    display_thread = threading.Thread(target=display_loop, daemon=True)
    display_thread.start()


    while True:
        # 如果还在等待回复，不再发送
        if WAITING_FOR_RESPONSE:
            time.sleep(1)
            continue

        files = sorted([
            os.path.join(WATCH_FOLDER, f)
            for f in os.listdir(WATCH_FOLDER)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        # 找到下一个未处理文件
        next_file = None
        for f in files:
            if f not in PROCESSED_FILES:
                next_file = f
                break

        if next_file:
            try:
                send_image(client, next_file)
                PROCESSED_FILES.add(next_file)
                CURRENT_FILE = next_file
                WAITING_FOR_RESPONSE = True
            except Exception as e:
                print(f"Error processing {next_file}: {e}")

        time.sleep(1)

if __name__ == "__main__":
    main()
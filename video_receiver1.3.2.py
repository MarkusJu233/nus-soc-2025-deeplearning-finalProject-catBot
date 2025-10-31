# video_receiver1.2_optimized.py
import cv2
import socket
import numpy as np
import time
from threading import Thread, Lock
from queue import Queue
from my_yolov7_detector import YOLOv7Detector  # 假设的检测库

# 优化参数
UDP_PORT = 5005
CONTROL_PORT = 5006
RASPBERRY_IP = "192.168.121.221"
MAX_QUEUE_SIZE = 3
DETECT_INTERVAL = 3
MODEL_TYPE = 'yoloDeepSort/weights/yolov7'
MAX_PACKET_SIZE = 65000  # 与发送端保持一致

# 提高视频分辨率设置
TARGET_WIDTH = 800   # 提高分辨率宽度
TARGET_HEIGHT = 600  # 提高分辨率高度

# 初始化检测器
detector = YOLOv7Detector(weights_path=f'{MODEL_TYPE}.pt', device='cuda')
last_detections = []

# 创建处理队列和线程
frame_queue = Queue(maxsize=MAX_QUEUE_SIZE)
process_lock = Lock()

# 帧重组缓冲区
frame_buffers = {}
frame_timestamps = {}

def detection_worker():
    """后台检测线程"""
    global last_detections
    while True:
        frame_data = frame_queue.get()
        if frame_data is None:
            break
            
        try:
            img_np = np.frombuffer(frame_data, dtype=np.uint8)
            frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            
            if frame is not None:
                # 提高分辨率处理
                resized_frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))
                
                with process_lock:
                    last_detections = detector.detect_image(resized_frame)
        except Exception as e:
            print(f"Detection error: {e}")
        finally:
            frame_queue.task_done()

# 启动检测线程
detect_thread = Thread(target=detection_worker, daemon=True)
detect_thread.start()

# 创建控制socket
control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# 视频接收socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(0.05)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)  # 提高缓冲区大小
sock.bind(("0.0.0.0", UDP_PORT))

print(f"Listening on UDP port {UDP_PORT} (Press Q to exit)...")
print(f"Control commands will be sent to {RASPBERRY_IP}:{CONTROL_PORT}")

# 发送控制指令的函数
def send_control_command(cmd):
    """向树莓派发送控制指令"""
    try:
        control_sock.sendto(cmd.encode('utf-8'), (RASPBERRY_IP, CONTROL_PORT))
        print(f"Sent control command: {cmd}")
    except Exception as e:
        print(f"Error sending command: {e}")

# 性能计数器
frame_count = 0
display_count = 0
start_time = time.time()
last_frame_time = time.time()

while True:
    try:
        # 接收视频数据
        data, addr = sock.recvfrom(MAX_PACKET_SIZE + 10)  # 增加包头空间
        
        # 验证包头长度
        if len(data) < 3:
            continue
            
        # 解析包头: 帧ID(1字节) + 总包数(1字节) + 当前包序号(1字节)
        packet_id = data[0]
        total_packets = data[1]
        packet_num = data[2]
        packet_data = data[3:]
        
        # 初始化帧缓冲区
        if packet_id not in frame_buffers:
            frame_buffers[packet_id] = [None] * total_packets
            frame_timestamps[packet_id] = time.time()
        
        # 存储数据包
        frame_buffers[packet_id][packet_num] = packet_data
        
        # 检查是否完整接收一帧
        if all(p is not None for p in frame_buffers[packet_id]):
            # 组合所有数据包
            frame_data = b''.join(frame_buffers[packet_id])
            
            # 清除过期帧缓冲区 (超过500ms)
            current_time = time.time()
            for fid in list(frame_buffers.keys()):
                if current_time - frame_timestamps[fid] > 0.5:
                    del frame_buffers[fid]
                    del frame_timestamps[fid]
            
            # 帧丢弃策略
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except:
                    pass
                    
            frame_queue.put(frame_data)
            frame_count += 1
            
            # 准备显示帧
            img_np = np.frombuffer(frame_data, dtype=np.uint8)
            display_frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            
            if display_frame is None:
                continue
                
            # 提高分辨率处理
            display_frame = cv2.resize(display_frame, (TARGET_WIDTH, TARGET_HEIGHT))
            
            # 隔帧检测+复用结果
            display_count += 1
            if display_count % DETECT_INTERVAL == 0:
                detect_start = time.time()
                while time.time() - detect_start < 0.01 and frame_queue.unfinished_tasks > 0:
                    time.sleep(0.001)
            
            # 绘制检测结果
            frame_height, frame_width = TARGET_HEIGHT, TARGET_WIDTH  # 使用新分辨率尺寸
            with process_lock:
                for det in last_detections:
                    x1, y1, x2, y2 = det['box']
                    label = det['label']
                    conf = det['confidence']
                    
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    text = f"{label} {conf:.2f}"
                    cv2.putText(display_frame, text, (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    cv2.circle(display_frame, (center_x, center_y), 5, (0, 0, 255), -1)
            
            # 绘制参考线和性能信息
            cv2.line(display_frame, (frame_width//2, 0), (frame_width//2, frame_height), (255, 0, 0), 1)
            cv2.line(display_frame, (0, frame_height//2), (frame_width, frame_height//2), (255, 0, 0), 1)
            
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            latency = (time.time() - last_frame_time) * 1000
            last_frame_time = time.time()
            
            cv2.putText(display_frame, f"FPS: {fps:.1f} | Latency: {latency:.1f}ms | Res: {TARGET_WIDTH}x{TARGET_HEIGHT}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow('High-Res Detection', display_frame)
            
            # 性能日志
            if frame_count % 30 == 0:
                qsize = frame_queue.qsize()
                print(f"Recv: {frame_count} frames | FPS: {fps:.1f} | Queue: {qsize}/{MAX_QUEUE_SIZE} | Latency: {latency:.1f}ms | Res: {TARGET_WIDTH}x{TARGET_HEIGHT}")
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key != 255:  # 有按键按下
            key_char = chr(key).lower()
            valid_commands = ['w', 's', 'a', 'd', 'q', 'e', 'z', 'c', 'f', 
                             'j', 'l', 'i', 'k', 'h', '1', '2', '3', '4', '5', 'n', 'm', '0', '9', '8']
            
            if key_char in valid_commands:
                send_control_command(key_char)
            elif key_char == 'q':  # 退出
                break
                
    except socket.timeout:
        pass
    except Exception as e:
        print(f"Error: {e}")

# 清理资源
frame_queue.put(None)
detect_thread.join()
sock.close()
control_sock.close()
cv2.destroyAllWindows()
print(f"System shutdown. Total frames processed: {frame_count}")
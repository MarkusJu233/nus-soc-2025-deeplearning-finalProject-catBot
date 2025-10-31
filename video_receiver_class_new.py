# video_receiver_class.py (修复版)
import cv2
import socket
import numpy as np
import time
import threading
from queue import Queue
from multiprocessing import Process, Queue, freeze_support
from my_yolov7_detector import YOLOv7Detector
from catMeow.realTimeSoundDetector import RealTimeSoundEmotionDetector
from cat_posture_detector import CatPostureClassifier
from ensemble_detector import CatPostureEnsembleClassifier
from skeleton_detector import SkeletonDetector
import os
from datetime import datetime
from skeleton_worker import skeleton_worker

class VideoReceiver:
    def __init__(self, udp_port=5005, control_port=5006, raspberry_ip="192.168.121.221",
                 max_queue_size=3, detect_interval=3, model_type='yoloDeepSort/weights/yolov7x',
                 target_width=800, target_height=600, show_video=False):
        # 初始化参数
        self.UDP_PORT = udp_port
        self.CONTROL_PORT = control_port
        self.RASPBERRY_IP = raspberry_ip
        self.MAX_QUEUE_SIZE = max_queue_size
        self.DETECT_INTERVAL = detect_interval
        self.TARGET_WIDTH = target_width
        self.TARGET_HEIGHT = target_height
        self.show_video = show_video
        
        # 状态变量
        self.frame_count = 0
        self.display_count = 0
        self.start_time = time.time()
        self.last_frame_time = time.time()
        self.running = True
        
        # 共享数据
        self.last_detections = []
        self.latest_frame = None
        self.last_frame = None
        self.performance_info = {}
        self.render_lock = threading.Lock()
        self.display_ready = threading.Event()  # 控制何时可以渲染
        # ========== 配置参数 ==========
        self.VIDEO_SOURCE = 0
        self.YOLO_WEIGHTS_PATH = "yoloDeepSort/weights/yolov7x.pt"

        # ========== 识别线程 ==========
        self.cat_emotion = "not_cat"
        self.last_keypoints_results = []
        self.frame_id = 0
        
        # 超声波距离数据
        self.front_distance = None
        self.distance_lock = threading.Lock()
        
        # 初始化检测器
        self.detector = YOLOv7Detector(weights_path=f'{model_type}.pt', device='cuda')
        self.posture_classifier = CatPostureEnsembleClassifier()
        self.sound_emotion_detector = RealTimeSoundEmotionDetector()
        self.skeleton_detector = SkeletonDetector()
        # 线程同步
        self.data_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.emotion_lock = threading.Lock()
        self.last_keypoints_results_lock = threading.Lock()
        # 创建处理队列
        self.frame_queue = Queue(maxsize=self.MAX_QUEUE_SIZE)
        
        # 帧重组缓冲区
        self.frame_buffers = {}
        self.frame_timestamps = {}
        self.MAX_PACKET_SIZE = 65000  # 与发送端保持一致
        
        # 网络设置
        self.control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        # 创建主socket
        self.video_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.video_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        self.video_sock.bind(("0.0.0.0", self.UDP_PORT))
        self.video_sock.settimeout(0.05)
        
        # 启动线程
        # ========== 启动检测（start)子进程 ==========
        self.detect_thread = threading.Thread(target=self._detection_worker, daemon=True)
        self.detect_thread.start()
        # ========== 启动接收子进程 ==========
        self.receive_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.receive_thread.start()
        # ========== 启动声音子进程 ==========
        #self.sound_thread = threading.Thread(target=self.sound_loop, daemon=True)
        #self.sound_thread.start()
        # ========== 启动骨架子进程 ==========
        #self.q_in = Queue(maxsize=1)
        #self.q_out = Queue(maxsize=1)
        #self.skeleton_proc = Process(target=skeleton_worker, args=(self.q_in, self.q_out))
        #self.skeleton_proc.start()

        # ========== 启动绘画子进程 ==========
        threading.Thread(target=self._render_worker, daemon=True).start()
        
        print(f"VideoReceiver initialized on UDP port {self.UDP_PORT}")

    def _render_worker(self):
        while self.running:
            self.display_ready.wait()  # 等待检测线程发信号
            with self.render_lock:
                frame = self.last_frame.copy() if self.last_frame is not None else None
                detections = list(self.last_detections)
            self.display_ready.clear()

            if frame is None:
                continue

            frame_height, frame_width = self.TARGET_HEIGHT, self.TARGET_WIDTH
            cat_dets = [d for d in detections if d['label'] == 'cat']
            cat_bboxes = [d['box'] for d in cat_dets]

            # 每 5 帧送入骨架识别线程
            #if self.frame_id % 5 == 0 and self.q_in.empty():
                #self.q_in.put((frame.copy(), cat_bboxes))

            # 从骨架识别结果队列中获取结果
            #if not self.q_out.empty():
                #with self.last_keypoints_results_lock:
                    #self.last_keypoints_results = self.q_out.get()

            # 获取情绪状态
            with self.emotion_lock:
                current_emotion = self.cat_emotion

            # ============ 多猫体态识别处理 BEGIN ============
            posture_results = []
            #if self.last_keypoints_results:
                #try:
                    #posture_results = self.posture_classifier.predict(self.last_keypoints_results)
                #except Exception as e:
                    #print(f"[ERROR] Posture prediction failed: {e}")
                    #posture_results = ["unknown"] * len(self.last_keypoints_results)
            # ============ 多猫体态识别处理 END ============

            cat_index = 0
            for det in detections:
                bbox = det['box']
                class_name = det['label']
                confidence = det.get('confidence', None)

                color = (0, 255, 0) if class_name == 'cat' else (128, 128, 128)
                label = f"{class_name}"
                if confidence is not None:
                    label += f" ({confidence:.2f})"
                if class_name == 'cat' and current_emotion != 'not_cat':
                    label += f" | {current_emotion}"

                # 多猫姿态识别显示
                if class_name == 'cat' and cat_index < len(self.last_keypoints_results):
                    keypoints = self.last_keypoints_results[cat_index]['keypoints']
                    posture = posture_results[cat_index] if cat_index < len(posture_results) else "unknown"
                    label += f" | {posture}"

                    for x, y in keypoints:
                        cv2.circle(frame, (int(x), int(y)), 3, (255, 0, 0), -1)

                    cat_index += 1

                # 绘制框和标签
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 辅助线与系统信息显示
            cv2.line(frame, (frame_width // 2, 0), (frame_width // 2, frame_height), (255, 0, 0), 1)
            cv2.line(frame, (0, frame_height // 2), (frame_width, frame_height // 2), (255, 0, 0), 1)

            with self.distance_lock:
                dist_text = f"Front Distance: {self.front_distance:.1f}cm" if self.front_distance is not None else "Distance: N/A"

            cv2.putText(frame, dist_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame,
                        f"FPS: {self.performance_info['fps']:.1f} | Latency: {self.performance_info['latency']:.1f}ms | Res: {self.TARGET_WIDTH}x{self.TARGET_HEIGHT}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("CatBot View", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

    def sound_loop(self):
        while True:
            result = self.sound_emotion_detector.listen_and_predict(duration=2)
            with self.emotion_lock:
                self.cat_emotion = result['class_name']
            print(f"[🎤] 猫咪情绪识别：{self.cat_emotion}")
            time.sleep(0.1)

    def get_latest_cat_status(self):
        with self.frame_lock:
            frame = self.last_frame.copy() if self.latest_frame is not None else None

        if frame is None:
            return None

        with self.data_lock:
            detections = self.last_detections.copy()

        cat_bboxes = [d['box'] for d in detections if d['label'] == 'cat']

        # 获取姿势
        keypoints_list = self.skeleton_detector.detect_keypoints(frame, cat_bboxes)
        postures = self.posture_classifier.predict(keypoints_list)

        with self.emotion_lock:
            emotion = self.cat_emotion

        return {
            'postures': postures,
            'emotion': emotion,
            'boxes': cat_bboxes
        }

    def show_latest_cat_pose_frame(self, save_dir="debug_output"):
        os.makedirs(save_dir, exist_ok=True)

        with self.frame_lock:
            frame = self.latest_frame.copy() if self.latest_frame is not None else None

        if frame is None:
            print("⚠️ 当前没有帧可供显示。")
            return

        with self.data_lock:
            detections = self.last_detections.copy()

        cat_bboxes = [d['box'] for d in detections if d['label'] == 'cat']
        keypoints_list = self.skeleton_detector.detect_keypoints(frame, cat_bboxes)
        #print(keypoints_list)
        postures = self.posture_classifier.predict(keypoints_list)

        for i, bbox in enumerate(cat_bboxes):
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if i < len(keypoints_list):
                kps = keypoints_list[i]['keypoints']
                for x, y in kps:
                    cv2.circle(frame, (int(x), int(y)), 3, (255, 0, 0), -1)

            posture = postures[i] if i < len(postures) else "unknown"
            label = f"{posture}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)

        # 构建文件名并保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(save_dir, f"cat_pose_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print(f"✅ 骨架姿势图已保存至：{filename}")

    def _detection_worker(self):
        """后台检测线程"""
        while self.running:
            frame_data = self.frame_queue.get()
            if frame_data is None:
                break
                
            try:
                img_np = np.frombuffer(frame_data, dtype=np.uint8)
                frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    self.frame_id += 1
                    # 提高分辨率处理
                    resized_frame = cv2.resize(frame, (self.TARGET_WIDTH, self.TARGET_HEIGHT))
                    
                    # 执行检测并更新结果
                    detections = self.detector.detect_image(resized_frame)
                    with self.data_lock:
                        self.last_detections = detections
                        self.last_frame = frame.copy()
                    self.display_ready.set()  # 通知绘图线程有帧可以渲染了
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255:  # 有按键按下
                        self._handle_key_input(key)
            except Exception as e:
                print(f"Detection error: {e}")
            #finally:
                #self.frame_queue.task_done()

    def _receive_loop(self):
        """接收线程主循环"""
        while self.running:
            try:
                # 接收数据
                data, addr = self.video_sock.recvfrom(self.MAX_PACKET_SIZE + 10)
                
                # 检查是否为距离数据包
                if data.startswith(b'DIST,'):
                    try:
                        # 解析距离数据
                        dist_str = data[5:].decode().strip()  # 去掉前缀后解析
                        dist_value = float(dist_str)
                        
                        # 更新距离值
                        with self.distance_lock:
                            self.front_distance = dist_value
                    except Exception as e:
                        print(f"Distance parse error: {e}")
                    continue  # 跳过视频处理流程
                    
                # 验证包头长度
                if len(data) < 3:
                    continue
                    
                # 解析包头: 帧ID(1字节) + 总包数(1字节) + 当前包序号(1字节)
                packet_id = data[0]
                total_packets = data[1]
                packet_num = data[2]
                packet_data = data[3:]
                
                # 初始化帧缓冲区
                if packet_id not in self.frame_buffers:
                    self.frame_buffers[packet_id] = [None] * total_packets
                    self.frame_timestamps[packet_id] = time.time()
                
                # 存储数据包
                self.frame_buffers[packet_id][packet_num] = packet_data
                
                # 检查是否完整接收一帧
                if all(p is not None for p in self.frame_buffers[packet_id]):
                    # 组合所有数据包
                    frame_data = b''.join(self.frame_buffers[packet_id])
                    
                    # 清除过期帧缓冲区 (超过500ms)
                    current_time = time.time()
                    for fid in list(self.frame_buffers.keys()):
                        if current_time - self.frame_timestamps[fid] > 0.5:
                            del self.frame_buffers[fid]
                            del self.frame_timestamps[fid]
                    
                    # 帧丢弃策略
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except:
                            pass
                            
                    self.frame_queue.put(frame_data)
                    
                    # 准备显示帧
                    img_np = np.frombuffer(frame_data, dtype=np.uint8)
                    display_frame = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
                    
                    if display_frame is None:
                        continue
                        
                    # 提高分辨率处理
                    display_frame = cv2.resize(display_frame, (self.TARGET_WIDTH, self.TARGET_HEIGHT))
                    
                    # 更新最新帧（加锁保护）
                    with self.frame_lock:
                        self.latest_frame = display_frame.copy()
                    
                    # 计算性能指标
                    self.display_count += 1
                    elapsed = time.time() - self.start_time
                    fps = self.frame_count / elapsed
                    latency = (time.time() - self.last_frame_time) * 1000
                    self.last_frame_time = time.time()
                    
                    # 更新性能信息
                    self.performance_info = {
                        'fps': fps,
                        'latency': latency,
                        'frame_count': self.frame_count,
                        'queue_size': self.frame_queue.qsize(),
                        'resolution': (self.TARGET_WIDTH, self.TARGET_HEIGHT)
                    }
                    
                    # 性能日志
                    if self.frame_count % 30 == 0:
                        qsize = self.frame_queue.qsize()
                        # print(f"Recv: {self.frame_count} frames | FPS: {fps:.1f} | Queue: {qsize}/{self.MAX_QUEUE_SIZE} | Latency: {latency:.1f}ms")
                
            except socket.timeout:
                pass
            except Exception as e:
                print(f"Video receive error: {e}")

    def _handle_key_input(self, key):
        """处理键盘输入"""
        key_char = chr(key).lower()
        valid_commands = ['w', 's', 'a', 'd', 'q', 'e', 'z', 'c', 'f', 
                         'j', 'l', 'i', 'k', 'h', '1', '2', '3', '4', '5', 'n', 'm']
        
        if key_char in valid_commands:
            self.send_control_command(key_char)
        elif key_char == 'q':  # 退出
            self.stop()

    def get_latest_data(self):
        """获取最新的物体检测数据和性能信息"""
        with self.data_lock:
            detections = self.last_detections.copy()

        with self.frame_lock:
            frame = self.latest_frame.copy() if self.latest_frame is not None else None

        with self.distance_lock:
            front_distance = self.front_distance

        with self.emotion_lock:
            emotion = self.cat_emotion

        return {
            'detections': detections,
            'emotion' : emotion,
            'performance': self.performance_info.copy(),
            'frame': frame,
            'front_distance': front_distance
        }

    def get_ultrasonic_distance(self):
        """获取超声波测量的距离（厘米）"""
        with self.distance_lock:
            return self.front_distance

    def send_control_command(self, cmd):
        """向树莓派发送控制指令"""
        try:
            self.control_sock.sendto(cmd.encode('utf-8'), (self.RASPBERRY_IP, self.CONTROL_PORT))
        except Exception as e:
            print(f"Error sending command: {e}")

    def stop(self):
        """停止视频接收和处理"""
        self.running = False
        self.frame_queue.put(None)
        
        # 等待线程结束
        self.detect_thread.join(timeout=1.0)
        self.receive_thread.join(timeout=1.0)
        
        # 关闭资源
        self.video_sock.close()
        self.control_sock.close()
        if self.show_video:
            cv2.destroyAllWindows()
        
        print(f"System shutdown. Total frames processed: {self.frame_count}")
# video_receiver_class.py (修复版)
import cv2
import socket
import numpy as np
import time
import threading
from queue import Queue
from my_yolov7_detector import YOLOv7Detector  # 假设的检测库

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
        self.performance_info = {}
        
        # 超声波距离数据
        self.front_distance = None
        self.distance_lock = threading.Lock()
        
        # 初始化检测器
        self.detector = YOLOv7Detector(weights_path=f'{model_type}.pt', device='cuda')
        
        # 线程同步
        self.data_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        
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
        self.detect_thread = threading.Thread(target=self._detection_worker, daemon=True)
        self.receive_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.detect_thread.start()
        self.receive_thread.start()
        
        print(f"VideoReceiver initialized on UDP port {self.UDP_PORT}")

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
                    # 提高分辨率处理
                    resized_frame = cv2.resize(frame, (self.TARGET_WIDTH, self.TARGET_HEIGHT))
                    
                    # 执行检测并更新结果
                    detections = self.detector.detect_image(resized_frame)
                    with self.data_lock:
                        self.last_detections = detections
            except Exception as e:
                print(f"Detection error: {e}")
            finally:
                self.frame_queue.task_done()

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
                    self.frame_count += 1
                    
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
                    
                    # 显示视频（如果启用）
                    if self.show_video:
                        self._display_frame(display_frame)
                    
                    # 性能日志
                    if self.frame_count % 30 == 0:
                        qsize = self.frame_queue.qsize()
                        # print(f"Recv: {self.frame_count} frames | FPS: {fps:.1f} | Queue: {qsize}/{self.MAX_QUEUE_SIZE} | Latency: {latency:.1f}ms")
                
            except socket.timeout:
                pass
            except Exception as e:
                print(f"Video receive error: {e}")

    def _display_frame(self, frame):
        """绘制并显示帧"""
        # 绘制检测结果
        frame_height, frame_width = self.TARGET_HEIGHT, self.TARGET_WIDTH
        with self.data_lock:
            detections = self.last_detections
        
        for det in detections:
            x1, y1, x2, y2 = det['box']
            label = det['label']
            conf = det['confidence']
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{label} {conf:.2f}"
            cv2.putText(frame, text, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
        
        # 绘制参考线和性能信息
        cv2.line(frame, (frame_width//2, 0), (frame_width//2, frame_height), (255, 0, 0), 1)
        cv2.line(frame, (0, frame_height//2), (frame_width, frame_height//2), (255, 0, 0), 1)
        
        # 显示超声波距离
        with self.distance_lock:
            dist_text = f"Front Distance: {self.front_distance:.1f}cm" if self.front_distance is not None else "Distance: N/A"
        
        cv2.putText(frame, dist_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.putText(frame, f"FPS: {self.performance_info['fps']:.1f} | Latency: {self.performance_info['latency']:.1f}ms | Res: {self.TARGET_WIDTH}x{self.TARGET_HEIGHT}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow('High-Res Detection', frame)
        key = cv2.waitKey(1) & 0xFF
        if key != 255:  # 有按键按下
            self._handle_key_input(key)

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
        
        return {
            'detections': detections,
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
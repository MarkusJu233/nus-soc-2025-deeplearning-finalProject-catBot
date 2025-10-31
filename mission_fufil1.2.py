# mission_fufil.py
from video_receiver_class_new import VideoReceiver
import time
import random
from catMeow.realTimeSoundDetector import RealTimeSoundEmotionDetector
import torchaudio
import os
import sounddevice as sd

turningSpeed = '4'  # 转速度
turningTime = 0.05  # 转时间
detect_threshold = 0.6
wait_for_detect_time = 1  # 等待检测时间
turn = 0


def process_detections(detections, receiver):
    """处理检测结果，当检测到'Sphynx'时输出物品框信息"""
    sphynx_detected = False
    screen_center_x = receiver.TARGET_WIDTH // 2
    screen_center_y = receiver.TARGET_HEIGHT // 2
    for obj in detections:
        label = obj.get('label', 'unknown')
        conf = obj.get('confidence', 0)
        box = obj.get('box', [0, 0, 0, 0])

        # 检查是否为'cat'
        if label == 'bottle' and obj.get('confidence', 0) > 0.25:
            sphynx_detected = True
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            width = x2 - x1
            height = y2 - y1
            catch_bottle_for_cat(receiver, center_x, center_y, width, height, x1, y1, x2, y2, screen_center_x,
                                 screen_center_y)

            return


def process_data(detections, emotion, receiver):
    screen_center_x = receiver.TARGET_WIDTH // 2
    screen_center_y = receiver.TARGET_HEIGHT // 2
    postures = []
    posture = None
    receiver.send_control_command(turningSpeed)
    receiver.send_control_command('h')
    if emotion == 'excited':
        print(f"Detected emotion: {emotion}")
        receiver.send_control_command('detect_exited')
        time.sleep(2.5)
        width, height, center_x, center_y = search_for_item(receiver=receiver, label='cat',
                                                            screen_center_x=screen_center_x,
                                                            screen_center_y=screen_center_y)
        close_to_small_object(label='cat', center_x=center_x, center_y=center_y,
                              width=width, height=height, receiver=receiver, box_shreshold=0.3, charge_time=0.2,
                              init_run_time=0.2, final_run_time=1)
        time.sleep(1)
        while postures == []:
            status = receiver.get_latest_cat_status()
            postures = status.get('postures', [])
            receiver.send_control_command('d')  # 右转
            time.sleep(0.05)
            receiver.send_control_command('a')  # 左转
            time.sleep(0.05)
            receiver.send_control_command('f')  # 停止
            time.sleep(0.5)

        if postures:
            posture = postures[0]
            if posture == "rest" :
                posture = "stand"
        if posture == 'stand':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_stand')  # 检测到猫站立
            time.sleep(2.5)
            receiver.send_control_command('play_with_cat')
            time.sleep(2.5)
            make_a_voice(receiver=receiver, voice_type='exite')
            time.sleep(0.3)
            receiver.send_control_command('d')  # 发出激动的声音
            time.sleep(0.3)  # 等待0.3
            receiver.send_control_command('f')  # 停止
            time.sleep(0.2)  # 等待0.2秒

            for i in range(3):  # 重复3次
                receiver.send_control_command('a')
                time.sleep(0.6)  # 等待0.6
                receiver.send_control_command('f')  # 停止
                time.sleep(0.2)  # 等待0.2秒
                receiver.send_control_command('d')
                time.sleep(0.6)  # 等待0.6
                receiver.send_control_command('f')  # 停止
                time.sleep(0.2)  # 等待0.2秒

            for i in range(4):  # 掉头
                receiver.send_control_command('m')
                time.sleep(0.5)  # 等待0.5秒

            ramdom_walk(receiver)  # 随机行走并发出欢乐叫声



        elif posture == 'seat':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_sit')  # 检测到猫坐下
            time.sleep(2.5)
            receiver.send_control_command('catch_toy_for_cat')
            time.sleep(2.5)

            catch_bottle_for_cat(receiver, screen_center_x, screen_center_y, 0, 0, 0, 0, 0, 0, screen_center_x,
                                 screen_center_y)
        elif posture == 'rest':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_rest')  # 检测到猫休息
            time.sleep(2.5)
            receiver.send_control_command('catch_toy_for_cat')
            time.sleep(2.5)

            catch_bottle_for_cat(receiver, screen_center_x, screen_center_y, 0, 0, 0, 0, 0, 0, screen_center_x,
                                 screen_center_y)


    elif emotion == 'calm':
        print(f"Detected emotion: {emotion}")
        receiver.send_control_command('detect_calm')  # 检测到猫平静
        time.sleep(2.5)

        width, height, center_x, center_y = search_for_item(receiver=receiver, label='cat',
                                                            screen_center_x=screen_center_x,
                                                            screen_center_y=screen_center_y)
        close_to_small_object(label='cat', center_x=center_x, center_y=center_y,
                              width=width, height=height, receiver=receiver, box_shreshold=0.3, charge_time=0.2,
                              init_run_time=0.2, final_run_time=1)
        time.sleep(1)
        while postures == []:
            status = receiver.get_latest_cat_status()
            postures = status.get('postures', [])
            receiver.send_control_command('d')  # 右转
            time.sleep(0.05)
            receiver.send_control_command('a')  # 左转
            time.sleep(0.05)
            receiver.send_control_command('f')  # 停止
            time.sleep(0.5)


        if postures:
            posture = postures[0]

        if posture == 'stand':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_stand')  # 检测到猫站立
            time.sleep(2.5)
            receiver.send_control_command('feed_the_cat')
            time.sleep(2.5)
            give_food_to_cat(receiver)
        elif posture == 'seat':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_sit')  # 检测到猫坐下
            time.sleep(2.5)
            receiver.send_control_command('feed_the_cat')
            time.sleep(2.5)
            give_food_to_cat(receiver)
        elif posture == 'rest':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_rest')  # 检测到猫休息
            time.sleep(2.5)
            receiver.send_control_command('tidy_up_the_toy')
            time.sleep(2.5)
            catch_bottle_to_chair(receiver)  # 收拾玩具

    elif emotion == 'anxious':
        print(f"Detected emotion: {emotion}")
        receiver.send_control_command('detect_anxious')  # 检测到猫焦虑
        time.sleep(2.5)

        width, height, center_x, center_y = search_for_item(receiver=receiver, label='cat',
                                                            screen_center_x=screen_center_x,
                                                            screen_center_y=screen_center_y)
        close_to_small_object(label='cat', center_x=center_x, center_y=center_y,
                              width=width, height=height, receiver=receiver, box_shreshold=0.3, charge_time=0.2,
                              init_run_time=0.2, final_run_time=1)
        time.sleep(1)
        while postures == []:
            status = receiver.get_latest_cat_status()
            postures = status.get('postures', [])
            receiver.send_control_command('d')  # 右转
            time.sleep(0.05)
            receiver.send_control_command('a')  # 左转
            time.sleep(0.05)
            receiver.send_control_command('f')  # 停止
            time.sleep(0.5)


        if postures:
            posture = postures[0]
        if posture == 'stand':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_stand')  # 检测到猫站立
            time.sleep(2.5)
            receiver.send_control_command('keep_cat_calm')
            time.sleep(2.5)
            # 处理焦虑状态下的站立姿势
            make_a_voice(receiver, 'calm')
        elif posture == 'seat':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_sit')  # 检测到猫坐下
            time.sleep(2.5)
            receiver.send_control_command('feed_the_cat')
            time.sleep(2.5)
            give_food_to_cat(receiver)
            # 处理焦虑状态下的坐姿
        elif posture == 'rest':
            print(f"Detected posture: {posture}")
            receiver.send_control_command('detect_rest')  # 检测到猫休息
            time.sleep(2.5)
            receiver.send_control_command('keep_cat_calm')
            time.sleep(2.5)
            # 处理焦虑状态下的休息姿势
            make_a_voice(receiver, 'calm')

    else:
        print(f"Detected emotion: {emotion}")
        time.sleep(0.3)  # 等待0.3秒

    # # 如果没有检测到Sphynx
    # if not sphynx_detected:
    #     print("No Sphynx detected in this frame")


def give_food_to_cat(receiver):
    print('''
        ====================================================================


        开始喂食


        =====================================================================
        ''')
    width, height, center_x, center_y = search_for_item(receiver=receiver, label='cat',
                                                        screen_center_x=receiver.TARGET_WIDTH // 2,
                                                        screen_center_y=receiver.TARGET_HEIGHT // 2)
    close_to_small_object(label='cat', center_x=center_x, center_y=center_y,
                          width=width, height=height, receiver=receiver, box_shreshold=0.3, charge_time=0.2,
                          init_run_time=0.2, final_run_time=1)
    receiver.send_control_command('n')  # 停止
    time.sleep(0.5)  # 等待0.5秒
    receiver.send_control_command('n')  # 停止
    time.sleep(0.5)  # 等待0.5秒
    receiver.send_control_command('z')
    time.sleep(3.0)  # 等待0.5秒
    receiver.send_control_command('c')  # 停止
    time.sleep(0.2)  # 等待0.5秒
    receiver.send_control_command('n')
    time.sleep(0.5)  # 等待0.5秒
    receiver.send_control_command('w')
    time.sleep(0.5)  # 等待0.5秒
    receiver.send_control_command('f')
    time.sleep(0.2)  # 等待0.5秒
    return 1


def catch_bottle_to_chair(receiver):
    print('''
    ====================================================================


    开始把玩具放回原位



    =====================================================================
    ''')
    receiver.send_control_command('catch_toy_for_cat')  # 发出抓取玩具的声音
    receiver.send_control_command('e')  # 张开爪子
    width, height, center_x, center_y = search_for_item(receiver=receiver, label='bottle',
                                                        screen_center_x=receiver.TARGET_WIDTH // 2,
                                                        screen_center_y=receiver.TARGET_HEIGHT // 2)
    close_to_small_object(label='bottle', center_x=center_x, center_y=center_y, width=width, height=height,
                          receiver=receiver
                          , box_shreshold=0.5, charge_time=1, init_run_time=0.2, final_run_time=1)
    time.sleep(0.5)
    print(f"靠近物体完成，执行抓取任务")
    catch_item(receiver=receiver)  # 调用抓取物品函数
    time.sleep(1)
    receiver.send_control_command('h')  # 回正
    time.sleep(1)
    print(f"抓取任务完成，进行搜索任务")
    search_for_item(receiver=receiver, label='chair', screen_center_x=receiver.TARGET_WIDTH // 2,
                    screen_center_y=receiver.TARGET_HEIGHT // 2)
    time.sleep(0.5)
    close_to_small_object(label='chair', center_x=center_x, center_y=center_y,
                          width=width, height=height, receiver=receiver, box_shreshold=0.8, charge_time=1,
                          init_run_time=0.2, final_run_time=1)
    time.sleep(1)
    print(f"转移任务完成，释放物品")
    release_item(receiver=receiver)  # 调用释放物品函数
    time.sleep(1)
    receiver.send_control_command('s')
    time.sleep(0.5)  # 等待0.5秒
    receiver.send_control_command('f')
    receiver.send_control_command('h')
    receiver.send_control_command('m')  # 调整速度
    receiver.send_control_command('m')

    print(f"释放物品完成，任务结束")

    print(f"转移任务完成")
    return 1


def make_a_voice(receiver, voice_type):
    print('''
        ====================================================================


        开始发出叫声



        =====================================================================
        ''')
    width, height, center_x, center_y = search_for_item(receiver=receiver, label='cat',
                                                        screen_center_x=receiver.TARGET_WIDTH // 2,
                                                        screen_center_y=receiver.TARGET_HEIGHT // 2)
    close_to_small_object(label='cat', center_x=center_x, center_y=center_y,
                          width=width, height=height, receiver=receiver, box_shreshold=0.3, charge_time=0.2,
                          init_run_time=0.2, final_run_time=1)

    for j in range(3):  # 重复3次
        for i in range(3):  # 重复3次
            if voice_type == 'anxious':
                receiver.send_control_command('0')  # 发出焦虑的声音
            elif voice_type == 'calm':
                receiver.send_control_command('9')  # 发出平静的声音
            elif voice_type == 'exite':
                receiver.send_control_command('8')  # 发出激动的声音
            time.sleep(1)  # 等待1秒

        receiver.send_control_command('s')  # 后退
        time.sleep(0.5)  # 等待0.5秒
        receiver.send_control_command('f')  # 停止
    return 1


def catch_bottle_for_cat(receiver, center_x, center_y, width, height, x1, y1, x2, y2, screen_center_x, screen_center_y):
    print('''
        ====================================================================


        开始把玩具给猫



        =====================================================================
        ''')
    width, height, screen_center_x, screen_center_y = search_for_item(receiver=receiver, label='bottle',
                                                                      screen_center_x=screen_center_x,
                                                                      screen_center_y=screen_center_y)
    print(f"--- bottle Detected ---")
    print(f"  Bounding Box: ({x1}, {y1}) to ({x2}, {y2})")
    print(f"  Center: ({center_x}, {center_y})")
    print(f"  Dimensions: {width}x{height}")
    print(f"检测到玩具，开始靠近物体")
    receiver.send_control_command('e')  # 张开爪子
    while not close_to_small_object(label='bottle', center_x=center_x, center_y=center_y,
                                    width=width, height=height, receiver=receiver, box_shreshold=0.5, charge_time=0.7,
                                    init_run_time=0.2, final_run_time=1):
        print(f"靠近物体失败，重新尝试")
        time.sleep(1)
        search_for_item(receiver=receiver, label='bottle', screen_center_x=screen_center_x,
                        screen_center_y=screen_center_y)

    print(f"靠近物体完成，执行抓取任务")
    release_item(receiver=receiver)
    catch_item(receiver=receiver)  # 调用抓取物品函数
    receiver.send_control_command('h')  # 回正
    time.sleep(1)
    turningSpeed = '3'
    print(f"抓取任务完成，进行搜索任务")
    width, height, center_x, center_y = search_for_item(receiver=receiver, label='cat', screen_center_x=screen_center_x,
                                                        screen_center_y=screen_center_y)
    time.sleep(1)
    print(f"搜索任务完成，开始靠近猫咪")
    close_to_small_object(label='cat', center_x=center_x, center_y=center_y,
                          width=width, height=height, receiver=receiver, box_shreshold=0.3, charge_time=0.2,
                          init_run_time=0.2, final_run_time=1)
    time.sleep(1)
    print(f"转移任务完成，释放物品")
    release_item(receiver=receiver)  # 调用释放物品函数
    time.sleep(1)
    receiver.send_control_command('s')
    time.sleep(0.5)  # 等待0.5秒
    receiver.send_control_command('f')
    receiver.send_control_command('h')
    receiver.send_control_command('m')  # 调整速度
    receiver.send_control_command('m')

    print(f"释放物品完成，任务结束")

    print(f"转移任务完成")
    return 1


# 抓取物品函数
def catch_item(receiver):
    receiver.send_control_command('f')  # 停止
    time.sleep(0.1)  # 确保停止
    receiver.send_control_command('q')  # 抓取物品
    time.sleep(0.5)  # 等待抓取完成
    return


# 释放物品函数
def release_item(receiver):
    receiver.send_control_command('f')  # 停止
    time.sleep(0.1)  # 确保停止
    receiver.send_control_command('e')  # 抓取物品
    time.sleep(0.5)  # 等待抓取完成
    return


def ramdom_walk(receiver):
    """随机行走函数"""
    directions = ['a', 'd']
    for _ in range(5):  # 随机行走10次
        direction = random.choice(directions)
        receiver.send_control_command(direction)  # 发送控制指令
        time.sleep(0.5)  # 等待0.5秒
        receiver.send_control_command('f')  # 停止
        time.sleep(0.2)
        receiver.send_control_command('w')
        time.sleep(0.3)
        receiver.send_control_command('f')
        receiver.send_control_command('8')  # 调整速度
        time.sleep(0.5)  # 等待0.5秒
        receiver.send_control_command('8')  # 调整速度
        time.sleep(0.5)  # 等待0.2秒


# 搜索物品函数
def search_for_item(receiver, label, screen_center_x, screen_center_y):
    detections = []
    data = receiver.get_latest_data()
    detections = data.get('detections', [])
    object_found = False
    for obj in detections:
        if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
            object_found = True
            count_lost = 0
            box = obj.get('box', [])
            if len(box) == 4:
                # 更新物体位置信息
                center_x = (box[0] + box[2]) // 2
                center_y = (box[1] + box[3]) // 2
                width = box[2] - box[0]
                height = box[3] - box[1]

    starttime = time.time()
    duration = 0
    while not object_found and duration < 20:  # 最多等待20秒
        receiver.send_control_command(turningSpeed)  # 右转
        receiver.send_control_command('d')  # 右转
        time.sleep(0.4)
        receiver.send_control_command('f')  # 停止
        time.sleep(0.5)  # 等待0.2秒
        receiver.send_control_command(turningSpeed)

        data = receiver.get_latest_data()
        detections = data.get('detections', [])
        object_found = False
        for obj in detections:
            if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                object_found = True
                count_lost = 0
                box = obj.get('box', [])
                if len(box) == 4:
                    # 更新物体位置信息
                    center_x = (box[0] + box[2]) // 2
                    center_y = (box[1] + box[3]) // 2
                    width = box[2] - box[0]
                    height = box[3] - box[1]

        duration = time.time() - starttime

    if object_found:
        if abs(center_x - screen_center_x) > 50 or abs(center_y - screen_center_y) > 50:
            data = receiver.get_latest_data()
            detections = data.get('detections', [])
            object_found = False
            for obj in detections:
                if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                    object_found = True
                    count_lost = 0
                    box = obj.get('box', [])
                    if len(box) == 4:
                        # 更新物体位置信息
                        center_x = (box[0] + box[2]) // 2
                        center_y = (box[1] + box[3]) // 2
                        width = box[2] - box[0]
                        height = box[3] - box[1]

            if not object_found:
                time.sleep(0.1)  # 等待前进
                receiver.send_control_command('f')  # 停止
                left_or_right = random.choice(['a', 'd'])
                receiver.send_control_command(left_or_right)
                time.sleep(0.01)  # 等待调整
                receiver.send_control_command('f')

            if center_x < screen_center_x - 50:  # 物体在左半部分
                receiver.send_control_command(turningSpeed)
                receiver.send_control_command('a')  # 左移
                time.sleep(turningTime)
                receiver.send_control_command('f')  # 停止
                time.sleep(0.3)
            elif center_x > screen_center_x + 50:  # 物体在右半部分
                receiver.send_control_command(turningSpeed)
                receiver.send_control_command('d')  # 右移
                time.sleep(turningTime)
                receiver.send_control_command('f')  # 停止
                time.sleep(0.3)

            # 垂直调整（摄像头上下移动）
            if center_y < screen_center_y - 50:  # 物体在上半部分
                receiver.send_control_command('i')  # 摄像头上抬
                time.sleep(0.2)
                receiver.send_control_command('f')  # 停止
            elif center_y > screen_center_y + 50:  # 物体在下半部分
                receiver.send_control_command('k')  # 摄像头下压
                time.sleep(0.5)
                receiver.send_control_command('f')  # 停止

        print(f"已找到物体 {label}")
        return width, height, center_x, center_y
    else:
        print(f"未找到物体 {label}，请检查摄像头和物体位置。")
        return 0, 0, 0, 0


# 靠近物体函数
def close_to_object(label, center_x, center_y, width, height, receiver, stop_distance):
    """处理与物体接近的逻辑：先调整位置对准物体，然后直线前进并周期性调整"""
    # 1. 初始调整：使用ad/ik控制使物体位于画面中心
    screen_center_x = receiver.TARGET_WIDTH // 2
    screen_center_y = receiver.TARGET_HEIGHT // 2
    receiver.send_control_command('2')  # 调节速度
    detections = []
    # 水平调整（小车左右移动）
    while abs(center_x - screen_center_x) > 50 or abs(center_y - screen_center_y) > 50:

        data = receiver.get_latest_data()
        detections = data.get('detections', [])
        object_found = False
        for obj in detections:
            if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                object_found = True
                count_lost = 0
                box = obj.get('box', [])
                if len(box) == 4:
                    # 更新物体位置信息
                    center_x = (box[0] + box[2]) // 2
                    center_y = (box[1] + box[3]) // 2
                    width = box[2] - box[0]
                    height = box[3] - box[1]

        if not object_found:
            time.sleep(0.1)  # 等待前进
            receiver.send_control_command('f')  # 停止
            left_or_right = random.choice(['a', 'd'])
            receiver.send_control_command(left_or_right)
            time.sleep(0.01)  # 等待调整
            receiver.send_control_command('f')
            continue

        receiver.send_control_command(turningSpeed)

        if center_x < screen_center_x - 50:  # 物体在左半部分
            receiver.send_control_command('a')  # 左移
            time.sleep(turningTime)
            receiver.send_control_command('f')  # 停止
        elif center_x > screen_center_x + 50:  # 物体在右半部分
            receiver.send_control_command('d')  # 右移
            time.sleep(turningTime)
            receiver.send_control_command('f')  # 停止

        receiver.send_control_command('2')
        # 垂直调整（摄像头上下移动）
        if center_y < screen_center_y - 50:  # 物体在上半部分
            receiver.send_control_command('i')  # 摄像头上抬
            time.sleep(0.2)
            receiver.send_control_command('f')  # 停止
        elif center_y > screen_center_y + 50:  # 物体在下半部分
            receiver.send_control_command('k')  # 摄像头下压
            time.sleep(0.5)
            receiver.send_control_command('f')  # 停止

    time.sleep(1)  # 等待调整完成

    # 2. 直线前进并周期性调整
    while True:
        # 以速度2直线行驶
        count_lost = 0
        receiver.send_control_command('w')
        time.sleep(0.4)  # 行驶0.4秒

        # 停止并获取最新检测数据
        receiver.send_control_command('f')
        time.sleep(0.1)  # 确保停止

        # 检查目标物体是否仍然存在
        object_found = False
        while not object_found:
            data = receiver.get_latest_data()
            detections = data.get('detections', [])
            for obj in detections:
                if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                    object_found = True
                    count_lost = 0  # 重置计数
                    box = obj.get('box', [])
                    if len(box) == 4:
                        # 更新物体位置信息
                        center_x = (box[0] + box[2]) // 2
                        center_y = (box[1] + box[3]) // 2
                        width = box[2] - box[0]
                        height = box[3] - box[1]

            if not object_found:

                if count_lost <= 100:  # 连续100帧未检测到目标
                    receiver.send_control_command('f')  # 停止
                    left_or_right = random.choice(['a', 'd'])
                    receiver.send_control_command(left_or_right)
                    time.sleep(0.1)  # 等待调整
                    receiver.send_control_command('f')
                    time.sleep(0.2)  # 等待调整
                    count_lost += 1
                    continue
                else:
                    receiver.send_control_command('f')  # 停止
                    print(f"Target object '{label}' disappeared. Mission completed.")  # 添加任务完成提示
                    time.sleep(1)  # 等待1秒
                    return 0  # 退出函数
        count_lost = 0  # 重置计数

        # ====== 新增：超声波测距检查 ======
        distance = receiver.get_ultrasonic_distance()
        print(f"超声波测距: {distance}cm")

        if distance is not None and distance > 50:
            data = receiver.get_latest_data()
            detections = data.get('detections', [])

            # 微调位置（保持物体在中心）
            # 水平微调
            while abs(center_x - screen_center_x) > 30 or abs(center_y - screen_center_y) > 30:
                data = receiver.get_latest_data()
                detections = data.get('detections', [])
                object_found = False
                for obj in detections:
                    if obj.get('label') == label and obj.get('confidence', 0) > 0.3:
                        object_found = True
                        box = obj.get('box', [])
                        if len(box) == 4:
                            # 更新物体位置信息
                            center_x = (box[0] + box[2]) // 2
                            center_y = (box[1] + box[3]) // 2
                            width = box[2] - box[0]
                            height = box[3] - box[1]

                if not object_found:
                    if count_lost <= 100:  # 连续5帧未检测到目标
                        receiver.send_control_command('f')  # 停止
                        left_or_right = random.choice(['a', 'd'])
                        receiver.send_control_command(left_or_right)
                        time.sleep(0.1)  # 等待调整
                        receiver.send_control_command('f')
                        time.sleep(0.2)  # 等待调整
                        count_lost += 1
                        continue
                    else:
                        receiver.send_control_command('f')  # 停止
                        print(f"Target object '{label}' disappeared. Mission completed.")  # 添加任务完成提示
                        time.sleep(wait_for_detect_time)  # 等待1秒
                        return 0  # 退出函数

                receiver.send_control_command(turningSpeed)
                if center_x < screen_center_x - 30:  # 物体偏左
                    receiver.send_control_command('a')  # 微右移
                    time.sleep(turningTime)
                    receiver.send_control_command('f')
                elif center_x > screen_center_x + 30:  # 物体偏右
                    receiver.send_control_command('d')  # 微左移
                    time.sleep(turningTime)
                    receiver.send_control_command('f')
                receiver.send_control_command('2')
                # 垂直微调
                if center_y < screen_center_y - 30:  # 物体偏上
                    receiver.send_control_command('i')  # 微上抬
                    time.sleep(0.1)
                    receiver.send_control_command('f')
                elif center_y > screen_center_y + 30:  # 物体偏下
                    receiver.send_control_command('k')  # 微下压
                    time.sleep(0.1)
                    receiver.send_control_command('f')

                    break  # 结束微调

        elif distance is not None and distance <= 50:
            print("进入第三阶段：最终接近")
            # 3.1 最终微调：将物体框置于视野中央
            print("进行最终位置微调...")
            adjust_start_time = time.time()
            while time.time() - adjust_start_time < 5:  # 最多调整5秒
                data = receiver.get_latest_data()
                detections = data.get('detections', [])
                for obj in detections:
                    if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                        box = obj.get('box', [])
                        if len(box) == 4:
                            center_x = (box[0] + box[2]) // 2
                            center_y = (box[1] + box[3]) // 2
                            receiver.send_control_command(turningSpeed)
                            # 水平微调
                            if center_x < screen_center_x - 30:
                                receiver.send_control_command('a')
                                time.sleep(turningTime)
                            elif center_x > screen_center_x + 30:
                                receiver.send_control_command('d')
                                time.sleep(turningTime)
                            receiver.send_control_command('2')
                            # 垂直微调
                            if center_y < screen_center_y - 30:
                                receiver.send_control_command('i')
                                time.sleep(0.1)
                            elif center_y > screen_center_y + 30:
                                receiver.send_control_command('k')
                                time.sleep(0.1)

                receiver.send_control_command('f')  # 确保停止调整
                time.sleep(0.1)
            break  # 跳出循环，进入最终接近阶段

    # 3.2 仅使用超声波进行最终接近
    print("开始最终接近，仅使用超声波...")
    receiver.send_control_command('2')  # 以速度2前进
    receiver.send_control_command('w')  # 以速度2前进
    while True:
        distance = receiver.get_ultrasonic_distance()
        if distance is None:  # 处理无效距离
            time.sleep(0.1)
            continue

        print(f"当前距离: {distance}cm")
        if distance <= stop_distance:
            receiver.send_control_command('f')  # 停止
            print(f"已到达目标距离({stop_distance}cm)! 任务完成!")
            return 1
        time.sleep(0.1)


# 靠近物体函数（小物体专用）
def close_to_small_object(label, center_x, center_y, width, height, receiver, box_shreshold, charge_time, init_run_time,
                          final_run_time):
    """处理与物体接近的逻辑：先调整位置对准物体，然后直线前进并周期性调整"""
    # 1. 初始调整：使用ad/ik控制使物体位于画面中心
    screen_center_x = receiver.TARGET_WIDTH // 2
    screen_center_y = receiver.TARGET_HEIGHT // 2
    receiver.send_control_command('2')  # 调节速度
    detections = []  # 添加初始化，避免未定义错误
    # 水平调整（小车左右移动）
    while abs(center_x - screen_center_x) > 50 or abs(center_y - screen_center_y) > 50:

        data = receiver.get_latest_data()
        detections = data.get('detections', [])
        object_found = False
        for obj in detections:
            if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                object_found = True
                count_lost = 0
                box = obj.get('box', [])
                if len(box) == 4:
                    # 更新物体位置信息
                    center_x = (box[0] + box[2]) // 2
                    center_y = (box[1] + box[3]) // 2
                    width = box[2] - box[0]
                    height = box[3] - box[1]

        if not object_found:
            time.sleep(0.1)  # 等待前进
            receiver.send_control_command('f')  # 停止
            left_or_right = random.choice(['a', 'd'])
            receiver.send_control_command(left_or_right)
            time.sleep(0.1)  # 等待调整
            receiver.send_control_command('f')
            continue

        receiver.send_control_command(turningSpeed)

        if center_x < screen_center_x - 50:  # 物体在左半部分
            receiver.send_control_command('a')  # 左移
            time.sleep(turningTime)
            receiver.send_control_command('f')  # 停止
        elif center_x > screen_center_x + 50:  # 物体在右半部分
            receiver.send_control_command('d')  # 右移
            time.sleep(turningTime)
            receiver.send_control_command('f')  # 停止

        receiver.send_control_command('2')
        # 垂直调整（摄像头上下移动）
        if center_y < screen_center_y - 50:  # 物体在上半部分
            receiver.send_control_command('i')  # 摄像头上抬
            time.sleep(0.2)
            receiver.send_control_command('f')  # 停止
        elif center_y > screen_center_y + 50:  # 物体在下半部分
            receiver.send_control_command('k')  # 摄像头下压
            time.sleep(0.5)
            receiver.send_control_command('f')  # 停止

    time.sleep(1)  # 等待调整完成

    # 2. 直线前进并周期性调整
    while True:
        # 以速度2直线行驶
        count_lost = 0
        receiver.send_control_command('w')
        time.sleep(init_run_time)  # 行驶0.4秒

        # 停止并获取最新检测数据
        receiver.send_control_command('f')
        time.sleep(0.1)  # 确保停止

        # 检查目标物体是否仍然存在
        object_found = False
        while not object_found:

            data = receiver.get_latest_data()
            detections = data.get('detections', [])

            for obj in detections:
                if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                    object_found = True
                    count_lost = 0  # 重置计数
                    box = obj.get('box', [])
                    if len(box) == 4:
                        # 更新物体位置信息
                        center_x = (box[0] + box[2]) // 2
                        center_y = (box[1] + box[3]) // 2
                        width = box[2] - box[0]
                        height = box[3] - box[1]

            if not object_found:

                if count_lost <= 100:  # 连续100帧未检测到目标
                    receiver.send_control_command('f')  # 停止
                    left_or_right = random.choice(['a', 'd'])
                    receiver.send_control_command(left_or_right)
                    time.sleep(0.1)  # 等待调整
                    receiver.send_control_command('f')
                    time.sleep(wait_for_detect_time)
                    count_lost += 1
                    continue
                else:
                    receiver.send_control_command('f')  # 停止
                    print(f"Target object '{label}' disappeared. Mission completed.")  # 添加任务完成提示
                    time.sleep(1)  # 等待1秒
                    return 0  # 退出函数
        count_lost = 0  # 重置计数

        if width < receiver.TARGET_WIDTH * box_shreshold and height < receiver.TARGET_HEIGHT * box_shreshold:
            data = receiver.get_latest_data()
            detections = data.get('detections', [])
            print(f"width={width} ")
            print(f"height={height}")

            # 微调位置（保持物体在中心）
            # 水平微调
            while abs(center_x - screen_center_x) > 50 or abs(center_y - screen_center_y) > 50:
                data = receiver.get_latest_data()
                detections = data.get('detections', [])
                object_found = False
                for obj in detections:
                    if obj.get('label') == label and obj.get('confidence', 0) > 0.3:
                        object_found = True
                        box = obj.get('box', [])
                        if len(box) == 4:
                            # 更新物体位置信息
                            center_x = (box[0] + box[2]) // 2
                            center_y = (box[1] + box[3]) // 2
                            width = box[2] - box[0]
                            height = box[3] - box[1]

                if not object_found:
                    if count_lost <= 100:  # 连续100帧未检测到目标
                        receiver.send_control_command('f')  # 停止
                        left_or_right = random.choice(['a', 'd'])
                        receiver.send_control_command(left_or_right)
                        time.sleep(0.1)  # 等待调整
                        receiver.send_control_command('f')
                        time.sleep(0.2)
                        count_lost += 1
                        continue
                    else:
                        receiver.send_control_command('f')  # 停止
                        print(f"Target object '{label}' disappeared. Mission completed.")  # 添加任务完成提示
                        time.sleep(wait_for_detect_time)  # 等待1秒
                        return 0  # 退出函数

                count_lost = 0  # 重置计数
                receiver.send_control_command(turningSpeed)
                if center_x < screen_center_x - 50:  # 物体偏左
                    receiver.send_control_command('a')  # 微右移
                    time.sleep(turningTime)
                    receiver.send_control_command('f')
                elif center_x > screen_center_x + 50:  # 物体偏右
                    receiver.send_control_command('d')  # 微左移
                    time.sleep(turningTime)
                    receiver.send_control_command('f')
                receiver.send_control_command('2')
                # 垂直微调
                if center_y < screen_center_y - 50:  # 物体偏上
                    receiver.send_control_command('i')  # 微上抬
                    time.sleep(0.1)
                    receiver.send_control_command('f')
                elif center_y > screen_center_y + 50:  # 物体偏下
                    receiver.send_control_command('k')  # 微下压
                    time.sleep(0.1)
                    receiver.send_control_command('f')

                    break  # 结束微调

        elif width >= receiver.TARGET_WIDTH * box_shreshold or height >= receiver.TARGET_HEIGHT * box_shreshold:
            print("进入第三阶段：最终接近")
            # 3.1 最终微调：将物体框置于视野中央
            print("进行最终位置微调...")
            adjust_start_time = time.time()
            while time.time() - adjust_start_time < 5:  # 最多调整5秒
                data = receiver.get_latest_data()
                detections = data.get('detections', [])
                for obj in detections:
                    if obj.get('label') == label and obj.get('confidence', 0) > 0.25:
                        box = obj.get('box', [])
                        if len(box) == 4:
                            center_x = (box[0] + box[2]) // 2
                            center_y = (box[1] + box[3]) // 2
                            receiver.send_control_command(turningSpeed)
                            # 水平微调
                            if center_x < screen_center_x - 30:
                                receiver.send_control_command('a')
                                time.sleep(turningTime)
                            elif center_x > screen_center_x + 30:
                                receiver.send_control_command('d')
                                time.sleep(turningTime)
                            receiver.send_control_command('2')
                            # 垂直微调
                            if center_y < screen_center_y - 30:
                                receiver.send_control_command('i')
                                time.sleep(0.1)
                            elif center_y > screen_center_y + 30:
                                receiver.send_control_command('k')
                                time.sleep(0.1)

                receiver.send_control_command('f')  # 确保停止调整
                time.sleep(0.1)
            break  # 跳出循环，进入最终接近阶段

    # 3.2 仅使用超声波进行最终接近
    print("开始最终接近，仅使用超声波...")
    receiver.send_control_command('2')  # 以速度2前进
    receiver.send_control_command('w')  # 以速度2前进
    time.sleep(charge_time)  # 确保前进一段时间
    receiver.send_control_command('f')  # 停止前进
    return 1  # 返回1表示成功接近物体

def main():
    receiver = VideoReceiver(show_video=True)
    detector = RealTimeSoundEmotionDetector(
        config_path='catMeow/configs/train_config.yaml',
        model_path='catMeow/saved_model_final2/best_map.pth'
    )

    # ===== 分类读取音频路径 =====
    folder_path = 'audio_folder'  # 替换为你的音频目录
    all_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.wav')])

    # 按前缀分类
    grouped = {
        'F': sorted([f for f in all_files if f.startswith('F')]),
        'B': sorted([f for f in all_files if f.startswith('B')]),
        'I': sorted([f for f in all_files if f.startswith('I')])
    }
    group_index = {'F': 0, 'B': 0, 'I': 0}

    # 播放顺序
    play_sequence = ['F', 'B', 'F', 'I', 'B']
    play_index = 0

    i = 0
    try:
        while True:
            i += 1
            if i < 200:
                continue

            # 获取视频数据
            data = receiver.get_latest_data()
            detections = data.get('detections', [])

            # 当前播放类别
            current_prefix = play_sequence[play_index]
            group = grouped.get(current_prefix, [])

            if not group:
                print(f"⚠️ 没有以 {current_prefix}_ 开头的音频文件，跳过")
                emotion = {'class_name': 'unknown', 'probabilities': {}}
            else:
                idx = group_index[current_prefix] % len(group)
                fname = group[idx]
                audio_path = os.path.join(folder_path, fname)

                try:
                    waveform, sr = torchaudio.load(audio_path)
                    if waveform.shape[0] > 1:
                        waveform = waveform.mean(dim=0, keepdim=True)
                    if sr != detector.sample_rate:
                        waveform = torchaudio.functional.resample(waveform, sr, detector.sample_rate)

                    # 🎧 播放音频
                    sd.play(waveform.squeeze(0).cpu().numpy(), samplerate=detector.sample_rate)
                    sd.wait()

                    # 🎯 情绪识别
                    emotion = detector.predict_from_waveform(waveform)
                    print(f"🎧 {fname} -> 情绪: {emotion['class_name']}")

                except Exception as e:
                    print(f"❌ 音频处理失败: {fname}, 错误: {e}")
                    emotion = {'class_name': 'error', 'probabilities': {}}

                # 更新该类音频读取位置
                group_index[current_prefix] += 1

            # 执行猫行为策略
            process_data(detections, emotion["class_name"], receiver)
            # 更新播放顺序索引
            play_index = (play_index + 1) % len(play_sequence)

            # 降低 CPU 使用
            time.sleep(0.05)
    finally:
        # 确保资源被正确释放
        receiver.stop()



if __name__ == "__main__":
    main()
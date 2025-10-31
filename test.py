from video_receiver_class_new import VideoReceiver
import time
import os
import torchaudio
import sounddevice as sd
from catMeow.realTimeSoundDetector import RealTimeSoundEmotionDetector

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

                # 预测情绪
                emotion = detector.predict_from_waveform(waveform)
                print(f"🎧 当前音频: {fname} -> 预测情绪: {emotion['class_name']}")
                print(f"🎯 概率分布: {emotion['probabilities']}")

                # 播放音频
                sd.play(waveform.squeeze(0).cpu().numpy(), samplerate=detector.sample_rate)
                sd.wait()

            except Exception as e:
                print(f"❌ 音频处理失败: {fname}, 错误: {e}")
                emotion = {'class_name': 'error', 'probabilities': {}}

            # 更新该类音频读取位置
            group_index[current_prefix] += 1

        # 移动到下一个播放类别
        play_index = (play_index + 1) % len(play_sequence)

        # 防止 CPU 占用过高
        time.sleep(0.05)

finally:
    receiver.stop()
    print("🛑 检测器已停止")

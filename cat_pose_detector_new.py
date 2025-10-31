import torch
import torch.nn as nn
import numpy as np
import os

# 1D-CNN 定义（保持一致）
class Keypoint1DCNN(nn.Module):
    def __init__(self, num_classes):
        super(Keypoint1DCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)  # shape: (B, 1, N)
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# 推理类
class CatPostureClassifierCNN:
    def __init__(self, model_dir="pose_model", device=None):
        self.model_path = os.path.join(model_dir, "pose1dcnn.pth")
        self.label_map_path = os.path.join(model_dir, "label_map.npy")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._load_model()
        print("✅ CatPostureClassifierCNN 初始化完成，模型已加载")

    def _load_model(self):
        # 加载标签映射
        self.label_map = np.load(self.label_map_path, allow_pickle=True).item()  # dict: index -> label
        self.idx_to_label = {i: label for i, label in self.label_map.items()}
        self.num_classes = len(self.idx_to_label)

        # 加载模型
        self.model = Keypoint1DCNN(self.num_classes)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, keypoints_list):
        if isinstance(keypoints_list, dict):
            keypoints_list = [keypoints_list]

        processed_features = []
        for idx, kp_item in enumerate(keypoints_list):
            if not (isinstance(kp_item, dict) and 'keypoints' in kp_item):
                print(f"[WARNING] Skipping invalid item at index {idx}")
                processed_features.append(None)
                continue

            kp = kp_item['keypoints']
            if isinstance(kp, np.ndarray):
                kp = kp.tolist()
            elif not isinstance(kp, list):
                processed_features.append(None)
                continue

            try:
                flat = [coord for point in kp for coord in point]
                if len(flat) != 34:
                    raise ValueError("Incorrect keypoint length")
                kp_array = np.array(flat, dtype=np.float32).reshape(-1, 2)
                center = kp_array.mean(axis=0)
                scale = np.linalg.norm(kp_array.max(axis=0) - kp_array.min(axis=0)) + 1e-6
                normalized = ((kp_array - center) / scale).flatten()
                processed_features.append(normalized)
            except Exception as e:
                print(f"[WARNING] Keypoint processing error at index {idx}: {e}")
                processed_features.append(None)

        valid = [f for f in processed_features if f is not None]
        if not valid:
            return ["invalid"] * len(keypoints_list)

        try:
            X = torch.tensor(valid, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                outputs = self.model(X)
                preds = outputs.argmax(dim=1).cpu().numpy()
                labels = [self.idx_to_label[p] for p in preds]
        except Exception as e:
            print(f"[ERROR] Model prediction failed: {e}")
            return ["invalid"] * len(keypoints_list)

        # 恢复每个样本顺序
        results = []
        valid_idx = 0
        for f in processed_features:
            if f is None:
                results.append("invalid")
            else:
                results.append(labels[valid_idx])
                valid_idx += 1

        return results

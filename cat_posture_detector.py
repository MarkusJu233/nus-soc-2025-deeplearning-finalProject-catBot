import joblib
import numpy as np

class CatPostureClassifier:
    def __init__(self, model_dir="pose_model"):
        self.model_path = f"{model_dir}/svm_pose_classifier.pkl"
        self.scaler_path = f"{model_dir}/scaler.pkl"
        self.label_encoder_path = f"{model_dir}/label_encoder.pkl"
        self._load_model()
        self._prepare_skeleton()

    def _load_model(self):
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        self.label_encoder = joblib.load(self.label_encoder_path)
        print("✅ CatPostureClassifier 初始化完成，模型已加载")

    def _prepare_skeleton(self):
        # 定义骨架结构映射
        self.kp_index = {
            'L_Eye': 0, 'R_Eye': 1, 'Nose': 2, 'Neck': 3, 'Root of tail': 4,
            'L_Shoulder': 5, 'L_Elbow': 6, 'L_F_Paw': 7, 'R_Shoulder': 8, 'R_Elbow': 9,
            'R_F_Paw': 10, 'L_Hip': 11, 'L_Knee': 12, 'L_B_Paw': 13, 'R_Hip': 14,
            'R_Knee': 15, 'R_B_Paw': 16
        }
        self.skeleton_links = [
            ('L_Eye', 'R_Eye'), ('L_Eye', 'Nose'), ('R_Eye', 'Nose'), ('Nose', 'Neck'),
            ('Neck', 'Root of tail'), ('Neck', 'L_Shoulder'), ('L_Shoulder', 'L_Elbow'),
            ('L_Elbow', 'L_F_Paw'), ('Neck', 'R_Shoulder'), ('R_Shoulder', 'R_Elbow'),
            ('R_Elbow', 'R_F_Paw'), ('Root of tail', 'L_Hip'), ('L_Hip', 'L_Knee'),
            ('L_Knee', 'L_B_Paw'), ('Root of tail', 'R_Hip'), ('R_Hip', 'R_Knee'),
            ('R_Knee', 'R_B_Paw')
        ]

    def _extract_features(self, kp):
        try:
            kp = np.array(kp).reshape(-1, 2)
            if kp.shape != (17, 2):
                raise ValueError("Expected 17 keypoints with 2 coordinates each.")
            flat = kp.flatten()
            center = np.mean(kp, axis=0)
            var = np.var(kp, axis=0)
            edges = [
                np.linalg.norm(kp[self.kp_index[a]] - kp[self.kp_index[b]])
                for a, b in self.skeleton_links
            ]
            return np.concatenate([flat, edges, center, var])
        except Exception as e:
            print(f"[WARNING] Feature extraction error: {e}")
            return None

    def predict(self, keypoints_list):
        if isinstance(keypoints_list, dict):
            keypoints_list = [keypoints_list]

        features = []
        for idx, item in enumerate(keypoints_list):
            if not (isinstance(item, dict) and 'keypoints' in item):
                print(f"[WARNING] Invalid format at index {idx}")
                features.append(None)
                continue

            kp = item['keypoints']
            if isinstance(kp, np.ndarray):
                kp = kp.tolist()
            elif not isinstance(kp, list):
                print(f"[WARNING] Invalid keypoints format at index {idx}")
                features.append(None)
                continue

            f = self._extract_features(kp)
            features.append(f)

        valid_feats = [f for f in features if f is not None]
        if not valid_feats:
            print("[ERROR] No valid features to infer.")
            return ["invalid"] * len(keypoints_list)

        try:
            X = np.array(valid_feats)
            X_scaled = self.scaler.transform(X)
            preds = self.model.predict(X_scaled)
            labels = self.label_encoder.inverse_transform(preds)
        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            return ["invalid"] * len(keypoints_list)

        # 还原顺序
        results = []
        valid_idx = 0
        for f in features:
            if f is None:
                results.append("invalid")
            else:
                results.append(labels[valid_idx])
                valid_idx += 1
        return results

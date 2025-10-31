import joblib
import numpy as np

class CatPostureEnsembleClassifier:
    def __init__(self, model_dir="pose_model"):
        self.model_path = f"{model_dir}/ensemble_pose_classifier.pkl"
        self.scaler_path = f"{model_dir}/scaler.pkl"
        self.label_encoder_path = f"{model_dir}/label_encoder.pkl"
        self._load_model()

    def _load_model(self):
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        self.label_encoder = joblib.load(self.label_encoder_path)
        print("✅ CatPostureEnsembleClassifier 初始化完成，集成模型已加载")

    def extract_skeleton_features(self, kp_list):
        keypoint_info = {
            'L_Eye': 0, 'R_Eye': 1, 'Nose': 2, 'Neck': 3, 'Root of tail': 4,
            'L_Shoulder': 5, 'L_Elbow': 6, 'L_F_Paw': 7, 'R_Shoulder': 8, 'R_Elbow': 9,
            'R_F_Paw': 10, 'L_Hip': 11, 'L_Knee': 12, 'L_B_Paw': 13, 'R_Hip': 14,
            'R_Knee': 15, 'R_B_Paw': 16
        }

        skeleton_links = [
            ('L_Eye', 'R_Eye'), ('L_Eye', 'Nose'), ('R_Eye', 'Nose'), ('Nose', 'Neck'),
            ('Neck', 'Root of tail'), ('Neck', 'L_Shoulder'), ('L_Shoulder', 'L_Elbow'),
            ('L_Elbow', 'L_F_Paw'), ('Neck', 'R_Shoulder'), ('R_Shoulder', 'R_Elbow'),
            ('R_Elbow', 'R_F_Paw'), ('Root of tail', 'L_Hip'), ('L_Hip', 'L_Knee'),
            ('L_Knee', 'L_B_Paw'), ('Root of tail', 'R_Hip'), ('R_Hip', 'R_Knee'),
            ('R_Knee', 'R_B_Paw')
        ]

        kp = np.array(kp_list).reshape(-1, 2)  # (17, 2)
        flat = kp.flatten()  # 原始坐标 (34,)
        center = np.mean(kp, axis=0)  # (2,)
        var = np.var(kp, axis=0)  # (2,)
        edge_lengths = [
            np.linalg.norm(kp[keypoint_info[a]] - kp[keypoint_info[b]])
            for a, b in skeleton_links
        ]

        # === 关键角度 ===
        def calc_angle(p1, p2, p3):
            a, b, c = np.array(p1), np.array(p2), np.array(p3)
            ba, bc = a - b, c - b
            cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            return np.arccos(np.clip(cosine, -1.0, 1.0))

        angles = [
            calc_angle(kp[5], kp[6], kp[7]),  # L_Shoulder - L_Elbow - L_F_Paw
            calc_angle(kp[8], kp[9], kp[10]),  # R_Shoulder - R_Elbow - R_F_Paw
            calc_angle(kp[11], kp[12], kp[13]),  # L_Hip - L_Knee - L_B_Paw
            calc_angle(kp[14], kp[15], kp[16]),  # R_Hip - R_Knee - R_B_Paw
            calc_angle(kp[3], kp[5], kp[6]),  # Neck - L_Shoulder - L_Elbow
            calc_angle(kp[3], kp[8], kp[9])  # Neck - R_Shoulder - R_Elbow
        ]

        # === 高度差特征（Y轴）===
        front_leg_y = np.mean([kp[7][1], kp[10][1]])  # 两前爪
        back_leg_y = np.mean([kp[13][1], kp[16][1]])  # 两后爪
        leg_height_diff = [back_leg_y - front_leg_y]  # 后爪高减前爪高
        center_neck_diff = [center[1] - kp[3][1]]  # CenterY - NeckY

        # === 前后肢延展（欧几里得距离）===
        front2back_L = np.linalg.norm(kp[7] - kp[13])  # L_F_Paw → L_B_Paw
        front2back_R = np.linalg.norm(kp[10] - kp[16])  # R_F_Paw → R_B_Paw
        avg_front2back = (front2back_L + front2back_R) / 2
        min_front2back = min(front2back_L, front2back_R)

        # === 新关注：前后肢 x 轴距离 ===
        front_back_x_diffs = [
            abs(kp[5][0] - kp[11][0]),  # L_Shoulder - L_Hip
            abs(kp[6][0] - kp[12][0]),  # L_Elbow - L_Knee
            abs(kp[7][0] - kp[13][0]),  # L_Paw - L_B_Paw
            abs(kp[8][0] - kp[14][0]),  # R_Shoulder - R_Hip
            abs(kp[9][0] - kp[15][0]),  # R_Elbow - R_Knee
            abs(kp[10][0] - kp[16][0]),  # R_Paw - R_B_Paw
        ]

        # === 头到尾巴的 x 轴距离 ===
        head_tail_x_diff = [abs(kp[2][0] - kp[4][0])]  # Nose - Root of tail

        # === 拼接全部特征 ===
        all_feats = np.concatenate([
            # np.array(flat) * 0.5,  # 34
            np.array(edge_lengths) * 0.6,  # 17
            np.array(center) * 0.6,  # 2
            np.array(var) * 0.6,  # 2
            np.array(angles) * 1.2,  # 6
            np.array(leg_height_diff) * 1.2,  # 1
            np.array(center_neck_diff) * 1.2,  # 1
            np.array([front2back_L, front2back_R, avg_front2back, min_front2back]) * 1.2,  # 4
            np.array(front_back_x_diffs) * 1.2,  # 6
            np.array(head_tail_x_diff) * 1.2  # 1
        ])

        return all_feats.astype(np.float32)  # 总特征数：34 + 17 + 2 + 2 + 6 + 1 + 1 + 4 + 6 + 1 = **74维**



    def predict(self, keypoints_list):
        if isinstance(keypoints_list, dict):
            keypoints_list = [keypoints_list]

        features = []
        valid_indices = []

        for i, item in enumerate(keypoints_list):
            if not isinstance(item, dict) or "keypoints" not in item:
                features.append(None)
                continue

            kp = item["keypoints"]
            try:
                feat = self.extract_skeleton_features(kp)
                features.append(feat)
                valid_indices.append(i)
            except Exception as e:
                print(f"[WARNING] 特征提取失败 (index={i}): {e}")
                features.append(None)

        valid_feats = [f for f in features if f is not None]
        if not valid_feats:
            return ["invalid"] * len(keypoints_list)

        try:
            X = np.stack(valid_feats)
            X_scaled = self.scaler.transform(X)
            preds = self.model.predict(X_scaled)
            labels = self.label_encoder.inverse_transform(preds)
        except Exception as e:
            print(f"[ERROR] 推理失败: {e}")
            return ["invalid"] * len(keypoints_list)

        results = []
        valid_idx = 0
        for f in features:
            if f is None:
                results.append("invalid")
            else:
                results.append(labels[valid_idx])
                valid_idx += 1

        return results

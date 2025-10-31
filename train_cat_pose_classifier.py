import os
import ast
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 参数 ==========
CSV_PATH = "cat_pose_dataset.csv"
MODEL_DIR = "pose_model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ========== 特征提取函数 ==========
import numpy as np

def calc_angle(p1, p2, p3):
    """计算三个点构成的夹角（单位：弧度）"""
    a = np.array(p1)
    b = np.array(p2)
    c = np.array(p3)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.arccos(np.clip(cosine_angle, -1.0, 1.0))  # 夹角在 [0, π] 范围内

def extract_skeleton_features(kp_list):
    """
    提取关键点的结构增强特征：
    - 关键点坐标（34）
    - 骨架边长（17）
    - 坐标中心点（2）
    - 坐标方差（2）
    - 重要关节角度（6）
    - 前腿与后腿平均高度差（1）
    - 重心与颈部高度差（1）
    返回特征总维度 = 63
    """
    # 关键点名称映射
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

    kp = np.array(kp_list).reshape(-1, 2)  # shape: (17, 2)

    # 1. 坐标展平
    flat = kp.flatten()  # 34维

    # 2. 骨架边长
    edge_lengths = [
        np.linalg.norm(kp[keypoint_info[a]] - kp[keypoint_info[b]])
        for a, b in skeleton_links
    ]  # 17维

    # 3. 中心点
    center = np.mean(kp, axis=0)  # 2维

    # 4. 方差（描述关键点分布）
    var = np.var(kp, axis=0)  # 2维

    # 5. 重要角度（6个）
    angle_feats = [
        calc_angle(kp[5], kp[6], kp[7]),    # L_Shoulder - L_Elbow - L_F_Paw
        calc_angle(kp[8], kp[9], kp[10]),   # R_Shoulder - R_Elbow - R_F_Paw
        calc_angle(kp[11], kp[12], kp[13]), # L_Hip - L_Knee - L_B_Paw
        calc_angle(kp[14], kp[15], kp[16]), # R_Hip - R_Knee - R_B_Paw
        calc_angle(kp[3], kp[5], kp[6]),    # Neck - L_Shoulder - L_Elbow
        calc_angle(kp[3], kp[8], kp[9]),    # Neck - R_Shoulder - R_Elbow
    ]  # 6维

    # 6. 前腿平均高度 - 后腿平均高度
    front_leg_y = np.mean([kp[7][1], kp[10][1]])  # y 越大越低
    back_leg_y = np.mean([kp[13][1], kp[16][1]])
    leg_height_diff = np.array([back_leg_y - front_leg_y])  # 1维

    # 7. 重心与颈部高度差
    center_y = center[1]
    neck_y = kp[3][1]
    center_neck_diff = np.array([center_y - neck_y])  # 1维

    return np.concatenate([
        flat, edge_lengths, center, var, angle_feats, leg_height_diff, center_neck_diff
    ])
# ========== 加载数据 ==========
df = pd.read_csv(CSV_PATH)
df['keypoints'] = df['keypoints'].apply(ast.literal_eval)
df['features'] = df['keypoints'].apply(extract_skeleton_features)

X = np.stack(df['features'].values)
y = df['label'].values

# ========== 标签编码与归一化 ==========
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ========== 划分数据集 ==========
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.15, stratify=y_encoded, random_state=42
)

# ========== 自动调参 ==========
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 0.01, 0.001],
    'kernel': ['rbf', 'linear']
}

grid_search = GridSearchCV(SVC(probability=True), param_grid, cv=5, verbose=2, n_jobs=-1)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# ========== 模型评估 ==========
y_pred = best_model.predict(X_test)
report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)
print("📊 分类报告:\n", report)

conf_mat = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ========== 保存 ==========
joblib.dump(best_model, f"{MODEL_DIR}/svm_pose_classifier.pkl")
joblib.dump(label_encoder, f"{MODEL_DIR}/label_encoder.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
print("✅ 模型和工具已保存")

# 打印最优参数
print("🎯 最佳参数：", grid_search.best_params_)

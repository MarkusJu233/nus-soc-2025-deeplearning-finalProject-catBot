import os
import ast
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier

# ========== 参数 ==========
CSV_PATH = "cat_pose_dataset.csv"
MODEL_DIR = "pose_model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ========== 特征提取 ==========
import numpy as np

def extract_skeleton_features(kp_list):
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
    flat = kp.flatten()                   # 原始坐标 (34,)
    center = np.mean(kp, axis=0)          # (2,)
    var = np.var(kp, axis=0)              # (2,)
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
        calc_angle(kp[5], kp[6], kp[7]),   # L_Shoulder - L_Elbow - L_F_Paw
        calc_angle(kp[8], kp[9], kp[10]),  # R_Shoulder - R_Elbow - R_F_Paw
        calc_angle(kp[11], kp[12], kp[13]),# L_Hip - L_Knee - L_B_Paw
        calc_angle(kp[14], kp[15], kp[16]),# R_Hip - R_Knee - R_B_Paw
        calc_angle(kp[3], kp[5], kp[6]),   # Neck - L_Shoulder - L_Elbow
        calc_angle(kp[3], kp[8], kp[9])    # Neck - R_Shoulder - R_Elbow
    ]

    # === 高度差特征（Y轴）===
    front_leg_y = np.mean([kp[7][1], kp[10][1]])     # 两前爪
    back_leg_y = np.mean([kp[13][1], kp[16][1]])     # 两后爪
    leg_height_diff = [back_leg_y - front_leg_y]     # 后爪高减前爪高
    center_neck_diff = [center[1] - kp[3][1]]         # CenterY - NeckY

    # === 前后肢延展（欧几里得距离）===
    front2back_L = np.linalg.norm(kp[7] - kp[13])  # L_F_Paw → L_B_Paw
    front2back_R = np.linalg.norm(kp[10] - kp[16]) # R_F_Paw → R_B_Paw
    avg_front2back = (front2back_L + front2back_R) / 2
    min_front2back = min(front2back_L, front2back_R)

    # === 新关注：前后肢 x 轴距离 ===
    front_back_x_diffs = [
        abs(kp[5][0] - kp[11][0]),  # L_Shoulder - L_Hip
        abs(kp[6][0] - kp[12][0]),  # L_Elbow - L_Knee
        abs(kp[7][0] - kp[13][0]),  # L_Paw - L_B_Paw
        abs(kp[8][0] - kp[14][0]),  # R_Shoulder - R_Hip
        abs(kp[9][0] - kp[15][0]),  # R_Elbow - R_Knee
        abs(kp[10][0] - kp[16][0]), # R_Paw - R_B_Paw
    ]

    # === 头到尾巴的 x 轴距离 ===
    head_tail_x_diff = [abs(kp[2][0] - kp[4][0])]  # Nose - Root of tail

    # === 拼接全部特征 ===
    all_feats = np.concatenate([
        #np.array(flat) * 0.5,  # 34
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


# ========== 数据加载 ==========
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

# ========== 划分训练集 ==========
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.15, stratify=y_encoded, random_state=42
)

# ========== 构建集成模型 ==========
svm = SVC(probability=True, C=10, gamma=0.01, kernel='rbf')
rf = RandomForestClassifier(n_estimators=100, max_depth=10)
knn = KNeighborsClassifier(n_neighbors=5)

voting_clf = VotingClassifier(
    estimators=[
        ('svm', svm),
        ('rf', rf),
        ('knn', knn)
    ],
    voting='soft'
)

# ========== 超参数搜索 ==========
param_grid = {
    'svm__C': [1, 10, 100],
    'svm__gamma': [0.01, 0.001],
    'rf__n_estimators': [100, 200],
    'rf__max_depth': [10, 20],
    'knn__n_neighbors': [3, 5, 7]
}

grid_search = GridSearchCV(voting_clf, param_grid, cv=5, verbose=2, n_jobs=-1)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# ========== 评估 ==========
y_pred = best_model.predict(X_test)
print("📊 分类报告:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))
conf_mat = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ========== 保存 ==========
joblib.dump(best_model, f"{MODEL_DIR}/ensemble_pose_classifier.pkl")
joblib.dump(label_encoder, f"{MODEL_DIR}/label_encoder.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
print("✅ 集成模型和工具保存成功！")
print("🎯 最佳参数：", grid_search.best_params_)

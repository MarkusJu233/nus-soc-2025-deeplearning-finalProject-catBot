import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import ast
import os
from sklearn.utils.class_weight import compute_class_weight

# ========== 配置 ==========
CSV_PATH = "cat_pose_dataset.csv"
MODEL_DIR = "pose_model"
os.makedirs(MODEL_DIR, exist_ok=True)
EPOCHS = 200                # 增加轮数
BATCH_SIZE = 32
LR = 0.0005                # 减小学习率
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# ========== 数据预处理 ==========
def parse_keypoints(kp_str):
    return np.array(ast.literal_eval(kp_str), dtype=np.float32)

def normalize_keypoints(kp):
    kp = kp.reshape(-1, 2)
    center = np.mean(kp, axis=0)
    scale = np.linalg.norm(kp.max(axis=0) - kp.min(axis=0)) + 1e-6
    return ((kp - center) / scale).flatten()

df = pd.read_csv(CSV_PATH)
df['keypoints'] = df['keypoints'].apply(parse_keypoints)
df['keypoints'] = df['keypoints'].apply(normalize_keypoints)
label2idx = {label: i for i, label in enumerate(df['label'].unique())}
df['label_idx'] = df['label'].map(label2idx)
np.save(f"{MODEL_DIR}/label_map.npy", label2idx)

# ========== 数据集 ==========
class KeypointDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        keypoints = self.data.iloc[idx]['keypoints']
        label = self.data.iloc[idx]['label_idx']
        return torch.tensor(keypoints, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

train_df, val_df = train_test_split(df, test_size=VAL_SPLIT, stratify=df['label_idx'], random_state=RANDOM_SEED)
train_loader = DataLoader(KeypointDataset(train_df), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(KeypointDataset(val_df), batch_size=BATCH_SIZE, shuffle=False)

# ========== 模型定义（替换为 MLP） ==========
class KeypointMLP(nn.Module):
    def __init__(self, num_classes):
        super(KeypointMLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(34, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.model(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KeypointMLP(num_classes=len(label2idx)).to(device)
optimizer = optim.Adam(model.parameters(), lr=LR)
classes = np.unique(df['label_idx'])
weights = compute_class_weight(class_weight='balanced', classes=classes, y=df['label_idx'].values)
class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)


best_val_acc = 0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (output.argmax(dim=1) == y).sum().item()
    train_acc = correct / len(train_loader.dataset)

    model.eval()
    val_correct = 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for X_val, y_val in val_loader:
            X_val, y_val = X_val.to(device), y_val.to(device)
            outputs = model(X_val)
            preds = outputs.argmax(dim=1)
            y_true.extend(y_val.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            val_correct += (preds == y_val).sum().item()
    val_acc = val_correct / len(val_loader.dataset)
    scheduler.step()

    print(f"[Epoch {epoch+1}] Loss: {total_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        early_stop_counter = 0  # reset counter
        torch.save(model.state_dict(), f"{MODEL_DIR}/pose1dcnn.pth")
        print(f"✅ Best model updated (val_acc={val_acc:.4f})")

# ========== 分类报告 ==========
print("\n=== Classification Report (Validation Set) ===")
print(classification_report(y_true, y_pred, target_names=label2idx.keys()))

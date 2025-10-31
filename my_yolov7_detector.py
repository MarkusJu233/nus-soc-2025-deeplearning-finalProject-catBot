import torch
from pathlib import Path
import cv2
import numpy as np

from models.experimental import attempt_load
from yoloDeepSort.utils.general import non_max_suppression, scale_coords
from yoloDeepSort.utils.datasets import letterbox


class YOLOv7Detector:
    def __init__(self, weights_path='yolov7.pt', device='cuda', img_size=640, conf_thres=0.25, iou_thres=0.45):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        # Load model
        self.model = attempt_load(weights_path, map_location=self.device)
        self.model.eval()

        # Half precision if CUDA
        self.half = self.device.type != 'cpu'
        if self.half:
            self.model.half()

        # Get class names
        self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names

    def detect_image(self, img_bgr):
        """
        img_bgr: numpy array (BGR)
        Returns: list of detections
        """
        # Preprocess
        img = letterbox(img_bgr, self.img_size, stride=int(self.model.stride.max()))[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB
        img = np.ascontiguousarray(img)

        img_tensor = torch.from_numpy(img).to(self.device)
        img_tensor = img_tensor.half() if self.half else img_tensor.float()
        img_tensor /= 255.0
        img_tensor = img_tensor.unsqueeze(0)

        # Inference
        with torch.no_grad():
            pred = self.model(img_tensor)[0]

        # NMS
        pred = non_max_suppression(pred, self.conf_thres, self.iou_thres)[0]

        results = []
        if pred is not None and len(pred):
            pred[:, :4] = scale_coords(img_tensor.shape[2:], pred[:, :4], img_bgr.shape).round()
            for det in pred:
                x1, y1, x2, y2, conf, cls = det.cpu().numpy()
                label = self.names[int(cls)]
                results.append({
                    'box': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'label': label
                })
        return results

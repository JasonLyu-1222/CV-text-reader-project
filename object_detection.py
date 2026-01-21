import time

class ObjectDetector:
    def __init__(self, models, conf_thres=0.35, cooldown=0.5):
        self.conf_thres = conf_thres
        self.cooldown = cooldown
        self.last_detect_time = 0
        self.models = models
        self.models.load_detector()  # 初始化时加载模型（单帧检测无需重复加载）

def detect_objects(detector, frame):
    current_time = time.time()
    # 冷却逻辑仅在连续触发时生效，单帧检测可忽略（cooldown=0时不生效）
    if detector.cooldown > 0 and current_time - detector.last_detect_time < detector.cooldown:
        return []

    detector.last_detect_time = current_time
    # 禁用日志输出，与实时模块保持一致
    results = detector.models.detector(frame, verbose=False)[0]

    detections = []
    for x1, y1, x2, y2, conf, cls in results.boxes.data.tolist():
        if conf < detector.conf_thres:
            continue
        detections.append({
            'box': (x1, y1, x2, y2),
            'label': detector.models.detector.model.names[int(cls)],
            'confidence': conf
        })
    return detections
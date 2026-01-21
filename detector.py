import cv2
import time


def detect_objects(models, frame, conf_thres=0.35, cooldown=0.5, last_time=[0]):
    if time.time() - last_time[0] < cooldown:
        return []
    models.load_detector()
    last_time[0] = time.time()
    # 核心修改：添加verbose=False禁用模型推理日志
    results = models.detector(frame, verbose=False)[0]  # 新增verbose=False
    dets = []
    for x1, y1, x2, y2, conf, cls in results.boxes.data.tolist():
        if conf < conf_thres:
            continue
        label = models.detector.model.names[int(cls)]
        dets.append({'box': (x1, y1, x2, y2), 'label': label, 'confidence': conf})
    return dets


def draw_detections(frame, dets):
    for d in dets:
        x1, y1, x2, y2 = map(int, d['box'])
        label = f"{d['label']} {d['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

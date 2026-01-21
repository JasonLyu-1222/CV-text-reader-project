import cv2
import torch
import threading
import time
import uvicorn
import asyncio
import numpy as np
import os
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# 导入你现有的模块
from models_manager import Models
from object_detection import ObjectDetector, detect_objects
from depth_estimator import estimate_depth
from ocr_reader import run_ocr
from wake_detector import WakeDetector

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

camera = None
models = None
wake_detector = None


def _monitor_shutdown():
    """后台监控线程：检测到关闭信号时强制退出程序"""
    while True:
        if wake_detector and wake_detector.check_shutdown():
            print("[后端] 检测到关闭信号 (Stop 指令)，正在退出...")
            # 等待 TTS 播报完成 (Goodbye...)
            time.sleep(3)
            # 停止资源
            if camera: camera.release()
            if wake_detector: wake_detector.stop_listening()
            # 强制退出程序
            os._exit(0)
        time.sleep(1)


def init_system():
    global camera, models, wake_detector

    wake_detector = WakeDetector()
    wake_detector.start_listening()
    print("[后端] 语音模块已启动")

    # 启动关闭监控线程
    threading.Thread(target=_monitor_shutdown, daemon=True).start()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models = Models(device=device)
    print(f"[后端] 模型加载完成，设备: {device}")

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("[错误] 无法打开摄像头")


def process_logic(frame):
    global wake_detector, models

    with wake_detector.depth_lock:
        if wake_detector.trigger_depth and not wake_detector.depth_processing:
            frame_copy = frame.copy()
            threading.Thread(target=_depth_thread_func, args=(frame_copy,), daemon=True).start()

    with wake_detector.detection_lock:
        if wake_detector.trigger_detection and not wake_detector.detection_processing:
            frame_copy = frame.copy()
            threading.Thread(target=_obj_det_thread_func, args=(frame_copy,), daemon=True).start()

    with wake_detector.ocr_lock:
        if (wake_detector.trigger_ocr
                and not wake_detector.ocr_processing
                and (time.time() - wake_detector.ocr_last_time) >= wake_detector.ocr_cooldown):
            frame_copy = frame.copy()
            threading.Thread(target=_ocr_thread_func, args=(frame_copy,), daemon=True).start()
        elif wake_detector.trigger_ocr and (time.time() - wake_detector.ocr_last_time) < wake_detector.ocr_cooldown:
            wake_detector.trigger_ocr = False


def _depth_thread_func(frame):
    with wake_detector.depth_lock:
        wake_detector.depth_processing = True
    try:
        depth = estimate_depth(models, frame)
        if depth is not None:
            nearest = np.min(depth[int(depth.shape[0] * 0.5):])
            if nearest < 0.2:
                msg = 'Very close'
            elif nearest < 0.5:
                msg = 'Medium distance'
            else:
                msg = 'Area is empty'
            wake_detector.set_depth_result(msg)
    except Exception as e:
        print(f"深度估计错误: {e}")
    finally:
        with wake_detector.depth_lock:
            wake_detector.trigger_depth = False
            wake_detector.depth_processing = False


def _obj_det_thread_func(frame):
    with wake_detector.detection_lock:
        wake_detector.detection_processing = True
    try:
        detector = ObjectDetector(models, cooldown=0)
        detections = detect_objects(detector, frame)
        wake_detector.set_detection_result(detections)
    except Exception as e:
        print(f"目标检测错误: {e}")
    finally:
        with wake_detector.detection_lock:
            wake_detector.trigger_detection = False
            wake_detector.detection_processing = False


def _ocr_thread_func(frame):
    with wake_detector.ocr_lock:
        wake_detector.ocr_processing = True
    try:
        results = run_ocr(models, frame)
        wake_detector.set_ocr_result(results)
    except Exception as e:
        print(f"OCR识别错误: {e}")
    finally:
        with wake_detector.ocr_lock:
            wake_detector.trigger_ocr = False
            wake_detector.ocr_processing = False
            wake_detector.ocr_last_time = time.time()


def generate_frames():
    while True:
        if camera is None or not camera.isOpened():
            time.sleep(0.1)
            continue

        success, frame = camera.read()
        if not success:
            break

        process_logic(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/status")
def get_status():
    return {
        "status": "System Running",
        "listening": wake_detector.running,
        "is_speaking": wake_detector.is_speaking
    }


@app.post("/command/{cmd}")
def send_command(cmd: str):
    cmd = cmd.lower()
    print(f"[API] 收到指令: {cmd}")

    if cmd in ["read", "text", "look"]:
        with wake_detector.ocr_lock:
            if not wake_detector.ocr_processing:
                wake_detector.trigger_ocr = True
                return {"msg": "Triggered OCR"}
            else:
                return {"msg": "OCR is busy", "status": "busy"}

    elif cmd in ["distance", "far", "code"]:
        with wake_detector.depth_lock:
            if not wake_detector.depth_processing:
                wake_detector.trigger_depth = True
                return {"msg": "Triggered Depth"}
            else:
                return {"msg": "Depth is busy", "status": "busy"}

    elif cmd in ["objects", "what", "record"]:
        with wake_detector.detection_lock:
            if not wake_detector.detection_processing:
                wake_detector.trigger_detection = True
                return {"msg": "Triggered Detection"}
            else:
                return {"msg": "Detection is busy", "status": "busy"}

    elif cmd in ["stop", "close"]:
        with wake_detector.shutdown_lock:
            wake_detector.should_shutdown = True
        return {"msg": "Shutting down"}

    return {"msg": f"Unknown command: {cmd}", "status": "failed"}


if __name__ == "__main__":
    init_system()
    try:
        uvicorn.run(app, host="0.0.0.0", port=8000)
    finally:
        if camera:
            camera.release()
        if wake_detector:
            wake_detector.stop_listening()
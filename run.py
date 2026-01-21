import cv2
import argparse
import torch
import time
from models_manager import Models
from object_detection import ObjectDetector, detect_objects  # 修正导入路径
from depth_estimator import estimate_depth
from ocr_reader import run_ocr
from wake_detector import WakeDetector
import threading
import numpy as np

def main_loop(cam_idx=0):
    wake_detector = WakeDetector()
    wake_detector.start_listening()
    print("[Info] 唤醒模块已启动，正在监听 'peter' 指令...")

    models = Models(device=('cuda' if torch.cuda.is_available() else 'cpu'))
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print('[Error] 無法開啟攝像頭')
        wake_detector.stop_listening()
        return


    print('[Info] 语音指令提示: 唤醒词"peter" + 功能关键词（record/check/look/code/answer/close）')

    def process_depth_estimation(frame):
        with wake_detector.depth_lock:
            wake_detector.depth_processing = True  # 标记为处理中
        try:
            depth = estimate_depth(models, frame)
            if depth is not None:
                nearest = np.min(depth[int(depth.shape[0] * 0.5):])
                if nearest < 0.2:
                    msg = 'The items are very close to each other.'
                elif nearest < 0.5:
                    msg = 'The distance between the item and you is medium distance.'
                else:
                    msg = 'The area ahead is empty.'
                wake_detector.set_depth_result(msg)  # 触发语音反馈
            else:
                wake_detector._add_tts_task("Depth estimation failed, please try again.")
        except Exception as e:
            print(f"[深度估计错误] {e}")
            wake_detector._add_tts_task("An error occurred during depth estimation.")
        finally:
            with wake_detector.depth_lock:
                wake_detector.trigger_depth = False
                wake_detector.depth_processing = False  # 重置处理状态
    # 新增：处理目标检测的函数
    def process_object_detection(frame):
        with wake_detector.detection_lock:
            wake_detector.detection_processing = True  # 标记为处理中
        try:
            # 初始化检测器（单帧检测，无需冷却）
            detector = ObjectDetector(models, cooldown=0)  # 禁用冷却
            detections = detect_objects(detector, frame)

            if detections:
                # 提取检测结果（取置信度最高的前3个，仅保留标签）
                detected_objects = [d['label']  # 只保留物体标签，去掉置信度
                                    for d in sorted(detections, key=lambda x: x['confidence'], reverse=True)[:3]]
                tts_text = f"Detected objects: {', '.join(detected_objects)}"
            else:
                tts_text = "No objects detected in the scene."

            wake_detector._add_tts_task(tts_text)
            print(f"[目标检测反馈] {tts_text}")
        except Exception as e:
            print(f"[目标检测错误] {e}")
            wake_detector._add_tts_task("An error occurred during object detection.")
        finally:
            with wake_detector.detection_lock:
                wake_detector.trigger_detection = False
                wake_detector.detection_processing = False  # 重置状态

    # 新增：OCR 识别线程处理函数（与 depth/detection 逻辑结构一致）
    def process_ocr(frame):
        with wake_detector.ocr_lock:
            wake_detector.ocr_processing = True  # 标记处理中
        try:
            # 执行OCR（此时模型已预加载，速度更快）
            ocr_results = run_ocr(models, frame)
            wake_detector.set_ocr_result(ocr_results)
        except Exception as e:
            print(f"[OCR识别错误] {e}")
            wake_detector._add_tts_task("An error occurred during text recognition.")
        finally:
            with wake_detector.ocr_lock:
                wake_detector.trigger_ocr = False  # 直接重置触发标志
                wake_detector.ocr_processing = False
                wake_detector.ocr_last_time = time.time()  # 更新最后执行时间
    # 主循环：仅处理指令触发，不实时检测
    while True:
        wake_detector._process_tts_queue()
        if wake_detector.check_shutdown():
            time.sleep(2)
            break

        ret, frame = cap.read()
        if not ret:
            break

        # 处理深度估计（保留原有逻辑）
        with wake_detector.depth_lock:
            if wake_detector.trigger_depth and not wake_detector.depth_processing:
                frame_copy = frame.copy()
                depth_thread = threading.Thread(
                    target=process_depth_estimation,
                    args=(frame_copy,),
                    daemon=True
                )
                depth_thread.start()

        # 新增：处理目标检测触发
        with wake_detector.detection_lock:
            if wake_detector.trigger_detection and not wake_detector.detection_processing:
                frame_copy = frame.copy()  # 复制当前帧用于检测
                det_thread = threading.Thread(
                    target=process_object_detection,
                    args=(frame_copy,),
                    daemon=True
                )
                det_thread.start()
        # 新增：OCR 触发检测（与 depth/detection 逻辑一致，含冷却时间）
        # 4. 优化主循环中的OCR触发逻辑（与深度检测完全对齐）
        with wake_detector.ocr_lock:
            # 条件：触发标志为True + 不在处理中 + 冷却时间已到
            if (wake_detector.trigger_ocr
                    and not wake_detector.ocr_processing
                    and (time.time() - wake_detector.ocr_last_time) >= wake_detector.ocr_cooldown):
                frame_copy = frame.copy()  # 复制帧避免线程冲突
                # 启动独立线程（守护线程不阻塞主程序）
                ocr_thread = threading.Thread(
                    target=process_ocr,
                    args=(frame_copy,),
                    daemon=True
                )
                ocr_thread.start()
            elif wake_detector.trigger_ocr:
                # 冷却中提示（仅提示一次）
                if (time.time() - wake_detector.ocr_last_time) < wake_detector.ocr_cooldown:
                    wake_detector._add_tts_task("Please wait a moment before trying text recognition again.")
                    wake_detector.trigger_ocr = False  # 重置标志避免重复提示


        # 仅显示原始画面，不绘制检测框
        cv2.imshow('Assistive Vision', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 资源清理
    cap.release()
    cv2.destroyAllWindows()
    wake_detector.stop_listening()
    print("[系统] 已完全关闭")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    main_loop(args.camera)
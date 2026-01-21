# 修改 ocr_reader.py
import cv2

def run_ocr(models, frame):
    """移除重复加载模型的逻辑，假设模型已在Models中预加载"""
    # 1. 直接使用已加载的模型（删除models.load_ocr()）
    # 2. 图像格式转换（保持不变）
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # 3. 执行OCR识别（保持不变）
    results = models.ocr.readtext(rgb)
    # 4. 格式化结果（保持不变）
    return [{'text': t[1], 'confidence': t[2]} for t in results]
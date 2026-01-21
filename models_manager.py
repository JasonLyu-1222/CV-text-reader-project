import torch
import easyocr
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration


class Models:
    def __init__(self, device='cpu'):
        self.device = device
        self.detector = None
        self.ocr = None
        self.depth_model = None
        self.depth_transform = None
        self.caption_model = None
        self.caption_processor = None
        self.ocr = None  # 新增OCR模型句柄
        self._load_ocr_model()  # 初始化时加载

    def load_detector(self):
        from ultralytics import YOLO
        if self.detector is None:
            print('[Loading] YOLOv8...')
            self.detector = YOLO('yolov8n.pt')

    def _load_ocr_model(self):
        """预加载OCR模型（仅一次）"""
        try:
            import easyocr
            self.ocr = easyocr.Reader(['ch_sim', 'en'], gpu=False)  # 根据需要设置gpu
            print("[Info] OCR模型预加载完成")
        except Exception as e:
            print(f"[Error] OCR模型加载失败: {e}")
    """
    ____________________________________________
    EasyOCR不允许同时加载简体中文(ch_sim)和繁体中文(ch_tra)，只能选择其中一种与英文组合。
    修改 models_manager.py 文件中的 load_ocr 方法
    
    ____________________________________________
    """
    def load_ocr(self, langs=['en', 'ch_sim']):
        if self.ocr is None:
            print('[Loading] EasyOCR...')
            self.ocr = easyocr.Reader(langs, gpu=(self.device != 'cpu'))


    def load_depth(self):
        if self.depth_model is None:
            print('[Loading] MiDaS depth model...')
            self.depth_model = torch.hub.load('intel-isl/MiDaS', 'MiDaS_small')
            self.depth_transform = torch.hub.load('intel-isl/MiDaS', 'transforms').small_transform
            self.depth_model.to(self.device).eval()


    def load_caption(self):
        if self.caption_model is None:
            print('[Loading] BLIP caption model...')
            self.caption_processor = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-small')
            self.caption_model = BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-small').to(self.device)
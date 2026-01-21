import cv2
import torch
import time


def caption_image(models, frame, cooldown=5.0, last_time=[0]):
    if time.time() - last_time[0] < cooldown:
        return None
    models.load_caption()
    last_time[0] = time.time()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = models.caption_processor(images=img, return_tensors='pt').pixel_values.to(models.device)
    with torch.no_grad():
        ids = models.caption_model.generate(inputs, max_new_tokens=30)
        return models.caption_processor.decode(ids[0], skip_special_tokens=True)
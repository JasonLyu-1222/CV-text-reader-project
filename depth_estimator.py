import cv2
import numpy as np
import torch
import time


def estimate_depth(models, frame, cooldown=2.0, last_time=[0]):
    if time.time() - last_time[0] < cooldown:
        return None
    models.load_depth()
    last_time[0] = time.time()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 修复维度问题
    batch = models.depth_transform(img).to(models.device)

    # 确保输入是4D [batch, channels, height, width]
    if batch.dim() == 3:
        batch = batch.unsqueeze(0)  # 添加batch维度
    elif batch.dim() == 5:
        batch = batch.squeeze(1)  # 移除多余的维度

    with torch.no_grad():
        pred = models.depth_model(batch)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=img.shape[:2],
            mode='bicubic',
            align_corners=False
        ).squeeze()
    depth = pred.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth
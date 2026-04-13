import cv2
import torch
import urllib.request
import numpy as np


class LocalMiDaS:
    def __init__(self):
        print("Loading Local MiDaS Model (CPU)...")
        # Load the lightweight MiDaS model optimized for edge devices
        self.model_type = "MiDaS_small"
        self.midas = torch.hub.load("intel-isl/MiDaS", self.model_type)

        # Ensure it runs on the CPU
        self.device = torch.device("cpu")
        self.midas.to(self.device)
        self.midas.eval()

        # Load transforms to resize video frames for the model
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = midas_transforms.small_transform
        print("Local MiDaS Ready!")

    def predict(self, frame):
        # Convert OpenCV BGR to RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Apply transforms
        input_batch = self.transform(img).to(self.device)

        # Predict relative depth
        with torch.no_grad():
            prediction = self.midas(input_batch)

            # Resize the prediction to match the original video frame size
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        # Convert PyTorch tensor back to a standard numpy array for OpenCV
        depth_map = prediction.cpu().numpy()

        # Normalize the depth map to 0-255 for visualization
        depth_map = cv2.normalize(depth_map, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        # Apply a colormap (INFERNO looks highly professional)
        depth_colormap = cv2.applyColorMap(depth_map, cv2.COLORMAP_INFERNO)
        return depth_colormap
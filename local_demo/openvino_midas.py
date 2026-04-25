import cv2
import numpy as np
import openvino as ov


class OpenVINOMiDaS:
    def __init__(self, model_xml="midas_small.xml"):
        print("Initializing OpenVINO Core...")
        core = ov.Core()

        # Load the network
        model = core.read_model(model=model_xml)

        # Compile for CPU (This is where Intel hardware magic happens)
        self.compiled_model = core.compile_model(model=model, device_name="CPU")
        self.output_layer = self.compiled_model.output(0)

        print("OpenVINO MiDaS Model Compiled Successfully!")

    def predict(self, frame):
        # 1. Resize to the exact resolution MiDaS small expects (256x256)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (256, 256))

        # 2. Manual Normalization (equivalent to PyTorch transforms)
        img_normalized = img_resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_normalized = (img_normalized - mean) / std

        # 3. Transpose from HWC (Height/Width/Channels) to CHW, and add batch dimension
        input_tensor = np.transpose(img_normalized, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, 0)

        # 4. Run OpenVINO Inference
        results = self.compiled_model([input_tensor])[self.output_layer]
        prediction = np.squeeze(results)

        # 5. Resize the depth map back to the original webcam resolution
        prediction_resized = cv2.resize(prediction, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_CUBIC)

        # 6. Normalize and map to Inferno colors for UI
        depth_map = cv2.normalize(prediction_resized, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_colormap = cv2.applyColorMap(depth_map, cv2.COLORMAP_INFERNO)

        return depth_map,depth_colormap
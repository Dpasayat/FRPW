import torch
import openvino as ov
import os


def convert_midas_to_openvino():
    print("1. Downloading PyTorch MiDaS Model...")
    model_type = "MiDaS_small"
    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    midas.eval()

    # Create a dummy input tensor matching the MiDaS Small resolution (256x256)
    dummy_input = torch.randn(1, 3, 256, 256)

    print("2. Exporting PyTorch model to ONNX format...")
    onnx_path = "midas_small.onnx"
    torch.onnx.export(
        midas,
        dummy_input,
        onnx_path,
        opset_version=11,
        input_names=['input'],
        output_names=['output']
    )

    print("3. Compiling ONNX to OpenVINO IR format...")
    # Read the ONNX model into OpenVINO
    ov_model = ov.convert_model(onnx_path)

    # Save the optimized XML and BIN files
    ov.save_model(ov_model, "midas_small.xml")

    # Clean up the intermediate ONNX file to save space
    os.remove(onnx_path)
    print("Success! 'midas_small.xml' and 'midas_small.bin' have been generated.")


if __name__ == "__main__":
    convert_midas_to_openvino()
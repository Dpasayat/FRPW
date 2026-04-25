import time
import cv2
import numpy as np
from openvino_midas import OpenVINOMiDaS


def run_fps_benchmark(num_frames=100):
    print("--- Edge Latency & FPS Benchmark ---")
    print(f"Initializing OpenVINO MiDaS model...")
    model = OpenVINOMiDaS()

    # Create a dummy image (e.g., standard 720p webcam resolution)
    # Using a dummy image isolates the CPU computation time from webcam lag
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    print("Warming up the processor (5 frames)...")
    for _ in range(5):
        _ = model.predict(dummy_frame)

    print(f"Running benchmark for {num_frames} frames...")

    start_time = time.time()

    for _ in range(num_frames):
        _ = model.predict(dummy_frame)

    end_time = time.time()

    total_time = end_time - start_time
    avg_fps = num_frames / total_time
    latency_per_frame_ms = (total_time / num_frames) * 1000

    print("\n--- BENCHMARK RESULTS ---")
    print(f"Hardware Target: Intel CPU (OpenVINO)")
    print(f"Total Frames Processed: {num_frames}")
    print(f"Total Time: {total_time:.2f} seconds")
    print(f"Average FPS: {avg_fps:.2f} frames/sec")
    print(f"Average Latency: {latency_per_frame_ms:.2f} ms/frame")
    print("-------------------------\n")


if __name__ == "__main__":
    run_fps_benchmark(100)
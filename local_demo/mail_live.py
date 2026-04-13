import cv2
import time
import threading
# from local_midas import LocalMiDaS
from openvino_midas import OpenVINOMiDaS
from cloud_client import get_metric_depth

# --- GLOBALS FOR MULTITHREADING ---
latest_metric_text = "Waiting for stable target..."
is_cloud_processing = False


def threaded_cloud_request(frame_to_send):
    """Runs in the background so the webcam doesn't freeze."""
    global latest_metric_text, is_cloud_processing
    is_cloud_processing = True
    latest_metric_text = "Cloud Depth Pro: Calculating..."

    # Call the API
    result = get_metric_depth(frame_to_send)

    latest_metric_text = f"Metric Distance: {result} meters"
    is_cloud_processing = False


def main():
    global latest_metric_text, is_cloud_processing

    # 1. Initialize Local Edge Model
    # edge_model = LocalMiDaS()
    edge_model = OpenVINOMiDaS()

    # 2. Initialize Webcam
    cap = cv2.VideoCapture(0)

    # 3. Motion Tracker Variables
    previous_frame = None
    stable_start_time = None
    STABILITY_THRESHOLD = 15000  # Adjust based on your webcam noise
    TIME_TO_TRIGGER = 1.5  # Seconds of pausing needed

    print("Starting Live Edge-Cloud Demo. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # --- A. SMART AUTO-SCAN (MOTION TRACKING) ---
        small_frame = cv2.resize(frame, (320, 240))
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if previous_frame is not None:
            frame_diff = cv2.absdiff(previous_frame, gray)
            _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            motion_score = cv2.countNonZero(thresh)

            # Trigger Logic
            if motion_score < STABILITY_THRESHOLD:
                if stable_start_time is None:
                    stable_start_time = time.time()
                else:
                    elapsed_time = time.time() - stable_start_time
                    # Trigger Cloud API if stable for 1.5s AND we aren't already processing one
                    if elapsed_time >= TIME_TO_TRIGGER and not is_cloud_processing:
                        print("Target Locked. Sending to Cloud...")
                        # Fire the thread! Pass a COPY of the high-res frame.
                        threading.Thread(target=threaded_cloud_request, args=(frame.copy(),), daemon=True).start()
                        stable_start_time = None  # Reset timer
            else:
                stable_start_time = None  # Movement detected, reset timer

        previous_frame = gray

        # --- B. EDGE INFERENCE (CONTINUOUS) ---
        # Run MiDaS locally on the current frame
        depth_heatmap = edge_model.predict(frame)

        # --- C. USER INTERFACE (HUD) ---
        # Draw the Cloud Metric Text on top of the Local Depth Map
        cv2.putText(depth_heatmap, latest_metric_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Show UI status for the timer
        if stable_start_time is not None and not is_cloud_processing:
            time_left = round(TIME_TO_TRIGGER - (time.time() - stable_start_time), 1)
            cv2.putText(depth_heatmap, f"Stabilizing: {time_left}s", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Show the final blended result
        cv2.imshow('Hybrid MDE System', depth_heatmap)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
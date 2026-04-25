import cv2
import time
import threading
# from local_midas import LocalMiDaS
from openvino_midas import OpenVINOMiDaS
from cloud_client import get_metric_depth

# --- GLOBALS FOR MULTITHREADING ---
latest_metric_text = "Waiting for stable target..."
is_cloud_processing = False
target_x, target_y = -1, -1

def threaded_cloud_request(frame_to_send, x, y):
    """Runs in the background so the webcam doesn't freeze."""
    global latest_metric_text, is_cloud_processing
    is_cloud_processing = True
    latest_metric_text = f"Metric: Calculating Cloud Depth..."

    # Call the API for the specific X, Y coordinate
    result = get_metric_depth(frame_to_send, x, y)

    latest_metric_text = f"Metric (Cloud): {result} meters"
    is_cloud_processing = False


def mouse_click_event(event, x, y, flags, param):
    """Updates the target coordinates when the user clicks."""
    global target_x, target_y
    if event == cv2.EVENT_LBUTTONDOWN:
        target_x, target_y = x, y
        print(f"Target manually set to: ({x}, {y})")


def main():
    global latest_metric_text, is_cloud_processing, target_x, target_y

    edge_model = OpenVINOMiDaS()
    cap = cv2.VideoCapture(0)

    # Attach the mouse listener
    cv2.namedWindow('Hybrid MDE System')
    cv2.setMouseCallback('Hybrid MDE System', mouse_click_event)

    # Motion Tracker Variables
    previous_frame = None
    stable_start_time = None
    STABILITY_THRESHOLD = 1500  # Based on your previous tuning
    TIME_TO_TRIGGER = 3         # Seconds
    already_triggered_this_pause = False

    print("Live Edge-Cloud Demo running. Motion tracker active. Click to target.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # Initialize target to the center of the screen on the first frame
        if target_x == -1:
            target_x = frame.shape[1] // 2
            target_y = frame.shape[0] // 2

        # --- A. SMART AUTO-SCAN (MOTION TRACKING) ---
        small_frame = cv2.resize(frame, (320, 240))
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if previous_frame is not None:
            frame_diff = cv2.absdiff(previous_frame, gray)
            _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            motion_score = cv2.countNonZero(thresh)

            if motion_score < STABILITY_THRESHOLD:
                # CAMERA IS STILL
                if stable_start_time is None:
                    stable_start_time = time.time()
                elif not already_triggered_this_pause:
                    elapsed_time = time.time() - stable_start_time
                    if elapsed_time >= TIME_TO_TRIGGER and not is_cloud_processing:
                        print(f"Target Locked at ({target_x}, {target_y}). Sending to Cloud...")
                        threading.Thread(target=threaded_cloud_request, args=(frame.copy(), target_x, target_y), daemon=True).start()
                        already_triggered_this_pause = True
            else:
                # CAMERA IS MOVING
                stable_start_time = None
                if already_triggered_this_pause:
                    already_triggered_this_pause = False
                    latest_metric_text = "Metric: Waiting for stability..."

        previous_frame = gray

        # --- B. EDGE INFERENCE (CONTINUOUS) ---
        # Now unpacks BOTH the raw data and the colored heatmap
        depth_map, depth_heatmap = edge_model.predict(frame)

        # Get the exact relative depth value at the target coordinate
        # Note: OpenCV arrays are accessed as [Y, X]
        # We use a try/except just in case the user resizes the window and clicks out of bounds
        try:
            local_rel_depth = depth_map[target_y, target_x]
        except IndexError:
            local_rel_depth = "Out of bounds"

        # --- C. USER INTERFACE (HUD) ---
        # Draw the target crosshair
        cv2.circle(depth_heatmap, (target_x, target_y), 8, (0, 255, 0), 2)
        cv2.line(depth_heatmap, (target_x - 12, target_y), (target_x + 12, target_y), (0, 255, 0), 2)
        cv2.line(depth_heatmap, (target_x, target_y - 12), (target_x, target_y + 12), (0, 255, 0), 2)

        # Display Local Relative Depth (Instant)
        cv2.putText(depth_heatmap, f"Relative (Edge): {local_rel_depth} / 255", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display Cloud Metric Depth (Delayed/Triggered)
        cv2.putText(depth_heatmap, latest_metric_text, (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show Stability Timer
        if stable_start_time is not None and not is_cloud_processing and not already_triggered_this_pause:
            time_left = max(0.0, round(TIME_TO_TRIGGER - (time.time() - stable_start_time), 1))
            cv2.putText(depth_heatmap, f"Auto-Scan in: {time_left}s", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow('Hybrid MDE System', depth_heatmap)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
import requests
import cv2
import base64

# This URL will change every time you start your Colab notebook
CLOUD_URL = "https://your-cloudflare-tunnel-url.trycloudflare.com/predict"


def get_metric_depth(frame, x, y):  # <--- Added x, y parameters here!
    """
    Sends the high-res frame and target coordinates to the cloud.
    """
    try:
        # Encode frame to JPEG to save bandwidth
        _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')

        # Send HTTP POST Request with the image AND the coordinates
        payload = {
            "image": jpg_as_text,
            "x": x,
            "y": y
        }

        response = requests.post(CLOUD_URL, json=payload, timeout=5)

        if response.status_code == 200:
            data = response.json()
            return data.get("metric_distance", "Error")
        else:
            return f"Server Error: {response.status_code}"

    except requests.exceptions.RequestException as e:
        return "Network Offline"
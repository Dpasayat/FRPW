import requests
import cv2
import base64

CLOUD_URL = "https://your-cloudflare-tunnel-url.trycloudflare.com/predict"


def get_metric_depth(frame):
    """
    Sends the high-res frame to the cloud and returns the metric distance.
    """
    try:
        # Encode frame to JPEG to save bandwidth
        _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')

        payload = {"image": jpg_as_text}

        # Send HTTP POST Request
        response = requests.post(CLOUD_URL, json=payload, timeout=5)

        if response.status_code == 200:
            data = response.json()
            return data.get("metric_distance", "Error")
        else:
            return f"Server Error: {response.status_code}"

    except requests.exceptions.RequestException as e:
        return "Network Offline"
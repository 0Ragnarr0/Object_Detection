import base64

import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MARGIN = 10  # pixels
ROW_SIZE = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
TEXT_COLOR = (255, 0, 0)  # red

app = Flask(__name__)


def visualize(
        image,
        detection_result
) -> np.ndarray:
    """Draws bounding boxes on the input image and return it.
    Args:
        image: The input RGB image.
        detection_result: The list of all "Detection" entities to be visualize.
    Returns:
        Image with bounding boxes.
    """
    labels = []
    for detection in detection_result.detections:
        # Draw bounding_box
        bbox = detection.bounding_box
        start_point = bbox.origin_x, bbox.origin_y
        end_point = bbox.origin_x + bbox.width, bbox.origin_y + bbox.height
        cv2.rectangle(image, start_point, end_point, TEXT_COLOR, 3)

        # Draw label and score
        category = detection.categories[0]
        category_name = category.category_name
        probability = round(category.score, 2)
        result_text = category_name + ' (' + str(probability) + ')'
        labels.append(result_text)
        text_location = (MARGIN + bbox.origin_x,
                                         MARGIN + ROW_SIZE + bbox.origin_y)
        cv2.putText(image, result_text, text_location, cv2.FONT_HERSHEY_PLAIN,
                                FONT_SIZE, TEXT_COLOR, FONT_THICKNESS)

    return image, labels


# Create an ObjectDetector object.
base_options = python.BaseOptions(model_asset_path='efficientdet.tflite')
options = vision.ObjectDetectorOptions(base_options=base_options,
                                                                             score_threshold=0.5)
detector = vision.ObjectDetector.create_from_options(options)


@app.route('/', methods=['GET', 'POST'])
def index():
    result_image = None
    detections = []

    if request.method == 'POST':
        file = request.files.get('image')

        # Load the uploaded image bytes with OpenCV.
        image_bytes = np.frombuffer(file.read(), np.uint8)
        bgr_image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        # Detect objects in the input image.
        detection_result = detector.detect(image)

        # Process the detection result. visualize it.
        annotated_image, detections = visualize(bgr_image.copy(), detection_result)
        ok, encoded = cv2.imencode('.jpg', annotated_image)
        result_image = base64.b64encode(encoded.tobytes()).decode('utf-8')

        if not detections:
            detections = ['No objects detected above threshold.']

    return render_template('index.html', result_image=result_image, detections=detections)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

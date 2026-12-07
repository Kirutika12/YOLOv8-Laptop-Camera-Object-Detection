# YOLOv8 Object Detection Using Laptop Camera

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## Student Task

* Capture your own image using the laptop camera.
* Detect the objects present in the image.
* Display the final output.
* Perform the experiment with **3 different scenes**.

## Submission

* Jupyter Notebook (`.ipynb`)
* Original captured images
* YOLOv8 output images
* Screenshot of the final result

## GitHub Reference

https://github.com/ultralytics/ultralytics

**Platform:** Anaconda + Jupyter Notebook only.


## Program:
### Install required libraries
```
%pip install ultralytics opencv-python matplotlib
```
### Import libraries
```
import cv2
import time
import os
import matplotlib.pyplot as plt

from ultralytics import YOLO
```
### Load YOLOv8 model
```
model = YOLO("yolov8n.pt")

print("YOLOv8 model loaded successfully")
```
### Create folders for saving images
```
os.makedirs("original_images", exist_ok=True)
os.makedirs("detected_images", exist_ok=True)

print("Folders created successfully")
```
### Define the camera capture and object detection function
```
def capture_and_detect(scene_name):

    print(f"\nStarting {scene_name}")

    # Open laptop camera
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Unable to access laptop camera")
        return

    print("Camera opened successfully")
    print("Position the objects in front of the camera")
    print("Capturing image in 5 seconds...")

    # Wait for 5 seconds
    time.sleep(5)

    # Capture image
    ret, frame = camera.read()

    # Release camera
    camera.release()

    if not ret:
        print("Error: Image capture failed")
        return

    # Save original image
    original_path = f"original_images/{scene_name}.jpg"
    cv2.imwrite(original_path, frame)

    print("Original image captured and saved")

    # Display original image
    original_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 6))
    plt.imshow(original_rgb)
    plt.title(f"Original Image - {scene_name}")
    plt.axis("off")
    plt.show()

    # Perform YOLOv8 object detection
    results = model(frame)

    # Get detected image with bounding boxes
    detected_image = results[0].plot()

    # Save detected image
    detected_path = f"detected_images/{scene_name}_detected.jpg"
    cv2.imwrite(detected_path, detected_image)

    print("Detected image saved")

    # Display detected image
    detected_rgb = cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(detected_rgb)
    plt.title(f"YOLOv8 Detection Output - {scene_name}")
    plt.axis("off")
    plt.show()

    # Display detected object names
    print("Detected Objects:")

    if len(results[0].boxes) == 0:
        print("No objects detected")

    else:
        for box in results[0].boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            object_name = model.names[class_id]

            print(f"{object_name} - Confidence: {confidence:.2f}")

    print(f"{scene_name} completed successfully")
```
### Scene 1
```
capture_and_detect("scene1")
```
### Scene 2
```
capture_and_detect("scene2")
```
### Scene 3
```
capture_and_detect("scene3")
```
### Display all saved detected images
```
scene_names = ["scene1", "scene2", "scene3"]

for scene_name in scene_names:

    image_path = f"detected_images/{scene_name}_detected.jpg"

    if os.path.exists(image_path):

        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(10, 7))
        plt.imshow(image_rgb)
        plt.title(f"Final Detection Output - {scene_name}")
        plt.axis("off")
        plt.show()

    else:
        print(f"Output image not found for {scene_name}")
```
## Output:
### Scene 1:
<img width="1037" height="840" alt="image" src="https://github.com/user-attachments/assets/815b712a-1eb5-4d0f-99ff-5a397eebb530" />
<img width="1012" height="916" alt="image" src="https://github.com/user-attachments/assets/60f936b0-d905-470b-b923-187ddd7d2fb3" />

 ### Scene 2:
 <img width="988" height="832" alt="image" src="https://github.com/user-attachments/assets/053d3289-f5c5-4b80-9fe1-ed750fafc26c" />
 <img width="976" height="812" alt="image" src="https://github.com/user-attachments/assets/e8b1393a-e2d9-4faa-a9d5-79143a88c20a" />

### Scene 3:
<img width="935" height="837" alt="image" src="https://github.com/user-attachments/assets/36abcba3-0bd0-41e2-9b3e-57b54ddbe7a0" />
<img width="995" height="807" alt="image" src="https://github.com/user-attachments/assets/9403b5a0-b3d7-4ad1-a5c5-20fd0cbe1dee" />

## Result:
The laptop camera was successfully accessed using OpenCV, and an image was captured after 5 seconds. The captured image was then processed using the YOLOv8 object detection model. YOLOv8 successfully detected the object present in the image and displayed it with a bounding box and label. Thus, the experiment successfully demonstrated object detection using a laptop camera and YOLOv8.

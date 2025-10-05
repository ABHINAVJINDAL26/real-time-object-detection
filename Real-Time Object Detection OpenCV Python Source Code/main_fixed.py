import cv2
import numpy as np
import time
import sys

def cleanup_camera(cap):
    """Properly cleanup camera resources"""
    try:
        if cap is not None and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        # Force cleanup
        for i in range(5):
            cv2.waitKey(1)
    except:
        pass

def main():
    cap = None
    try:
        # Load the YOLO model
        print("Loading YOLO model...")
        net = cv2.dnn.readNet("./weights/yolov3-tiny.weights", "./configuration/yolov3-tiny.cfg")
        classes = []
        with open("./configuration/coco.names", "r") as f:
            classes = [line.strip() for line in f.readlines()]
        
        layer_names = net.getLayerNames()
        unconnected_out_layers = net.getUnconnectedOutLayers()
        if len(unconnected_out_layers.shape) == 1:
            output_layers = [layer_names[i - 1] for i in unconnected_out_layers]
        else:
            output_layers = [layer_names[i[0] - 1] for i in unconnected_out_layers]
        
        colors = np.random.uniform(0, 255, size=(len(classes), 3))
        print("YOLO model loaded successfully!")

        # Load webcam with better error handling
        print("Initializing camera...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not cap.isOpened():
            print("Primary camera failed, trying backup...")
            cap = cv2.VideoCapture(1)
            if not cap.isOpened():
                print("No camera found!")
                return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        starting_time = time.time()
        frame_id = 0
        
        print("Camera initialized! Press ESC or Q to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Failed to read frame, retrying...")
                time.sleep(0.1)
                continue
                
            frame_id += 1
            height, width, channels = frame.shape

            # Detecting objects
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            net.setInput(blob)
            outs = net.forward(output_layers)

            # Process detections
            class_ids = []
            confidences = []
            boxes = []
            
            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if confidence > 0.5:  # Higher confidence threshold
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            # Apply NMS
            if len(boxes) > 0:
                indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
                if len(indexes) > 0:
                    for i in indexes.flatten():
                        x, y, w, h = boxes[i]
                        label = str(classes[class_ids[i]])
                        confidence = confidences[i]
                        color = colors[class_ids[i]]
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), font, 0.5, color, 2)

            # Display FPS
            elapsed_time = time.time() - starting_time
            fps = frame_id / elapsed_time if elapsed_time > 0 else 0
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), font, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, "Press ESC or Q to exit", (10, height - 20), font, 0.5, (0, 255, 255), 1)
            
            cv2.imshow("Real-Time Object Detection", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC or Q
                print("Exiting...")
                break
                
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cleanup_camera(cap)
        print("Camera released successfully!")

if __name__ == "__main__":
    main()
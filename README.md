# Real-Time Object Detection with OpenCV and YOLO

A real-time object detection system using OpenCV and YOLOv3-tiny for detecting 80 different objects from the COCO dataset.

## Features

- Real-time object detection using webcam
- Detects 80 different objects (person, car, bottle, phone, etc.)
- Optimized for performance with YOLOv3-tiny
- FPS counter display
- Proper camera resource management

## Requirements

```
opencv-python>=4.5.0
numpy>=1.19.0
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/real-time-object-detection.git
cd real-time-object-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python main.py
```

## Controls

- **ESC** or **Q**: Exit the application

## Detected Objects

The system can detect 80 different objects including:
- People and animals
- Vehicles (car, bicycle, motorbike, bus, truck)
- Electronics (laptop, mouse, keyboard, cell phone)
- Household items (bottle, cup, chair, sofa, book)
- Food items (apple, banana, pizza, sandwich)

## Project Structure

```
├── main.py                 # Main application file
├── configuration/          # YOLO configuration files
│   ├── yolov3-tiny.cfg    # YOLO network configuration
│   └── coco.names         # Object class names
├── weights/               # YOLO weights
│   └── yolov3-tiny.weights # Pre-trained weights
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Performance

- Uses YOLOv3-tiny for faster inference
- Optimized confidence threshold (0.5) for accurate detection
- Non-maximum suppression to reduce duplicate detections
- Real-time FPS display

## License

MIT License
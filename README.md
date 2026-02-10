# Basketball Shot Detector (Broadcast Video)

This project is a **shot detection system for broadcast basketball clips**.  
It detects ball possession, release, and shot events using **YOLO-based object detection and pose estimation**.

---


## Python Version

- The python version used for this project is 3.10

---

## Requirements

> **GPU is highly recommended.** 

To install the CUDA-enabled version of PyTorch and Torchvision:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

To install all requirements:

```bash
pip install -r requirements.txt
```

---

## Run

To run the script:

```bash
python shot_detector.py --input "your_clip".mp4
```

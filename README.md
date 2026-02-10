# Basketball Shot Detector (Broadcast Video)

This project is a **shot detection system for broadcast basketball clips**.  
It detects ball possession, release, and shot events using **YOLO-based object detection and pose estimation**.

---
<img width="1272" height="702" alt="posa_tiro" src="https://github.com/user-attachments/assets/d10f682c-bbe7-4597-a2e1-217fdce6711e" /> <img width="1275" height="712" alt="tiro rilevato" src="https://github.com/user-attachments/assets/9bb044ef-1b30-4b76-b9da-f46802281a8d" />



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

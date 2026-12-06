# SafeSchool

A Python prototype that displays people detections and optional face matches
on a local camera feed. It uses OpenCV, YOLO, InsightFace, ONNX Runtime and
SQLite. Use synthetic sample data when testing and sharing the project.

## Local run

Create and activate a Python 3.10 or 3.11 virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python main.py
```

Choose mode `1` for the local webcam. The first run can download model weights.
Press `Q` to quit and `S` to save a local screenshot. Screenshots may contain
personal data and should stay on the authorized computer.

Mode `2` requires a local JSON file outside version control. Set
`SAFESCHOOL_NVR_CONFIG` to its path. It contains a list of device entries with
`name`, `ip`, `login`, `password`, `port` and `max_channels`. Use only equipment
you have permission to access. The repository ships without camera addresses
or credentials.

## Local data

Keep images, embeddings, SQLite files, credentials and screenshots out of
version control. The application creates local data directories on first run.
The previous pickle cache is ignored. If a local operator has permission to use
the original images, the application can build a fresh cache from those images
without loading the pickle.

See [LICENSE](LICENSE) for the code license.

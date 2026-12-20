!pip install -q roboflow ultralytics

from roboflow import Roboflow
from ultralytics import YOLO
from pathlib import Path

rf = Roboflow(api_key="iB5MObAgbSxYD7zswZhD")
project = rf.workspace("dekrie").project("car-scratch-wdqm1")
version = project.version(1)
dataset = version.download("yolov8")

yaml_path = str(Path(dataset.location) / "data.yaml")
model = YOLO("/content/drive/MyDrive/scratch_model/best.pt")

print("model names:", model.names)

# test 분할이 있으면 "test", 없으면 "val"로 변경
metrics = model.val(
    data=yaml_path,
    split="val",
    imgsz=640,
)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)

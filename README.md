# YOLOv8을 이용한 차량 흠집 탐지 및 3D 매핑 프로그램

## 1. 프로젝트 개요

본 프로젝트는 웹캠으로 입력받은 차량 영상을 분석하여 흠집을 탐지하고, 탐지된 위치를 별도의 3D 화면에 표시하는 프로그램이다.

프로그램은 크게 두 가지 화면으로 구성된다. 첫 번째 화면에서는 카메라로 촬영한 영상에서 흠집을 찾아 네모 상자로 표시한다. 두 번째 화면에서는 탐지된 흠집의 위치를 가상의 차량 표면에 붉은색 점으로 나타낸다.

이를 위해 영상 분석에는 YOLOv8과 OpenCV를 사용하고, 3D 화면 구성에는 Open3D를 사용하였다. 각 기능은 하나의 Python 프로그램 안에서 함께 실행되도록 작성하였다.

## 2. 프로그램 작동 원리

프로그램이 실행되면 먼저 웹캠과 인공지능 모델을 준비한다. 이후 카메라에서 영상을 한 장씩 가져와 흠집이 있는지 분석하고, 탐지 결과를 이용하여 3D 화면을 갱신한다.

전체적인 작동 순서는 다음과 같다.

1. 프로그램 실행 후 GPU 또는 CPU 사용 여부를 확인한다.
2. 학습된 흠집 탐지 모델인 `best.pt`를 불러온다.
3. 웹캠을 연결하고 영상 입력을 시작한다.
4. 입력된 영상에서 YOLOv8 모델이 흠집을 탐지한다.
5. 탐지된 영역의 네모 상자와 중심 좌표를 계산한다.
6. 중심 좌표를 3D 화면에 표시할 좌표로 변환한다.
7. OpenCV와 Open3D 화면을 갱신한다.
8. Q 키를 누르면 프로그램을 종료한다.

## 3. 주요 코드 및 기능 설명

### 3-1. 필요한 라이브러리 불러오기

프로그램에서 사용하는 주요 라이브러리는 다음과 같다.

```python
import cv2
from ultralytics import YOLO
import open3d as o3d
import numpy as np
import torch
```

- `cv2`: 웹캠 영상 입력과 탐지 결과 출력에 사용한다.
- `YOLO`: 학습된 인공지능 모델을 불러와 흠집을 탐지한다.
- `open3d`: 3D 점 데이터와 시각화 화면을 구성한다.
- `numpy`: 좌표와 점 데이터를 배열 형태로 처리한다.
- `torch`: 인공지능 모델의 실행 환경과 연산 장치를 관리한다.

### 3-2. 실행 장치 선택 및 모델 불러오기

```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = YOLO("best.pt")
model.to(device)
model.overrides["verbose"] = False
```

인공지능 모델을 실행하기 전에 GPU 사용이 가능한지 확인한다. GPU를 사용할 수 있으면 CUDA를 선택하고, 사용할 수 없으면 CPU를 사용한다.

이후 `best.pt` 파일을 불러와 흠집 탐지에 사용할 모델을 준비한다.

### 3-3. 웹캠 영상 입력

```python
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
```

`VideoCapture(0)`은 컴퓨터의 기본 웹캠을 연결하는 코드이다.

영상의 가로와 세로 크기를 각각 640으로 요청하며, 이후 반복문에서 카메라 영상을 계속 읽어온다.

```python
ret, frame = cap.read()
```

여기서 `ret`은 영상이 정상적으로 입력되었는지 확인하는 값이고, `frame`은 실제로 입력받은 영상 데이터이다. 영상을 정상적으로 읽지 못하면 반복문을 종료한다.

### 3-4. 영상 속 흠집 탐지

```python
results = model(
    frame,
    conf=0.3,
    imgsz=640,
    device=device
)

annotated_frame = results[0].plot()
```

입력받은 영상은 YOLOv8 모델에 전달된다.

- `frame`: 분석할 웹캠 영상
- `conf=0.3`: 탐지 결과를 표시하기 위한 신뢰도 기준
- `imgsz=640`: 모델 분석에 사용하는 영상 크기 설정
- `device=device`: 앞에서 선택한 GPU 또는 CPU 사용

분석이 끝나면 `plot()`을 통해 탐지된 영역을 네모 상자로 표시한 영상을 만든다.

### 3-5. 흠집의 중심 좌표 계산

```python
boxes = results[0].boxes

if len(boxes) > 0:
    for box in boxes:
        xyxy = box.xyxy[0].cpu().numpy()

        cx = int((xyxy[0] + xyxy[2]) / 2)
        cy = int((xyxy[1] + xyxy[3]) / 2)
```

모델이 흠집을 탐지하면 해당 영역의 좌표를 가져온다.

`xyxy`에는 네모 상자의 왼쪽 위 좌표와 오른쪽 아래 좌표가 들어 있다.

- `xyxy[0]`: 왼쪽 X 좌표
- `xyxy[1]`: 위쪽 Y 좌표
- `xyxy[2]`: 오른쪽 X 좌표
- `xyxy[3]`: 아래쪽 Y 좌표

두 좌표의 평균을 계산하면 탐지 영역의 중심 위치를 구할 수 있다.

### 3-6. 탐지 위치를 3D 화면에 표시

```python
mapped_3d_point = np.array([
    cx / 500.0,
    cy / 500.0,
    0.05
])

scratch_points.append(mapped_3d_point)
```

앞에서 계산한 중심 좌표를 3D 화면에 표시하기 위한 좌표로 변환한다.

X와 Y 좌표는 500으로 나누어 크기를 조정하고, Z 좌표는 0.05로 고정한다.

변환된 좌표는 `scratch_points` 목록에 추가된다. 이 목록은 프로그램이 실행되는 동안 탐지된 위치를 계속 저장하는 역할을 한다.

여기서 사용하는 좌표는 실제 차량의 위치나 깊이를 측정한 값이 아니다. 영상의 중심 좌표를 간단한 계산식으로 변환하여 3D 화면에 표시하기 위한 값이다.

### 3-7. 3D 차체 화면 구성 및 갱신

```python
points = np.random.rand(1000, 3) * [2.0, 1.0, 0.1]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.paint_uniform_color([0.7, 0.7, 0.7])

vis.add_geometry(pcd)
```

Open3D를 이용하여 3D 화면을 구성한다.

먼저 임의의 좌표 1,000개를 생성한다. 이 좌표들은 가상의 차량 표면을 표현하기 위한 점 데이터이며, 회색으로 표시한다.

흠집 위치를 표시할 점 데이터는 별도로 생성하고 붉은색으로 설정한다.

```python
scratch_pcd.points = o3d.utility.Vector3dVector(
    np.array(scratch_points)
)

vis.update_geometry(scratch_pcd)
```

새로운 흠집이 탐지되면 저장된 좌표 목록을 3D 점 데이터에 반영한다. 이후 `update_geometry()`를 호출하여 화면에 표시된 흠집 위치를 갱신한다.

따라서 흠집이 탐지될 때마다 3D 화면에 붉은색 점이 추가되는 방식으로 작동한다.

### 3-8. 두 화면의 실시간 출력 및 종료

```python
cv2.imshow("Scratch Detection", annotated_frame)

vis.poll_events()
vis.update_renderer()

if cv2.waitKey(1) & 0xFF == ord('q'):
    break
```

OpenCV는 흠집이 표시된 웹캠 영상을 출력하고, Open3D는 3D 화면을 갱신한다.

두 화면은 프로그램의 반복문 안에서 함께 갱신된다. 사용자가 Q 키를 입력하면 반복문을 종료하고 카메라와 화면을 정리한다.

## 4. 사용 기술

| 기술 | 프로그램에서의 역할 |
|---|---|
| Python | 프로그램 전체 작성 |
| YOLOv8 | 영상 속 흠집 탐지 |
| OpenCV | 웹캠 연결 및 탐지 영상 출력 |
| Open3D | 가상 차체 표면과 흠집 위치 시각화 |
| NumPy | 좌표 계산과 점 데이터 처리 |
| PyTorch | 모델 실행 및 GPU·CPU 선택 |

## 5. 프로그램 실행 방법

먼저 필요한 라이브러리를 설치한다.

```bash
pip install ultralytics opencv-python open3d numpy torch
```

`app.py`와 학습된 모델 파일 `best.pt`를 같은 폴더에 배치한다.

다음 명령어로 프로그램을 실행한다.

```bash
python app.py
```

실행하면 웹캠 탐지 화면과 3D 매핑 화면이 함께 나타난다. Q 키를 누르면 프로그램이 종료된다.


<img width="1344" height="756" alt="image" src="https://github.com/user-attachments/assets/ca4ecd22-6d8f-4fbe-87b1-4760862537ae" />



## 6. 향후 발전 방향

현재 프로그램의 3D 화면은 임의로 생성한 점들을 차량 표면처럼 사용하고, 영상에서 계산한 중심 좌표를 변환하여 표시하는 방식이다.

실제 차량의 표면 형태와 흠집 위치를 더 정확하게 나타내기 위해 다음과 같은 개선이 필요하다.

- **실제 차량 모델 적용:** 임의의 점으로 구성된 표면 대신 실제 차량의 3D 모델을 사용하여 화면의 형태를 개선한다.
- **깊이 정보 활용:** 깊이 카메라 등을 이용하여 흠집이 발생한 위치와 차량 표면 사이의 거리를 측정한다.
- **탐지 결과 관리:** 동일한 흠집이 반복해서 추가되는 문제를 줄이고, 탐지 위치와 결과를 저장하는 기능을 추가한다.
- **이동형 카메라 적용:** 향후 자동 운반 장치에 카메라를 장착하여 차량 주변을 이동하면서 여러 부분을 촬영하고 검사하는 방식으로 확장한다.

## 7. 결론

본 프로젝트에서는 웹캠 영상에서 차량 흠집을 탐지하고, 탐지된 영역의 중심 좌표를 계산하여 3D 화면에 표시하는 프로그램을 구현하였다.

YOLOv8을 이용해 영상 속 흠집을 찾고, OpenCV를 통해 탐지 결과를 출력하였다. 또한 Open3D를 이용해 가상의 차체 표면을 구성하고, 탐지된 위치를 붉은색 점으로 표시하도록 하였다.

현재 3D 화면은 실제 차량의 깊이 정보를 반영하지는 않지만, 영상에서 탐지한 위치를 별도의 3D 화면에 연결하여 표시하는 기본적인 구조를 구현했다는 점에 의미가 있다. 향후 실제 차량 모델과 깊이 정보를 적용한다면 보다 정확한 차량 흠집 위치 표시 기능으로 발전시킬 수 있다.

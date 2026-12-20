
import cv2
from ultralytics import YOLO
import open3d as o3d
import numpy as np
import torch


def main():
    # 사용할 연산 장치 설정
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"사용 중인 장치: {device.upper()}")

    # YOLO 모델 불러오기
    model = YOLO("best.pt")
    model.to(device)
    model.overrides["verbose"] = False

    # 웹캠 연결
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)

    if not cap.isOpened():
        print("카메라를 열 수 없습니다.")
        return

    # 3D 매핑 화면 생성
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name="3D Scratch Mapping",
        width=1024,
        height=768
    )

    # 차체 표면을 가정한 3D 점 생성
    points = np.random.rand(1000, 3) * [2.0, 1.0, 0.1]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    vis.add_geometry(pcd)

    # 흠집 위치를 표시할 점 생성
    scratch_points = []
    scratch_pcd = o3d.geometry.PointCloud()
    scratch_pcd.paint_uniform_color([1.0, 0.0, 0.0])
    vis.add_geometry(scratch_pcd)

    print("실시간 흠집 탐지 및 3D 매핑을 시작합니다.")

    try:
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                print("프레임을 읽을 수 없습니다.")
                break

            # 흠집 탐지
            results = model(
                frame,
                conf=0.3,
                imgsz=640,
                device=device,
                verbose=False
            )

            annotated_frame = results[0].plot()

            # 탐지된 흠집의 중심 좌표 계산
            boxes = results[0].boxes

            if len(boxes) > 0:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy()

                    cx = int((xyxy[0] + xyxy[2]) / 2)
                    cy = int((xyxy[1] + xyxy[3]) / 2)

                    # 화면 좌표를 3D 표시 좌표로 변환
                    mapped_3d_point = np.array([
                        cx / 500.0,
                        cy / 500.0,
                        0.05
                    ])

                    scratch_points.append(mapped_3d_point)

                # 3D 흠집 표시 갱신
                scratch_pcd.points = o3d.utility.Vector3dVector(
                    np.array(scratch_points)
                )
                vis.update_geometry(scratch_pcd)

            # 실시간 탐지 화면 출력
            cv2.imshow("Scratch Detection", annotated_frame)

            # 3D 매핑 화면 갱신
            vis.poll_events()
            vis.update_renderer()

            # Q 키를 누르면 종료
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        vis.destroy_window()
        print("프로그램이 종료되었습니다.")


if __name__ == "__main__":
    main()

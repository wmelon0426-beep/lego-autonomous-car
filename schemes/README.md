# 회로도와 설계 그림

## 노드 구성

![노드 구성도](nodes.png)

## rqt 그래프

![ROS2 rqt 그래프](rqt_graph.png)

*프로그램을 실행한 상태에서 rqt_graph로 캡처했습니다. 동그라미는 노드, 네모는 토픽, 화살표는 데이터가 가는 방향입니다.*

## 연결

| 부품 | 연결하는 곳 |
| --- | --- |
| 왼쪽 레고 모터 | 빌드햇 A포트 |
| 오른쪽 레고 모터 | 빌드햇 C포트 |
| HandsON 빌드햇 | Jetson |
| 카메라 | Jetson USB 포트 |

![빌드햇에 레고 모터 케이블 2개를 꽂은 모습](wiring.jpg)

## 주요 토픽

| 토픽 | 보내는 노드 → 받는 노드 | 내용 |
| --- | --- | --- |
| `/lane_points` | vision_node → drive_node | 도로 가운데 점들의 위치 |
| `/tee` | vision_node → drive_node | T자 가운데까지의 거리 |
| `/marker` | vision_node → drive_node, map_node | 정지 표지판의 위치 |
| `/car_pose` | drive_node → map_node, llm_node | 차의 위치, 방향, 달린 거리 |
| `/go_to` | map_node, llm_node → drive_node | 목적지를 정하고 출발 |
| `/run` | llm_node, vision_node → drive_node | 출발, 정지 |
| `/emergency_stop` | llm_node → drive_node | 긴급 정지 |

# 코드

| 파일 | 하는 일 |
| --- | --- |
| [`marker_drive/marker_drive/vision_node.py`](marker_drive/marker_drive/vision_node.py) | 카메라로 차선, T자 갈림길, 정지 표지판을 찾음 |
| [`marker_drive/marker_drive/drive_node.py`](marker_drive/marker_drive/drive_node.py) | 조향, 회전, 정지. **모터를 쓰는 유일한 노드** |
| [`marker_drive/marker_drive/map_node.py`](marker_drive/marker_drive/map_node.py) | 코스 지도에 차의 위치를 표시하고 목적지를 선택 |
| [`marker_drive/marker_drive/llm_node.py`](marker_drive/marker_drive/llm_node.py) | 웹 대화창과 AI 어시스턴트 |
| [`marker_drive/launch/mission.launch.py`](marker_drive/launch/mission.launch.py) | 노드 4개를 한 번에 실행 |
| [`face_cam/lane.py`](face_cam/lane.py) | 노란 선 인식, 모터 연결, 포트와 속도 설정. 위의 노드들이 불러서 사용 |
| [`face_cam/motor_check.py`](face_cam/motor_check.py) | 바퀴와 각도 읽기를 점검 |

설치와 실행 방법은 [첫 페이지](../README.md#4-실행-방법)에 있습니다.

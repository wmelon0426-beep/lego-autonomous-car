# -*- coding: utf-8 -*-
"""인식 노드: 카메라 -> 도로 가운데 점(/lane_points), 마커 위치(/marker) 발행. 단위 cm, 바퀴 축 기준
   스페이스 = 출발/정지,  z = 가운데 맞추기,  s = 화면 저장,  q = 종료"""
import json
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.expanduser('~/face_cam'))
import lane                               # 차선 인식은 ~/face_cam/lane.py 를 그대로 사용
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

# 차선을 촘촘하게 읽도록 스캔 라인을 10개로 늘림
lane.SCAN_RATIOS = [0.52 + 0.05 * k for k in range(10)]
# 카메라를 낮추면 가까운 노란 선이 빛에 하얗게 찍히므로 채도 하한을 30 -> 12 로 낮춤
lane.YELLOW_LOWER = np.array([8, 12, 120])
lane.YELLOW_UPPER = np.array([40, 255, 255])
CAMERA = os.path.expanduser('~/face_cam/camera.json')     # z 키로 잰 카메라 각도 저장


class Camera(object):
    """화면에서 도로 폭 = k * (세로 위치 - y0). 이 두 값으로 카메라 높이와 각도를 계산"""
    def __init__(self, k=1.149, y0=-95.0):
        self.k, self.y0 = k, y0
        t = math.atan((240 - y0) / 550.0)
        self.c, self.s = math.cos(t), math.sin(t)
        lane.LANE_WIDTH = [k * (480 * q - y0) for q in lane.SCAN_RATIOS]

    def depth(self, v):
        """화면 세로 위치 -> 바닥까지 앞 거리 (도로 폭 = 1 기준)"""
        d = (v - 240) / 550.0
        return self.c / self.k * (self.c - self.s * d) / (self.s + self.c * d)


def measure(img):
    """직선 도로에서 양쪽 선에 직선을 맞춰 (k, y0) 계산. 믿기 어려우면 None"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lane.YELLOW_LOWER, lane.YELLOW_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    pts = {-1: [], 1: []}
    for y in range(270, 478, 6):
        row = hsv[y, :, 2].astype(int)
        for a, b in lane.find_segments(mask[y]):
            side = lane.line_side((a, b), row) if b - a < 100 else None
            if side in pts:
                pts[side].append((y, (a + b) / 2.0))
    fit = []
    for side in (-1, 1):
        q = np.array(pts[side])
        if len(q) < 8:
            return None
        m = np.polyfit(q[:, 0], q[:, 1], 1)
        good = np.abs(q[:, 1] - np.polyval(m, q[:, 0])) < 6
        if good.sum() < 8:
            return None
        m = np.polyfit(q[good, 0], q[good, 1], 1)
        if np.abs(q[good, 1] - np.polyval(m, q[good, 0])).max() > 3.5:
            return None                       # 곧지 않음 = 커브
        fit.append(m)
    k = fit[1][0] - fit[0][0]
    y0 = -(fit[1][1] - fit[0][1]) / k if k > 0.3 else 999
    return (float(k), float(y0)) if 0.6 < k < 2.2 and -350 < y0 < 120 else None


TOP = 236                                 # 차선은 이 줄 아래만 계산 (위쪽은 쓰지 않으므로 생략)


def find_rows(img, tracker, now):
    """차선만 빠르게 읽기. 반환: 줄별 결과, 가운데 오차"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img[TOP:], (5, 5), 0), cv2.COLOR_BGR2HSV)
    part = cv2.inRange(hsv, lane.YELLOW_LOWER, lane.YELLOW_UPPER)
    part = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask, v = np.zeros(img.shape[:2], np.uint8), np.zeros(img.shape[:2], np.uint8)
    mask[TOP:], v[TOP:] = part, hsv[:, :, 2]
    rows = tracker.find(mask, v, now)
    use = [q for q in rows if q[1] >= img.shape[0] * 0.7] or rows
    half = img.shape[1] / 2.0
    return rows, float((np.mean([q[0] for q in use]) - half) / half) if use else None


class Camera30(object):
    """카메라를 따로 계속 읽어 항상 가장 새 화면만 사용 (밀린 화면을 처리하지 않게)"""
    def __init__(self, cap):
        self.cap, self.img, self.n, self.run = cap, None, 0, True
        self.new = threading.Condition()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while self.run:
            ok, img = self.cap.read()
            if not ok or img is None:
                time.sleep(0.03)
                continue
            with self.new:
                self.img, self.n = img, self.n + 1
                self.new.notify()

    def get(self, last):
        """last 번째보다 새 화면을 기다림. 1초 동안 없으면 None"""
        with self.new:
            self.new.wait_for(lambda: self.n > last, timeout=1.0)
            return (self.img, self.n) if self.n > last else (None, last)

    def close(self):
        self.run = False
        self.thread.join(1.0)
        self.cap.release()


def find_tee(img, ground, road, far):
    """T자 찾기: 앞을 가로막는 노란 선이 길 가운데에서 왼쪽, 오른쪽으로 모두 길게 이어지면 T자
       (커브에서는 한쪽으로만 이어짐). 반환: 그 선까지의 거리(cm) 또는 None"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    mask, v = cv2.inRange(hsv, lane.YELLOW_LOWER, lane.YELLOW_UPPER), hsv[:, :, 2].astype(int)
    pts = []
    for x in range(8, img.shape[1] - 4, 12):
        on = np.concatenate(([0], (mask[:, x] > 0).astype(np.int8), [0]))
        edge = np.flatnonzero(np.diff(on))
        for a, b in list(zip(edge[::2], edge[1::2]))[::-1]:                  # 가까운 쪽부터
            if not 2 <= b - a <= 34 or b > img.shape[0] - 22 or a < 8:
                continue
            line = v[a:b, x].mean()
            if v[b + 3:b + 18, x].max() < line - 60 and v[a - 8:a, x].min() < line - 30:   # 아래는 검은 도로, 위는 검은 띠
                p = ground(x, (a + b) / 2.0)
                if p[1] < far:
                    pts.append(p)
    if len(pts) < 12:
        return None
    p = np.array(pts)
    best = None
    for i in range(0, len(p), 2):                           # 두 점을 잇는 직선 중 점이 가장 많이 올라가는 것
        for j in range(i + 5, len(p), 3):
            dx = p[j, 0] - p[i, 0]
            if abs(dx) < road * 0.5:
                continue
            m = (p[j, 1] - p[i, 1]) / dx
            if abs(m) > 0.4:
                continue
            c = p[i, 1] - m * p[i, 0]
            good = np.abs(p[:, 1] - c - m * p[:, 0]) < 0.05 * road
            if best is None or good.sum() > best[0]:
                best = (good.sum(), good)
    if best is None or best[0] < 12:
        return None
    q = p[best[1]]
    m, c = np.polyfit(q[:, 0], q[:, 1], 1)
    x = np.sort(q[:, 0])
    if x[0] > -0.72 * road or x[-1] < 0.72 * road or np.diff(x).max() > 0.3 * road:
        return None                                         # 한쪽으로만 이어지거나 끊김
    return float(c * math.cos(math.atan(m)))


def find_stop(img):
    """빨간 삼각형 안에 흰 글씨가 있으면 정지 표지판"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 110, 70), (8, 255, 255)) | cv2.inRange(hsv, (170, 110, 70), (180, 255, 255))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    out = []
    for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < 300:
            continue
        tri = cv2.minEnclosingTriangle(hull)[0]
        if area < 0.8 * tri or cv2.contourArea(c) < 0.8 * area:     # 삼각형이 아님
            continue
        inside = np.zeros(red.shape, np.uint8)
        cv2.drawContours(inside, [hull], -1, 255, -1)
        white = cv2.inRange(hsv, (0, 0, 120), (180, 110, 255))
        rate = cv2.countNonZero(cv2.bitwise_and(white, inside)) / area
        if 0.03 < rate < 0.45:
            x, y, w, h = cv2.boundingRect(hull)
            out.append(('stop', float(max(w, h)), hull.reshape(-1, 2)))
    return out


class Vision(Node):
    def __init__(self):
        super().__init__('vision_node')
        self.road = self.declare_parameter('road', 20.0).value       # 도로 폭 (cm)
        self.front = self.declare_parameter('front', 20.0).value     # 바퀴 축 ~ 화면 맨 아래 바닥 (cm)
        self.pub_e = self.create_publisher(String, '/lane_points', 1)
        self.pub_m = self.create_publisher(String, '/marker', 1)
        self.pub_l = self.create_publisher(String, '/lane_lines', 1)     # 지도용: 노란 선의 위치
        self.pub_r = self.create_publisher(Bool, '/run', 1)
        self.state = 'WAIT'
        self.create_subscription(String, '/drive_state', self.on_state, 1)
        self.offset = lane.CENTER_OFFSET
        self.pub_t = self.create_publisher(String, '/tee', 1)            # T자 가운데까지의 거리 (cm)
        try:
            self.set_camera(*json.load(open(CAMERA)))
            print('저장된 카메라 보정 사용 (k %.2f, y0 %.0f)' % (self.cam.k, self.cam.y0), flush=True)
        except (OSError, ValueError, TypeError):
            self.set_camera()

    def set_camera(self, *value):
        self.cam = Camera(*value)
        self.lane = lane.OuterLane()

    def calibrate(self, img):
        """z 키: 직선 도로 가운데에서 카메라 각도와 가운데를 다시 잼"""
        got = measure(img)
        if got:
            self.set_camera(*got)
            with open(CAMERA, 'w') as f:
                json.dump(got, f)
            print('카메라 보정 완료 (k %.2f, y0 %.0f)' % got, flush=True)
        else:
            print('카메라 보정은 못 했습니다. 양쪽 선이 다 보이는 직선에서 z 를 다시 누르세요.', flush=True)
        raw = find_rows(img, lane.OuterLane(), time.time())[1]
        if raw is not None:
            self.offset = raw
            print('가운데 보정: %.2f' % raw, flush=True)

    def on_state(self, msg):
        self.state = msg.data

    def ground(self, u, v):
        """화면 점 -> 바퀴 축 기준 (오른쪽 cm, 앞쪽 cm)"""
        return ((u - 320 * (1 + self.offset)) * self.road / (self.cam.k * (v - self.cam.y0)),
                self.front + self.road * (self.cam.depth(v) - self.cam.depth(480.0)))

    def centers(self, rows):
        """왼쪽/오른쪽 선에서 직각으로 도로 폭의 절반만큼 안쪽 = 도로 가운데"""
        out = []
        for k, sign in ((2, 1), (3, -1)):
            p = [self.ground(q[k], q[1]) for q in rows if q[k] is not None]
            for i in range(len(p)):
                a, b = p[max(0, i - 2)], p[min(len(p) - 1, i + 2)]
                tx, ty = b[0] - a[0], b[1] - a[1]
                n = math.hypot(tx, ty)
                if n > 0.5:
                    out.append((p[i][0] + sign * ty / n * self.road / 2, p[i][1] - sign * tx / n * self.road / 2))
        return out

    def look(self, img, now, draw=True):
        """한 장 처리. 반환: 표시용 화면(draw 일 때만), 보정 전 오차"""
        rows, raw = find_rows(img, self.lane, now)
        self.pub_e.publish(String(data=' '.join('%.1f,%.1f' % c for c in self.centers(rows))))
        lines = [self.ground(q[k], q[1]) for q in rows for k in (2, 3) if q[k] is not None]
        self.pub_l.publish(String(data=' '.join('%.1f,%.1f' % c for c in lines)))
        # 차선은 매번, T자와 정지 표지판은 번갈아 찾음
        self.count = getattr(self, 'count', 0) + 1
        if self.count % 2:
            marks, self.tee = [], find_tee(img, self.ground, self.road, self.front + 2.0 * self.road)
            if self.tee is not None:
                self.pub_t.publish(String(data='%.1f' % (self.tee - self.road / 2)))
        else:
            marks = self.stop = find_stop(img)
        if marks:                             # 보이는 마커를 모두 보냄. 예: 'right:-3.1,28.0 left:4.0,27.5'
            best = dict((n, q) for n, _, q in sorted(marks, key=lambda m: m[1]))
            self.pub_m.publish(String(data=' '.join('%s:%.1f,%.1f' % ((n,) + self.ground(*q.mean(0))) for n, q in best.items())))
        if not draw:
            return None, raw
        view = img.copy()
        for _, y, l, r in rows:
            for x, c in ((l, (255, 0, 0)), (r, (0, 255, 0))):
                if x is not None:
                    cv2.circle(view, (int(x), y), 6, c, -1)
        for name, size, pts in getattr(self, 'stop', []):
            cv2.polylines(view, [pts.reshape(-1, 1, 2)], True, (0, 0, 255) if name == 'stop' else (255, 0, 255), 3)
            x, y = pts.min(0)
            cv2.putText(view, '%s %d' % (name.upper(), size), (int(x), max(20, int(y) - 8)), 0, 0.8, (255, 0, 255), 2)
        text = '%s   %s   %.0f fps' % (self.state, 'NO LANE' if raw is None else 'error %+.2f' % (raw - self.offset),
                                       getattr(self, 'fps', 0))
        for c, w in (((0, 0, 0), 5), ((0, 255, 0), 2)):
            cv2.putText(view, text, (10, 32), 0, 0.8, c, w)
            if getattr(self, 'tee', None) is not None:
                cv2.putText(view, 'T-ROAD %.0f cm' % (self.tee - self.road / 2), (10, 64), 0, 0.8, c, w)
        return view, raw


def main():
    rclpy.init()
    node, win = Vision(), 'Marker Drive'
    cam = Camera30(lane.open_cam()[0])
    cv2.namedWindow(win)
    print('영상 창을 클릭하고 스페이스 = 출발/정지, z = 가운데 맞추기, q = 종료', flush=True)
    n, last, node.fps, shown, told = 0, time.time(), 0.0, 0.0, time.time()
    try:
        while rclpy.ok():
            img, n = cam.get(n)
            if img is None:
                print('카메라 연결이 끊겼습니다.', flush=True)
                break
            now = time.time()
            node.fps = 0.9 * node.fps + 0.1 / max(now - last, 0.001)
            last = now
            draw = now - shown > 0.12         # 화면 표시는 1초에 8번만 (원격 데스크톱이 느려지지 않게)
            view, raw = node.look(img, now, draw)
            rclpy.spin_once(node, timeout_sec=0)
            if now - told > 10 and node.state.startswith('RUN'):
                told = now
                print('인식 속도: 1초에 %.0f번' % node.fps, flush=True)
            if not draw:
                continue
            shown = now
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(' '):
                node.pub_r.publish(Bool(data=not node.state.startswith('RUN')))
            elif key == ord('z') and raw is not None and not node.state.startswith('RUN'):
                node.calibrate(img)
            elif key == ord('s'):
                path = os.path.expanduser(time.strftime('~/marker_ws/view_%H%M%S.png'))
                cv2.imwrite(path, view)
                print('저장:', path, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub_r.publish(Bool(data=False))
            time.sleep(0.2)
        cam.close()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()

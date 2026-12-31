# -*- coding: utf-8 -*-
"""지도 노드: 코스 지도 위에 차의 위치(/car_pose)를 실시간으로 표시. 모터는 쓰지 않음
   발행: /map (OccupancyGrid), /path (Path), /map_markers (MarkerArray), /tf
   지도 창에서 r = 차를 출발점으로, 클릭 = 차를 그 자리로, s = 지도 저장"""
import array
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

try:
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav_msgs.msg import OccupancyGrid, Path
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker, MarkerArray
    STANDARD = True
except Exception as e:
    print('[주의] ROS 지도 메시지를 못 불러와 지도 창만 표시합니다: %s' % e, flush=True)
    STANDARD = False

COLORS = {'stop': (0, 0, 255)}
SIDES = {'school': 'left', 'home': 'right'}


def wrap(deg):
    return (deg + 180) % 360 - 180


class RoadMap(object):
    """선생님이 주신 코스를 미리 그려 두고, 그 위에서 차의 위치를 계산
       좌표(cm): 그림에서 오른쪽이 x, 위쪽이 y. 방향(도): 위 = 0, 오른쪽 = 90"""
    def __init__(self, road, front, tile, start):
        self.road, self.front, self.begin = road, front, start
        p = tile if tile > 0 else 1.92 * road               # 코스 한 칸의 길이
        self.tee = (3 * p, -p)
        main = [(1.5 * p, 0), (0, 0), (0, -2 * p), (p, -2 * p), (p, -p), self.tee]
        self.main = self.smooth(main, road * 0.68)
        self.ends = {'right': (3 * p, -2.5 * p), 'left': (3 * p, 0.5 * p)}
        self.routes = dict((n, self.walk(self.main + [e])) for n, e in self.ends.items())
        self.middle = len(self.walk(self.main))             # 경로에서 T자 가운데의 순번
        m = road / 2 + 14
        self.box = (-m, -2.5 * p - 14, 3 * p + m + 34, 0.5 * p + 14)
        x = 3 * p + road / 2 + 24                           # 목적지 그림의 가운데
        self.spots = {'school': (x, 0.5 * p - 13), 'home': (x, -2.5 * p + 13)}
        self.goal = None
        self.reset()

    @staticmethod
    def smooth(q, rad):
        """꺾이는 곳을 둥글게"""
        out = [q[0]]
        for a, b, c in zip(q, q[1:], q[2:]):
            u = [(b[k] - a[k]) / math.hypot(b[0] - a[0], b[1] - a[1]) for k in (0, 1)]
            w = [(c[k] - b[k]) / math.hypot(c[0] - b[0], c[1] - b[1]) for k in (0, 1)]
            for t in np.linspace(0, math.pi / 2, 16):
                out.append(tuple(b[k] - u[k] * rad + w[k] * rad - w[k] * rad * math.cos(t) + u[k] * rad * math.sin(t) for k in (0, 1)))
        return out + [q[-1]]

    @staticmethod
    def walk(q):
        """1cm 간격의 점으로 바꿈: (x, y, 방향)"""
        out = []
        for a, b in zip(q, q[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            for k in range(max(1, int(round(d)))):
                t = k / max(1.0, round(d))
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))))
        return np.array(out)

    def reset(self):
        self.put(int(self.begin))

    def put(self, k, side='right'):
        """경로의 k 번째 점에 차를 놓음"""
        self.side, self.k, self.turned = side, k, k > self.middle
        self.pose = tuple(float(v) for v in self.routes[side][k])
        self.raw, self.trail, self.marks, self.when, self.spin = None, [self.pose], {}, 0.0, 0.0

    def click(self, x, y):
        """지도를 누른 곳에서 가장 가까운 도로 위에 차를 놓음"""
        best = min(((np.hypot(q[:, 0] - x, q[:, 1] - y).min(), n) for n, q in self.routes.items()))
        if best[0] > self.road:
            return False
        q = self.routes[best[1]]
        self.put(int(np.hypot(q[:, 0] - x, q[:, 1] - y).argmin()), best[1])
        return True

    def tee_left(self):
        """T자 가운데까지 길을 따라 남은 거리 (cm)"""
        q = self.routes[self.side][self.k]
        t = math.radians(q[2])
        return self.middle - self.k - ((self.pose[0] - q[0]) * math.sin(t) + (self.pose[1] - q[1]) * math.cos(t))

    def spot_at(self, x, y):
        return next((n for n, (a, b) in self.spots.items() if abs(x - a) < 14 and abs(y - b) < 15), None)

    def at_tee(self, side):
        """T자에서 돌기 시작 = 지금 위치가 정확히 T자 가운데"""
        if not self.turned:
            self.side, self.turned, self.k = side, True, self.middle
            self.pose = (self.tee[0], self.tee[1], self.pose[2])
            self.trail.append(self.pose)

    def set_pose(self, x, y, deg, now):
        """엔코더의 변화량만큼 움직인 뒤, 도로 가운데 쪽으로 조금씩 당겨 오차가 쌓이지 않게 함"""
        if self.raw is None:
            self.raw, self.when = (x, y, deg), now
            return
        dx, dy, turn = x - self.raw[0], y - self.raw[1], deg - self.raw[2]
        a = math.radians(self.raw[2])                       # 차가 보던 방향으로 간 거리
        go = dx * math.sin(a) + dy * math.cos(a)
        self.spin = 0.6 * self.spin + 0.4 * min(400.0, abs(turn) / max(now - self.when, 0.005))
        self.raw, self.when = (x, y, deg), now
        h = self.pose[2] + turn
        m = math.radians(self.pose[2] + turn / 2)
        px, py = self.pose[0] + go * math.sin(m), self.pose[1] + go * math.cos(m)
        q = self.routes[self.side]
        lo, hi = max(0, self.k - 6), min(len(q) if self.turned else self.middle, self.k + 16)
        self.k = lo + int(np.hypot(q[lo:hi, 0] - px, q[lo:hi, 1] - py).argmin())
        if self.spin < 60 and abs(go) > 0:
            cx, cy, ch = q[self.k]
            t = math.radians(ch)
            off = (px - cx) * math.cos(t) - (py - cy) * math.sin(t)          # 길 가운데에서 옆으로 벗어난 정도
            pull = min(0.5, 0.10 * abs(go))
            px, py = px - pull * off * math.cos(t), py + pull * off * math.sin(t)
            h += min(0.4, 0.06 * abs(go)) * wrap(ch - h)
        self.pose = (px, py, h)
        if math.hypot(px - self.trail[-1][0], py - self.trail[-1][1]) > 0.7:
            self.trail.append(self.pose)

    def world(self, u, v):
        x, y, deg = self.pose
        a = math.radians(deg)
        return x + u * math.cos(a) + v * math.sin(a), y - u * math.sin(a) + v * math.cos(a)

    def add_marks(self, seen):
        if self.spin > 40:
            return
        for name, (u, v) in seen.items():
            if v < self.front + self.road:
                q = self.marks.setdefault(name, [])
                q.append(self.world(u, v))
                del q[:-40]

    def mark_points(self):
        return dict((n, (float(np.median([p[0] for p in q])), float(np.median([p[1] for p in q]))))
                    for n, q in self.marks.items() if len(q) >= 3)

    # --- 그리기
    def lines(self):
        return [self.main, [self.ends['left'], self.ends['right']]]

    def base(self, z):
        """코스 배경 (한 번만 그림)"""
        x0, y0, x1, y1 = self.box
        view = np.full((int((y1 - y0) * z), int((x1 - x0) * z), 3), (250, 240, 238), np.uint8)
        big = 3                                             # 크게 그린 뒤 줄여 매끈하게
        view = cv2.resize(view, None, fx=big, fy=big, interpolation=cv2.INTER_NEAREST)
        s = z * big
        for color, wide in (((60, 40, 36), self.road + 2.2), ((60, 200, 215), self.road + 0.9), ((60, 40, 36), self.road - 0.3)):
            mask = np.zeros(view.shape[:2], np.uint8)
            for q in self.lines():
                cv2.polylines(mask, [np.array([((x - x0) * s, (y1 - y) * s) for x, y in q], np.int32)], False, 255, int(wide * s))
            # T자 안쪽 모서리를 둥글게 하고, 길 끝은 반듯하게 자름
            c = int(self.road * 0.4 * s) | 1
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))
            mask[:, int((self.main[0][0] - x0) * s):int((self.tee[0] - self.road * 0.8 - x0) * s)] &= self.keep(mask, s, x0, y1)
            mask[:int((y1 - self.ends['left'][1]) * s)] = 0
            mask[int((y1 - self.ends['right'][1]) * s):] = 0
            view[mask > 0] = color
        for q in self.lines():
            cv2.polylines(view, [np.array([((x - x0) * s, (y1 - y) * s) for x, y in q], np.int32)], False, (60, 200, 215), int(1.4 * s), cv2.LINE_AA)
        return cv2.resize(view, None, fx=1.0 / big, fy=1.0 / big, interpolation=cv2.INTER_AREA)

    def keep(self, mask, s, x0, y1):
        """출발 쪽 길 끝의 둥근 부분만 지우는 마스크"""
        a, b = int((self.main[0][0] - x0) * s), int((self.tee[0] - self.road * 0.8 - x0) * s)
        part = np.full((mask.shape[0], b - a), 255, np.uint8)
        part[:int((y1 + self.road * 0.8) * s)] = 0
        return part

    def house(self, view, px, z, name, chosen):
        """학교(깃발)와 집(굴뚝) 그림. 고른 곳은 파란 테두리"""
        a, b = self.spots[name]

        def box(x0, y0, x1, y1, color):
            cv2.rectangle(view, px(a + x0, b + y1), px(a + x1, b + y0), color, -1, cv2.LINE_AA)

        def poly(points, color):
            cv2.fillPoly(view, [np.array([px(a + x, b + y) for x, y in points], np.int32)], color, cv2.LINE_AA)
        box(-13, -13, 13, 13, (255, 255, 255))
        cv2.rectangle(view, px(a - 13, b + 13), px(a + 13, b - 13), (240, 120, 30) if chosen else (190, 185, 180), 4 if chosen else 1, cv2.LINE_AA)
        if name == 'school':
            box(-10, -6, 10, 2, (215, 190, 150))
            box(-4, -6, 4, 5, (235, 215, 180))
            poly([(-5, 5), (0, 9), (5, 5)], (70, 70, 200))
            box(-0.3, 8, 0.3, 12, (90, 90, 90))
            box(0.3, 9.6, 4, 12, (60, 60, 220))
            box(-1.6, -6, 1.6, -1, (120, 90, 60))
            for x in (-8.5, 5.9):
                box(x, -3, x + 2.6, 0, (250, 235, 200))
        else:
            box(4, 3, 6.5, 9, (110, 110, 190))
            box(-7, -6, 7, 3, (200, 225, 245))
            poly([(-9.5, 2.5), (0, 10), (9.5, 2.5)], (150, 90, 200))
            box(-1.8, -6, 1.8, 0, (110, 80, 140))
            box(3, -2.5, 5.6, 0.5, (240, 210, 150))
        w = cv2.getTextSize(name.upper(), 0, 0.5, 1)[0][0]
        p = px(a, b - 11.5)
        cv2.putText(view, name.upper(), (p[0] - w // 2, p[1]), 0, 0.5, (60, 50, 50), 1, cv2.LINE_AA)

    def draw(self, state, dist, width=820):
        x0, y0, x1, y1 = self.box
        z = width / (x1 - x0)
        if getattr(self, 'back', None) is None:
            self.back = self.base(z)
        self.z = z
        view = np.full((self.back.shape[0] + 60, self.back.shape[1], 3), 40, np.uint8)
        view[60:] = self.back

        def px(x, y):
            return int((x - x0) * z), int(60 + (y1 - y) * z)
        for name in self.spots:
            self.house(view, px, z, name, name == self.goal)
        if self.goal:                                       # 목적지까지의 길
            q = self.routes[SIDES[self.goal]]
            cv2.polylines(view, [np.array([px(*p[:2]) for p in q[min(self.k, len(q) - 1):-8]], np.int32)], False, (255, 170, 60), max(3, int(1.6 * z)), cv2.LINE_AA)
        if len(self.trail) > 1:
            cv2.polylines(view, [np.array([px(q[0], q[1]) for q in self.trail], np.int32)], False, (90, 230, 90), max(3, int(1.6 * z)), cv2.LINE_AA)
        for name, q in self.mark_points().items():
            p, m = px(*q), max(7, int(2.3 * z))
            cv2.rectangle(view, (p[0] - m, p[1] - m), (p[0] + m, p[1] + m), (255, 255, 255), -1)
            cv2.rectangle(view, (p[0] - m + 3, p[1] - m + 3), (p[0] + m - 3, p[1] + m - 3), COLORS[name], -1)
            cv2.putText(view, name.upper(), (p[0] + m + 4, p[1] + 5), 0, 0.5, COLORS[name], 2, cv2.LINE_AA)
        x, y, deg = self.pose
        a = math.radians(deg)
        shape = [(0, 8), (5.5, -5), (-5.5, -5)]             # 차 = 삼각형, 뾰족한 쪽이 앞
        pts = np.array([px(x + u * math.cos(a) + v * math.sin(a), y - u * math.sin(a) + v * math.cos(a)) for u, v in shape], np.int32)
        cv2.fillPoly(view, [pts], (130, 70, 235), cv2.LINE_AA)
        cv2.polylines(view, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(view, state, (10, 24), 0, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(view, 'x %.0f  y %.0f cm   dir %.0f deg   dist %.0f cm' % (x, y, wrap(deg), dist), (10, 48), 0, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return view


def pairs(text):
    return [tuple(map(float, q.split(','))) for q in text.split()]


class MapNode(Node):
    def __init__(self):
        super().__init__('map_node')
        road = self.declare_parameter('road', 20.0).value
        front = self.declare_parameter('front', 20.0).value
        tile = self.declare_parameter('tile', -1.0).value           # 코스 한 칸 길이 (cm). 음수면 도로 폭 x 1.92
        start = self.declare_parameter('start', 10.0).value         # 출발할 때 길 끝에서 바퀴 축까지 (cm)
        self.map, self.run, self.dist, self.state = RoadMap(road, front, tile, start), None, 0.0, 'WAIT'
        self.create_subscription(String, '/car_pose', self.on_pose, 5)
        self.create_subscription(String, '/marker', self.on_marker, 5)
        self.create_subscription(String, '/drive_state', self.on_state, 1)
        self.pub_left = self.create_publisher(String, '/tee_left', 1)       # T자까지 남은 거리
        self.pub_pose = self.create_publisher(String, '/map_pose', 1)       # 지도 위의 위치
        self.pub_shape = self.create_publisher(String, '/map_shape', 1)
        self.pub_go = self.create_publisher(String, '/go_to', 1)
        self.create_subscription(String, '/goal_state', self.on_goal, 1)
        self.create_timer(1.0, self.send_shape)
        self.placed = False
        self.pub_reset = self.create_publisher(Bool, '/map_reset', 1)
        if STANDARD:
            keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub_map = self.create_publisher(OccupancyGrid, '/map', keep)
            self.pub_path = self.create_publisher(Path, '/path', 1)
            self.pub_marks = self.create_publisher(MarkerArray, '/map_markers', 1)
            self.pub_tf = self.create_publisher(TFMessage, '/tf', 10)
            self.create_timer(0.1, self.send_tf)
            self.create_timer(0.5, self.send_map)

    def on_state(self, msg):
        self.state = msg.data
        if self.state in ('RUN RIGHT', 'RUN LEFT'):
            self.map.at_tee(self.state[4:].lower())

    def on_pose(self, msg):
        x, y, deg, dist, run = map(float, msg.data.split(','))
        if run != self.run:                                 # 새 출발 -> 지도 새로 그리기
            if self.run is not None and not self.placed:
                self.map.reset()
            self.run, self.placed = run, False
            self.map.raw = None
        self.dist = dist
        self.map.set_pose(x, y, deg, time.time())
        self.pub_left.publish(String(data='%.1f,%d' % (self.map.tee_left(), run)))
        self.pub_pose.publish(String(data='%.1f,%.1f,%.1f' % self.map.pose))

    def send_shape(self):
        """웹 화면이 같은 지도를 그리도록 코스 모양을 보냄"""
        m = self.map
        self.pub_shape.publish(String(data=json.dumps({
            'road': m.road, 'box': m.box, 'spots': m.spots, 'middle': m.middle,
            'main': [[round(v, 1) for v in q] for q in m.main], 'ends': m.ends})))

    def on_marker(self, msg):
        self.map.add_marks(dict((q.split(':')[0], pairs(q.split(':')[1])[0]) for q in msg.data.split()))

    def on_goal(self, msg):
        name = msg.data.split(',')[0]
        self.map.goal = name if name in SIDES else None

    def on_click(self, event, u, v, *_):
        """지도를 누르면 그 자리에 차를 놓은 것으로 함 (멈춘 상태에서만)"""
        if event != cv2.EVENT_LBUTTONDOWN or v <= 60:
            return
        x0, _, _, y1 = self.map.box
        x, y = x0 + u / self.map.z, y1 - (v - 60) / self.map.z
        spot = self.map.spot_at(x, y)
        if spot:                                            # 학교나 집을 누르면 그곳으로 출발
            self.pub_go.publish(String(data=spot))
        elif not self.state.startswith('RUN'):
            if self.map.click(x, y):
                self.placed = True
                self.pub_reset.publish(Bool(data=True))

    # --- ROS 표준 메시지. 그림의 오른쪽이 X, 위쪽이 Y, 단위 m
    def place(self, pose, x, y, deg=0.0):
        pose.position.x, pose.position.y = x / 100.0, y / 100.0
        a = math.radians(90 - deg) / 2
        pose.orientation.z, pose.orientation.w = math.sin(a), math.cos(a)

    def send_tf(self):
        x, y, deg = self.map.pose
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = 'map', 'base_link'
        t.transform.translation.x, t.transform.translation.y = x / 100.0, y / 100.0
        a = math.radians(90 - deg) / 2
        t.transform.rotation.z, t.transform.rotation.w = math.sin(a), math.cos(a)
        self.pub_tf.publish(TFMessage(transforms=[t]))

    def send_map(self):
        now = self.get_clock().now().to_msg()
        if getattr(self, 'grid', None) is None:             # 한 칸 1cm: 도로 0, 테두리 100, 나머지 모름
            img = self.map.base(1.0)[::-1]
            dark = img.sum(2) < 330
            g = np.full(dark.shape, -1, np.int8)
            road = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            g[road > 0] = 0
            g[cv2.morphologyEx(road, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = 100
            self.grid = np.ascontiguousarray(g)
        g = self.grid
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = now, 'map'
        msg.info.resolution = 0.01
        msg.info.height, msg.info.width = int(g.shape[0]), int(g.shape[1])
        msg.info.origin.position.x = self.map.box[0] / 100.0
        msg.info.origin.position.y = self.map.box[1] / 100.0
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', g.tobytes())
        self.pub_map.publish(msg)
        path = Path()
        path.header.stamp, path.header.frame_id = now, 'map'
        for x, y, deg in self.map.trail:
            p = PoseStamped()
            p.header.frame_id = 'map'
            self.place(p.pose, x, y, deg)
            path.poses.append(p)
        self.pub_path.publish(path)
        marks = MarkerArray()
        wipe = Marker()
        wipe.header.frame_id, wipe.action = 'map', Marker.DELETEALL
        marks.markers.append(wipe)
        for k, (name, (x, y)) in enumerate(self.map.mark_points().items()):
            for kind, up in ((Marker.CUBE, 0.0), (Marker.TEXT_VIEW_FACING, 0.06)):
                m = Marker()
                m.header.stamp, m.header.frame_id = now, 'map'
                m.ns, m.id, m.type, m.action = name, 2 * k + (up > 0), kind, Marker.ADD
                self.place(m.pose, x, y)
                m.pose.position.z = up
                m.scale.x = m.scale.y = m.scale.z = 0.05
                b, g_, r_ = [c / 255.0 for c in COLORS[name]]
                m.color.r, m.color.g, m.color.b, m.color.a = r_, g_, b, 1.0
                m.text = name.upper()
                marks.markers.append(m)
        self.pub_marks.publish(marks)


def main():
    rclpy.init()
    node, win, shown = MapNode(), 'Road Map', 0.0
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, node.on_click)
    print('지도 창: 학교/집 그림을 클릭 = 그곳으로 출발, r = 차를 출발점으로, 도로를 클릭 = 차를 그 자리로 (멈춘 상태에서), s = 지도 저장', flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if time.time() - shown < 0.15:                  # 지도는 1초에 6번 정도 새로 그림
                continue
            shown = time.time()
            view = node.map.draw(node.state, node.dist)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                node.pub_reset.publish(Bool(data=True))
            elif key == ord('s'):
                path = os.path.expanduser(time.strftime('~/marker_ws/map_%H%M%S.png'))
                cv2.imwrite(path, view)
                print('지도 저장:', path, flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()

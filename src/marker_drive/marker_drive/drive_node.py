# -*- coding: utf-8 -*-
"""주행 노드: 도로 가운데 점을 기억했다가, 바퀴가 그 자리에 왔을 때 꺾음. 마커를 보면 회전/정지"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.expanduser('~/face_cam'))
import lane                               # 포트, 방향, 속도는 ~/face_cam/lane.py 값을 사용
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

WHEEL = 10.0                              # 바퀴 지름 (cm)
PLACES = {'school': ('학교', 'left'), 'home': ('집', 'right')}          # 목적지와 T자에서 도는 방향


def median(v):
    v = sorted(v)
    return v[len(v) // 2]


class Mission(object):
    def __init__(self, car, p, log):
        self.car, self.p, self.log, self.state = car, p, log, 'WAIT'
        self.run = 0
        self.dest, self.left = None, None                   # 목적지, 지도로 계산한 T자까지 남은 거리
        self.reset()

    def reset(self):
        """지금 자리를 지도의 출발점(0, 0)으로"""
        self.left = None
        self.x = self.y = self.a = self.s = 0.0             # 출발점 기준 위치(cm), 방향(rad, 오른쪽이 +), 달린 거리
        self.passed, self.tee_at = False, 0.0               # T자를 지났는지, 지난 뒤 달린 거리의 기준
        self.run += 1                                       # 번호가 바뀌면 지도 노드가 지도를 새로 그림

    def start(self, now):
        if self.state == 'DONE':                            # 미션을 끝낸 뒤 다시 출발하면 새 지도, 잠시 멈춤이면 이어서
            self.reset()
        self.state, self.t0 = 'RUN LANE', now
        self.d = self.wheels()
        self.path, self.fresh, self.curve = [], self.s, 0.0    # 기억한 도로 가운데 점들
        self.boost = getattr(self, 'boost', [5.0, 5.0])     # 바퀴마다 마찰을 이기려고 더 주는 힘 (달리며 스스로 맞춤)
        self.enc, self.still = [], [now, now]
        self.goal = self.turn = self.hunt = self.ending = None
        self.mute, self.hits = 0.0, [None, 0, 0.0]
        self.log('출발')

    def halt(self, why, state='STOP'):
        self.state = state
        self.car.stop()
        self.log('정지: ' + why)

    def wheels(self):
        d = self.car.degrees()
        return [lane.LEFT_SIGN * d[0] * math.pi * WHEEL / 360, lane.RIGHT_SIGN * d[1] * math.pi * WHEEL / 360]

    def move(self):
        """엔코더로 현재 위치와 방향 계산"""
        d = self.wheels()
        l, r = d[0] - self.d[0], d[1] - self.d[1]
        self.d = d
        mid, da = (l + r) / 2, (l - r) / self.p['track']
        self.x += mid * math.sin(self.a + da / 2)
        self.y += mid * math.cos(self.a + da / 2)
        self.a += da
        self.s += mid

    def world(self, u, v):
        return (self.x + u * math.cos(self.a) + v * math.sin(self.a), self.y - u * math.sin(self.a) + v * math.cos(self.a))

    def local(self, q):
        dx, dy = q[0] - self.x, q[1] - self.y
        return dx * math.cos(self.a) - dy * math.sin(self.a), dx * math.sin(self.a) + dy * math.cos(self.a)

    def markers(self, now, seen):
        """정지 표지판. seen = {'stop': (오른쪽 cm, 앞 cm)}"""
        if not self.state.startswith('RUN') or self.turn or self.goal or 'stop' not in seen:
            return
        if self.ending:                                     # 가까워질수록 정확하므로 표지판 위치를 계속 고침
            self.ending[0] = self.world(*seen['stop'])
            return
        if abs(seen['stop'][0]) > self.p['road'] * 0.6 or not self.steady('stop', now):
            return
        # 표지판 위치를 기억하고 거기까지 달림. 화면에서 사라져도 멈춤 (늦어도 정한 시간 안에)
        self.ending, self.hunt = [self.world(*seen['stop']), now + 1.5 + seen['stop'][1] / 5.0], None
        self.log('정지 표지판 확인: %.0fcm 앞 -> 바퀴가 표지판 %.0fcm 앞에 오면 정지' % (seen['stop'][1], self.p['stop_at']))

    def steady(self, name, now):
        """같은 것이 3번 이어서 보였는지"""
        same = self.hits[0] == name and now - self.hits[2] < 0.5
        self.hits = [name, self.hits[1] + 1 if same else 1, now]
        return self.hits[1] >= 3

    def tee(self, now, ahead):
        """T자 가운데가 ahead cm 앞에 보임"""
        if not self.state.startswith('RUN') or self.turn or self.passed or self.ending:
            return
        if self.goal:                                       # 가까워질수록 정확하므로 거리를 계속 고침
            self.aim(self.world(0.0, ahead))
        elif 3 < ahead < self.p['front'] + self.p['road'] * 1.3 and self.steady('tee', now):
            self.goal, self.hunt = self.axis(ahead - self.p['road'] * 0.75), None
            self.aim(self.world(0.0, ahead))
            self.log('T자 확인: %.0fcm 앞, 목적지 %s' % (ahead, PLACES.get(self.dest, ('없음',))[0]))

    def begin_turn(self, now, direction):
        side = PLACES[self.dest][1]
        self.turn = {'side': 1 if side == 'right' else -1, 'zero': direction, 't': now, 'power': 18, 'mark': (now, self.a)}
        self.goal, self.passed, self.tee_at, self.state = None, True, self.s, 'RUN ' + side.upper()
        self.log('T자 가운데 도착: %s 쪽으로 회전' % PLACES[self.dest][0])
        return self.do_turn(now)

    def axis(self, ahead):
        """마커 앞까지의 도로 가운데 점들에 직선을 맞춤 -> T자로 들어가는 길의 중심선과 방향"""
        q = [self.local(z) for z in self.path]
        q = [(u, v) for u, v in q if 6 < v < ahead - 1 and abs(u) < self.p['road'] * 0.4]
        u0, slope = 0.0, 0.0
        if len(q) >= 12:
            for _ in range(3):                              # 멀리 벗어난 점을 빼며 3번 맞춤
                mu, mv = sum(z[0] for z in q) / len(q), sum(z[1] for z in q) / len(q)
                var = sum((z[1] - mv) ** 2 for z in q)
                slope = sum((z[1] - mv) * (z[0] - mu) for z in q) / var if var > 1 else 0.0
                u0 = mu - slope * mv
                keep = [z for z in q if abs(z[0] - u0 - slope * z[1]) < 1.5]
                q = keep if len(keep) >= 12 else q
            if abs(slope) > 0.35:
                u0, slope = 0.0, 0.0
        return {'at': self.world(u0, 0.0), 'dir': self.a + math.atan(slope), 'go': 0.0}

    def aim(self, mark):
        """중심선 위에서 T자 한가운데까지의 거리"""
        g = self.goal
        along = (mark[0] - g['at'][0]) * math.sin(g['dir']) + (mark[1] - g['at'][1]) * math.cos(g['dir'])
        g['go'] = along + self.p['after']

    def step(self, now, points):
        """카메라 한 장마다 호출. points = 도로 가운데 점들 [(오른쪽, 앞)] cm"""
        if not self.state.startswith('RUN'):
            return
        self.move()
        if self.ending:
            if self.local(self.ending[0])[1] <= self.p['stop_at']:
                return self.halt('정지 표지판 도착', 'DONE')
            if now > self.ending[1]:
                return self.halt('정지 표지판 (시간이 지나 정지)', 'DONE')
        if self.turn:
            return self.do_turn(now)
        if not self.goal and not self.passed and not self.ending and self.left is not None and -10 < self.left < 1.15 * self.p['road']:
            # 여기까지 와도 카메라가 T자를 못 봤으면 지도 위치를 믿고 똑바로 들어감 (갈라지는 선을 따라가지 않게)
            self.goal, self.hunt = self.axis(self.left - self.p['road'] * 0.75), None
            self.aim(self.world(0.0, self.left))
            self.log('[주의] 카메라로 T자를 못 봐서 지도 위치로 진입합니다')
        if self.goal:                                       # 중심선을 따라 T자 한가운데까지 직진
            g = self.goal
            dx, dy = self.x - g['at'][0], self.y - g['at'][1]
            done = dx * math.sin(g['dir']) + dy * math.cos(g['dir'])
            if self.dest not in PLACES and done >= g['go'] - self.p['road'] * 0.8:
                return self.halt('목적지가 없어 T자 앞에서 기다립니다. 학교나 집을 골라 주세요')
            if done >= g['go'] - 0.5:
                return self.begin_turn(now, g['dir'])
            self.state = 'RUN TEE'
            q = done + self.p['look']                       # 중심선 위에서 조금 앞의 점을 향해 감
            u, v = self.local((g['at'][0] + q * math.sin(g['dir']), g['at'][1] + q * math.cos(g['dir'])))
            return self.go(now, max(-0.08, min(0.08, 2 * u / (u * u + v * v))))
        if self.passed and not self.ending and self.s - self.tee_at > 2.45 * self.p['road'] - self.p['stop_at']:
            return self.halt('정지 표지판을 못 봐서 지도 거리로 정지', 'DONE')
        if points:
            self.fresh = self.s
            self.path += [self.world(u, v) + (self.s,) for u, v in points]
        self.path = [q for q in self.path if self.s - q[2] < 2.5 * self.p['front'] + 20][-1500:]
        if self.hunt:
            return self.do_hunt(now, points)
        look = self.p['look']
        near = [self.local(q) for q in self.path]
        near = [(math.hypot(u, v), u, v, q[2]) for (u, v), q in zip(near, self.path) if v > 0]
        ring = [q for q in near if abs(q[0] - look) < 2.5]
        if len(ring) < 3:
            far = [q for q in near if q[0] > look]
            low = min(q[0] for q in far) if far else 0
            ring = [q for q in far if q[0] < low + 3]
        if ring:
            ring = sorted(ring, key=lambda q: -q[3])[:max(6, len(ring) // 3)]   # 최근(가까이서) 본 점이 더 정확
            u, v = median([q[1] for q in ring]), median([q[2] for q in ring])
            self.curve = max(-0.16, min(0.16, 2 * u / (u * u + v * v)))
            self.state = 'RUN LANE' if not self.ending else 'RUN STOP'
        elif not self.ending and self.s - self.fresh > self.p['front'] + 10:
            return self.do_hunt(now, points)
        else:
            self.curve *= 0.9
        self.go(now, self.curve)

    def go(self, now, curve):
        """curve = 꺾는 정도 (1/회전반지름). 엔코더로 바퀴 속도를 재서 목표 속도에 맞춤"""
        k = curve * self.p['track'] / 2
        goal = [lane.SPEED * (1 + k), lane.SPEED * (1 - k)]
        dt = min(0.2, now - self.enc[-1][0]) if self.enc else 0.0
        self.enc = [q for q in self.enc if now - q[0] < 0.3] + [(now, self.d[0], self.d[1])]
        first = self.enc[0]
        span = now - first[0]
        out = []
        for i, name in enumerate(('왼쪽', '오른쪽')):
            want = goal[i] * 0.585                          # 힘 -> 목표 속도 (cm/s)
            if span > 0.15 and abs(want) > 2:
                speed = (self.d[i] - first[1 + i]) / span
                side = 1 if want > 0 else -1
                self.boost[i] = max(-6.0, min(32.0, self.boost[i] + 2.2 * side * (want - speed) * dt))
                if abs(speed) > 1.0:
                    self.still[i] = now
                elif now - self.still[i] > 5:
                    return self.halt('%s 바퀴가 안 돕니다. 배터리와 케이블을 확인하세요.' % name)
            else:
                self.still[i] = now
            out.append(goal[i] + max(-1.0, min(1.0, goal[i] / 5.0)) * self.boost[i])
        self.car.drive(*out)

    def spin(self, now, s):
        """제자리 회전. 안 돌면 힘을 올림"""
        if now - s['mark'][0] > 0.4:
            if abs(self.a - s['mark'][1]) < 0.07:
                s['power'] += 4
                self.car.stop()
            s['mark'] = (now, self.a)
        if s['power'] > 50:
            return self.halt('바퀴가 안 돌아서 회전할 수 없음')
        self.car.drive(s['side'] * s['power'], -s['side'] * s['power'])

    def do_turn(self, now):
        s = self.turn
        if s['side'] * math.degrees(self.a - s['zero']) >= self.p['turn_deg'] - 6:   # 미끄러지는 만큼 먼저 멈춤
            self.car.stop()
            self.log('회전 끝')
            self.turn, self.enc, self.path, self.curve, self.still = None, [], [], 0.0, [now, now]
            self.fresh, self.mute, self.hits = self.s, now + 3.0, [None, 0, 0.0]
        elif now - s['t'] > 8:
            self.halt('회전이 끝나지 않음')
        else:
            self.spin(now, s)

    def do_hunt(self, now, points):
        if self.hunt is None:
            self.log('선을 놓침: 좌우로 찾는 중...')
            self.state = 'RUN SEARCH'
            self.hunt = {'t': now, 'zero': self.a, 'side': 1 if self.curve > 0 else -1, 'n': 0, 'found': 0,
                         'power': lane.SEARCH_SPEED, 'mark': (now, self.a)}
        h = self.hunt
        h['found'] = h['found'] + 1 if points else 0
        limit = lane.SEARCH_ANGLES[min(h['n'] // 2, len(lane.SEARCH_ANGLES) - 1)]
        if h['side'] * math.degrees(self.a - h['zero']) >= limit:
            h['side'], h['n'], h['mark'] = -h['side'], h['n'] + 1, (now, self.a)
        if h['found'] >= 3:
            self.log('선을 다시 찾음')
            self.hunt, self.enc, self.still = None, [], [now, now]
        elif now - h['t'] > lane.SEARCH_TIME:
            self.halt('%d초 동안 선을 못 찾음' % lane.SEARCH_TIME)
        else:
            self.spin(now, h)


class Drive(Node):
    def __init__(self):
        super().__init__('drive_node')
        names = (('road', 20.0), ('front', 20.0), ('track', 12.0), ('look', 9.0), ('after', 0.0),
                 ('turn_deg', 90.0), ('stop_at', 5.0))
        p = dict((n, self.declare_parameter(n, v).value) for n, v in names)
        print('설정:', p, flush=True)
        self.pub = self.create_publisher(String, '/drive_state', 1)
        self.pub_p = self.create_publisher(String, '/car_pose', 5)       # 지도용: 차의 위치
        print('모터 연결 중...', flush=True)
        self.m = Mission(lane.Car(), p, lambda s: print(s, flush=True))
        print('모터 연결 완료. 영상 창에서 스페이스를 누르면 출발합니다.', flush=True)
        self.heard, self.bad = time.time(), 0
        self.create_subscription(String, '/lane_points', self.on_lane, 1)
        self.create_subscription(String, '/marker', self.on_marker, 1)
        self.create_subscription(Bool, '/run', self.on_run, 1)
        self.create_subscription(Bool, '/map_reset', self.on_reset, 1)
        self.create_subscription(Bool, '/emergency_stop', self.on_emergency, 5)
        self.create_subscription(String, '/set_speed', self.on_speed, 1)
        self.create_subscription(String, '/tee', lambda m: self.safe(self.m.tee, time.time(), float(m.data)), 1)
        self.create_subscription(String, '/tee_left', self.on_left, 1)
        self.create_subscription(String, '/goal', lambda m: self.set_goal(m.data), 1)       # 목적지만 정함
        self.create_subscription(String, '/go_to', self.on_go, 1)                           # 목적지를 정하고 출발
        self.pub_g = self.create_publisher(String, '/goal_state', 1)
        self.pub_v = self.create_publisher(String, '/speed_setting', 1)
        self.create_timer(0.1, self.watch)

    def safe(self, func, *args):
        """빌드햇 응답 오류가 3번 이어지면 정지"""
        try:
            func(*args)
            self.bad = 0
        except Exception as e:
            self.bad += 1
            print('[빌드햇 오류 %d] %s' % (self.bad, e), flush=True)
            if self.bad >= 3:
                self.m.state = 'STOP'
                self.quiet_stop()

    def quiet_stop(self):
        for _ in range(3):
            try:
                return self.m.car.stop()
            except Exception:
                time.sleep(0.1)
        print('[주의] 모터를 못 멈췄습니다. 빌드햇 전원을 끄세요!', flush=True)

    def on_lane(self, msg):
        self.heard = time.time()
        self.safe(self.m.step, self.heard, [tuple(map(float, q.split(','))) for q in msg.data.split()])
        self.send_pose()

    def send_pose(self):
        """'오른쪽cm,앞cm,방향도,달린거리cm,지도번호'"""
        m = self.m
        self.pub_p.publish(String(data='%.2f,%.2f,%.2f,%.1f,%d' % (m.x, m.y, math.degrees(m.a), m.s, m.run)))

    def on_reset(self, msg):
        if self.m.state.startswith('RUN'):
            print('달리는 중에는 지도를 지울 수 없습니다. 먼저 멈추세요.', flush=True)
        else:
            self.m.reset()
            self.send_pose()
            print('지도 초기화: 지금 자리가 출발점입니다.', flush=True)

    def on_marker(self, msg):
        seen = dict((q.split(':')[0], tuple(map(float, q.split(':')[1].split(',')))) for q in msg.data.split())
        self.safe(self.m.markers, time.time(), seen)

    def on_run(self, msg):
        if msg.data and not self.m.state.startswith('RUN'):
            try:
                self.m.start(time.time())
            except Exception as e:
                self.m.state = 'STOP'
                self.quiet_stop()
                print('[출발 실패] %s' % e, flush=True)
        elif not msg.data and self.m.state.startswith('RUN'):
            self.safe(self.m.halt, '정지 명령')

    def on_left(self, msg):
        left, run = msg.data.split(',')
        self.m.left = float(left) if int(run) == self.m.run else None

    def set_goal(self, name):
        if name not in PLACES:
            return False
        if self.m.passed and self.m.state.startswith('RUN'):
            print('이미 T자를 지나서 목적지를 바꿀 수 없습니다.', flush=True)
            return False
        self.m.dest = name
        print('목적지: %s' % PLACES[name][0], flush=True)
        return True

    def on_go(self, msg):
        if self.set_goal(msg.data) and self.m.state in ('WAIT', 'STOP'):
            self.on_run(Bool(data=True))
        elif self.m.state == 'DONE':
            print('차를 출발점에 다시 놓고 출발하세요.', flush=True)

    def on_speed(self, msg):
        lane.SPEED = max(14.0, min(30.0, float(msg.data)))
        print('속도 설정: %.0f' % lane.SPEED, flush=True)

    def on_emergency(self, msg):
        """긴급 정지: 상태와 상관없이 바로 모터를 멈춤. 다시 출발 명령을 받을 때까지 멈춰 있음"""
        if msg.data:
            self.m.state = 'STOP'
            self.quiet_stop()
            self.pub.publish(String(data=self.m.state))
            print('*** 긴급 정지 ***', flush=True)

    def watch(self):
        if self.m.state.startswith('RUN') and time.time() - self.heard > 0.7:
            self.safe(self.m.halt, '카메라 영상이 끊김')
        self.pub_v.publish(String(data='%.0f' % lane.SPEED))
        self.pub_g.publish(String(data='%s,%d' % (self.m.dest or '-', self.m.passed)))
        self.pub.publish(String(data=self.m.state))


def main():
    rclpy.init()
    node = None
    try:
        node = Drive()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except IOError as e:
        print('[모터 연결 실패] %s' % e, flush=True)
    finally:
        if node:
            node.quiet_stop()
        if rclpy.ok():
            rclpy.shutdown()

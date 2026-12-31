# -*- coding: utf-8 -*-
"""차선 중앙 인식 자율주행 (Jetson + HandsON 빌드햇)
   노란색 추출 -> 도로 바깥쪽 노란 선 2개를 고름 -> 두 선의 가운데로 주행
   스페이스 = 출발/정지,  + - = 속도,  c = 다른 카메라,  s = 화면 저장
   z = 지금 위치를 도로 가운데로 맞추기 (차를 가운데에 똑바로 놓고, 정지 상태에서)
   화면 클릭 = 그 위치의 HSV 값 출력,  q 또는 Esc = 종료
   python3 lane.py --view   모터 없이 인식만 확인"""
import glob
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'lib'))
import cv2
import numpy as np

# ----------------------------
# 설정값
# ----------------------------
# 노란색 라인 검출 HSV 범위 (환경/조명에 따라 튜닝 필요)
YELLOW_LOWER = np.array([10, 30, 110])
YELLOW_UPPER = np.array([38, 255, 255])

# 검은 도로 테두리(초록): 밝기(HSV의 V)가 이 값보다 어두운 곳
ROAD_V_MAX = 130

# 스캔 라인 위치 (화면 세로 비율, 0=위, 1=아래)
SCAN_RATIOS = [0.55, 0.65, 0.75, 0.85, 0.95]

# 세그먼트(연속 밝은 구간)로 인정할 최소 폭 (픽셀)
MIN_SEGMENT_WIDTH = 5

# 바깥쪽 선 인식
LANE_WIDTH = [398, 454, 509, 565, 620]   # 스캔 라인별 도로 폭(픽셀). 두 선이 보이면 자동 보정
MATCH_DIST = 110                # 직전 위치에서 이 픽셀 안에 있으면 같은 선
RESET_TIME = 1.0                # 이 시간(초) 동안 선을 못 보면 직전 위치를 잊음
CENTER_OFFSET = 0.0             # 차가 도로 가운데일 때의 오차 (z 키로 잰 값을 적으면 됨)

# 아래는 내 차에 맞춘 값
LEFT_PORT, RIGHT_PORT = 'A', 'C'
LEFT_SIGN, RIGHT_SIGN = -1, 1
SPEED = 20                      # 기본 속도 (첫 주행용. 잘 되면 26으로)
KP = 30                         # 크면 선 쪽으로 세게 꺾음
KD = 5                          # 크면 좌우 흔들림이 줄어듦
SEARCH_SPEED = 15               # 선을 찾으려고 제자리에서 도는 힘
SEARCH_ANGLES = [30, 45, 60]    # 좌우로 둘러보는 각도. 점점 넓게
SEARCH_TIME = 15                # 이 시간(초) 동안 못 찾으면 정지
# ----------------------------


class Car(object):
    def __init__(self):
        from HandsON_BuildHat_API import SpikePI
        ser = SpikePI._SerialManager.serial

        def get_data(obj, byte):         # 응답이 없으면 무한 대기 대신 오류
            end = time.time() + 0.6
            while time.time() < end:
                ser.reset_input_buffer()
                obj._send_data(byte)
                d = ser.read(1)
                if not d:
                    continue
                if d[0] == 0x04:
                    if byte[0] >> 4 == 0x5:
                        continue
                    return d
                d += ser.read(15)
                if len(d) == 16 and SpikePI._Availability.checksum_check(d):
                    return d
            raise IOError('빌드햇 응답 없음 (전원/다른 프로그램 확인)')
        SpikePI.Motor._get_data = get_data
        hub, end = SpikePI._ModuleParent(), time.time() + 15
        while True:
            d = get_data(hub, bytes([0x5F]))
            found = [p for i, p in enumerate('ABCDEF') if d[i + 1] in (0x41, 0x30, 0x31)]
            if LEFT_PORT in found and RIGHT_PORT in found:
                break
            if time.time() > end:
                raise IOError('필요한 포트 %s, %s / 잡힌 모터 %s' % (LEFT_PORT, RIGHT_PORT, found or '없음'))
            time.sleep(0.5)
        self.left, self.right = SpikePI.Motor(LEFT_PORT), SpikePI.Motor(RIGHT_PORT)
        self.sent, self.at = None, 0.0
        self.stop()

    def drive(self, l, r):
        cmd = (int(round(LEFT_SIGN * l)), int(round(RIGHT_SIGN * r)))
        if cmd != self.sent or time.time() - self.at > 0.2:   # 같은 명령도 0.2초마다 다시 보냄
            self.sent, self.at = None, time.time()
            self.left.start(cmd[0])
            self.right.start(cmd[1])
            self.sent = cmd

    def degrees(self):
        return self.left.get_degrees_counted(), self.right.get_degrees_counted()

    def stop(self):
        self.sent = None
        try:
            self.left.stop()
        finally:
            self.right.stop()


def open_cam(after=-1):
    ids = sorted(int(re.sub(r'\D', '', p)) for p in glob.glob('/dev/video*') if re.search(r'\d$', p))
    for n in [i for i in ids if i > after] + [i for i in ids if i <= after]:
        cap = cv2.VideoCapture(n, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(10):
                ok, img = cap.read()
                if ok and img is not None:
                    print('/dev/video%d 사용 중' % n)
                    return cap, n
                time.sleep(0.1)
        cap.release()
    sys.exit('카메라를 못 찾았습니다. 카메라를 쓰는 다른 프로그램을 끄고 USB를 다시 꽂으세요.')


def find_segments(row):
    """한 줄에서 흰색(노란 선)이 이어진 구간의 [시작, 끝] 목록"""
    on = np.concatenate(([0], (row > 0).astype(np.int8), [0]))
    edge = np.flatnonzero(np.diff(on))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= MIN_SEGMENT_WIDTH]


def find_road(hsv):
    """검은 도로의 테두리 (화면 표시용)"""
    H, W = hsv.shape[:2]
    v = cv2.resize(hsv[:, :, 2], (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    dark = (v < ROAD_V_MAX).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    return [c * 2 for c in cs if cv2.contourArea(c) > dark.size * 0.02]


def line_side(seg, v):
    """선 바깥은 좁은 검은 띠 다음이 밝은 바닥, 안쪽은 넓은 검은 도로라는 점으로 좌우를 구분
       반환: None = 도로 선이 아님, -1 = 왼쪽 선, 1 = 오른쪽 선, 0 = 모름"""
    a, b = seg
    line = v[a:b].mean()
    near = [s for s in (v[max(0, a - 18):a], v[b:b + 18]) if len(s) >= 5]
    if not near or any(s.min() > line - 40 for s in near):
        return None                           # 바로 옆이 어둡지 않으면 바닥이나 다른 물건
    left, right = v[max(0, a - 60):max(0, a - 5)], v[b + 5:b + 60]
    floor = [len(s) >= 25 and np.percentile(s, 70) > line * 0.7 for s in (left, right)]
    if floor[0] != floor[1]:
        return -1 if floor[0] else 1
    if not floor[0]:                          # 한쪽이 화면 밖이면 반대쪽(넓은 도로)으로 판단
        if len(left) < 25 <= len(right):
            return -1
        if len(right) < 25 <= len(left):
            return 1
    return 0


class OuterLane(object):
    """바깥쪽 왼쪽 선과 오른쪽 선을 계속 따라가며 기억"""
    def __init__(self):
        self.width = [float(w) for w in LANE_WIDTH]
        self.prev = [None] * len(SCAN_RATIOS)      # 줄마다 직전 (왼쪽 x, 오른쪽 x)
        self.seen = 0.0

    def pick(self, i, lines, W, hint):
        """lines = [(x, 좌우)] 에서 왼쪽 선과 오른쪽 선의 x 를 고름"""
        ls, rs = [x for x, s in lines if s == -1], [x for x, s in lines if s == 1]
        prev = self.prev[i]
        if prev:
            left = min(ls, key=lambda x: abs(x - prev[0])) if ls else None
            right = min(rs, key=lambda x: abs(x - prev[1])) if rs else None
        else:
            left, right = (max(ls) if ls else None), (min(rs) if rs else None)
        if left is not None and right is not None and right - left < self.width[i] * 0.5:
            right, left = (None, left) if hint == -1 else (right, None)
        for x in [x for x, s in lines if s == 0]:  # 좌우를 모르는 선은 직전 위치로 판단
            if prev:
                dl, dr = abs(x - prev[0]), abs(x - prev[1])
                side = 0 if min(dl, dr) > MATCH_DIST else -1 if dl <= dr else 1
            elif left is None and right is None:
                side = hint or (-1 if x < W / 2 else 1)
            else:
                side = 0
            if side == -1 and left is None and (right is None or right - x > self.width[i] * 0.5):
                left = x
            elif side == 1 and right is None and (left is None or x - left > self.width[i] * 0.5):
                right = x
        return left, right

    def find(self, mask, v, now):
        """반환: [(중앙x, y, 왼쪽x, 오른쪽x)] 차와 가까운 아래쪽부터"""
        H, W = mask.shape
        if now - self.seen > RESET_TIME:
            self.prev = [None] * len(SCAN_RATIOS)
        rows, hint = [], 0
        for i in reversed(range(len(SCAN_RATIOS))):
            y = int(H * SCAN_RATIOS[i])
            line_v, lines = v[y].astype(int), []
            for a, b in find_segments(mask[y]):
                side = line_side((a, b), line_v) if b - a < W * 0.3 else None
                if side is not None:
                    lines.append(((a + b) / 2, side))
            left, right = self.pick(i, lines, W, hint)
            if left is None and right is None:
                continue
            if left is not None and right is not None:
                w = 0.8 * self.width[i] + 0.2 * (right - left)
                self.width[i] = max(LANE_WIDTH[i] * 0.75, min(LANE_WIDTH[i] * 1.25, w))
                center = (left + right) / 2
            elif left is not None:
                center, hint = left + self.width[i] / 2, -1
            else:
                center, hint = right - self.width[i] / 2, 1
            self.prev[i] = (left if left is not None else right - self.width[i],
                            right if right is not None else left + self.width[i])
            rows.append((center, y, left, right))
        if rows:
            self.seen = now
        return rows


def find_lane(img, lane, now):
    """반환: 노란 마스크, 도로 테두리, [(중앙x, y, 왼쪽x, 오른쪽x)], 오차, 각도"""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    edge = find_road(hsv)
    mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    rows = lane.find(mask, hsv[:, :, 2], now)
    if not rows:
        return mask, edge, rows, None, 0.0
    use = [q for q in rows if q[1] >= H * 0.7] or rows      # 가까운 선 위주로 (커브 안쪽으로 파고들지 않게)
    e = (np.mean([q[0] for q in use]) - W / 2) / (W / 2)
    a, b = rows[0], rows[-1]
    angle = float(np.degrees(np.arctan2(b[0] - a[0], a[1] - b[1]))) if len(rows) > 1 else 0.0
    return mask, edge, rows, float(max(-1.5, min(1.5, e))), angle


def place_windows():
    """Lane Center = 왼쪽 아래, Mask = 오른쪽 위"""
    try:
        import tkinter
        t = tkinter.Tk()
        w, h = t.winfo_screenwidth(), t.winfo_screenheight()
        t.destroy()
    except Exception:
        w, h = 1920, 1080
    cv2.moveWindow('Lane Center', int(w * 0.07), max(0, h - 620))
    cv2.moveWindow('Mask', max(0, w - 680), int(h * 0.1))


def main(on_lane=None):
    speed, car = SPEED, None
    lane, offset = OuterLane(), CENTER_OFFSET
    cap, cam = open_cam()
    if '--view' not in sys.argv:
        try:
            print('모터 연결 중...')
            car = Car()
            print('모터 연결 완료. 영상 창에서 스페이스를 누르면 출발합니다.')
        except Exception as e:
            print('[모터 연결 실패] %s\n선 인식 화면만 보여 줍니다.' % e)
    win, shot = 'Lane Center', {}

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and 'img' in shot:
            p = cv2.GaussianBlur(shot['img'], (5, 5), 0)[y:y + 1, x:x + 1]
            if p.size:
                print('(%d, %d) HSV =' % (x, y), cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[0, 0].tolist())
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, click)
    go, err, rate, seen, before, bad = False, 0.0, 0.0, 0.0, time.time(), 0
    enc, l, r, placed = None, 0, 0, False

    push = [0, 0]                             # 멈춘 바퀴에 더 주는 힘
    hunt = None                               # 선을 찾는 중이면 그 상태

    def halt(why):
        print('정지:', why)
        car.stop()
        return False
    try:
        while True:
            ok, img = cap.read()
            now = time.time()
            if not ok or img is None:
                bad += 1
                if go:
                    go = halt('카메라 영상이 끊김')
                if bad > 30:
                    print('카메라 연결이 끊겼습니다.')
                    break
                time.sleep(0.03)
                continue
            bad = 0
            shot['img'] = img
            mask, edge, rows, e, angle = find_lane(img, lane, now)
            raw = e                           # 보정 전 오차
            if e is not None:
                e -= offset
            if on_lane:
                on_lane(e, angle)
            dt, before = max(now - before, 0.01), now
            if e is not None:
                rate = 0.6 * rate + 0.4 * (e - err) / dt if now - seen < 0.3 else 0.0
                err, seen = e, now
            if not go:
                hunt = None
            elif hunt or now - seen > 0.3:    # 선을 놓침 -> 제자리에서 좌우로 둘러보기
                d = car.degrees()             # 엔코더로 차가 돈 각도 계산 (오른쪽이 +)
                head = (LEFT_SIGN * d[0] - RIGHT_SIGN * d[1]) / 2 * 10.0 / 12.0
                if hunt is None:
                    print('선을 놓침: 좌우로 찾는 중...')
                    hunt = {'t': now, 'zero': head, 'side': 1 if err > 0 else -1, 'n': 0,
                            'found': 0, 'power': SEARCH_SPEED, 'mark': (now, head)}
                hunt['found'] = hunt['found'] + 1 if len(rows) >= 2 else 0
                angles = SEARCH_ANGLES[min(hunt['n'] // 2, len(SEARCH_ANGLES) - 1)]
                if hunt['side'] * (head - hunt['zero']) >= angles:
                    hunt['side'], hunt['n'], hunt['mark'] = -hunt['side'], hunt['n'] + 1, (now, head)
                if now - hunt['mark'][0] > 0.4:              # 바퀴가 안 돌면 힘을 조금 올림
                    if abs(head - hunt['mark'][1]) < 4:
                        hunt['power'] += 4
                    hunt['mark'] = (now, head)
                if hunt['found'] >= 2:
                    print('선을 다시 찾음')
                    hunt, enc, rate = None, None, 0.0
                elif now - hunt['t'] > SEARCH_TIME:
                    go = halt('%d초 동안 선을 못 찾음' % SEARCH_TIME)
                elif hunt['power'] > 45:
                    go = halt('바퀴가 안 돌아서 선을 찾을 수 없음')
                else:
                    l, r = hunt['side'] * hunt['power'], -hunt['side'] * hunt['power']
                    car.drive(l, r)
            else:
                if e is not None:             # 선이 보이면 주행
                    base = speed * (1 - 0.5 * min(abs(err), 1))
                    turn = KP * err + KD * max(-3, min(3, rate))
                    l, r = [max(-speed, min(60, v)) for v in (base + turn, base - turn)]
                if enc is None:
                    enc = [now, car.degrees(), 0, 0, 0]
                enc[2:] = [enc[2] + abs(l), enc[3] + abs(r), enc[4] + 1]
                if now - enc[0] > 0.6:        # 완전히 멈춘 바퀴만 힘을 올려 줌
                    d = car.degrees()
                    stuck = False
                    for k, name in enumerate(('왼쪽', '오른쪽')):
                        power, moved = enc[2 + k] / enc[4], abs(d[k] - enc[1][k])
                        if moved > 8 * power * (now - enc[0]):   # 잘 돌기 시작하면 더 준 힘을 뺌
                            push[k] = 0
                        elif power > 12 and moved < 3:
                            stuck = True
                            push[k] += 5
                            print('%s 바퀴가 안 돌아 다시 출발시킴 (힘 +%d)' % (name, push[k]))
                            if go and push[k] > 45:
                                go = halt('%s 바퀴가 힘을 올려도 안 돕니다. 빌드햇 배터리와 케이블을 확인하세요.' % name)
                    enc = [now, d, 0, 0, 0]
                    if go and stuck:                  # 두 모터를 멈췄다가 새로 명령
                        car.stop()
                if go:
                    car.drive(*[v + min(1, abs(v) / 12) * (p if v > 0 else -p) for v, p in zip((l, r), push)])
            H, W = img.shape[:2]
            view = img.copy()
            cv2.drawContours(view, edge, -1, (0, 220, 0), 2)              # 도로 테두리
            for q in SCAN_RATIOS:
                cv2.line(view, (0, int(H * q)), (W, int(H * q)), (0, 0, 200), 1)
            for _, y, left, right in rows:
                if left is not None:
                    cv2.circle(view, (int(left), y), 6, (255, 0, 0), -1)   # 왼쪽 선 = 파랑
                if right is not None:
                    cv2.circle(view, (int(right), y), 6, (0, 255, 0), -1)  # 오른쪽 선 = 초록
            if len(rows) > 1:
                cv2.arrowedLine(view, (int(rows[0][0]), rows[0][1]), (int(rows[-1][0]), rows[-1][1]),
                                (200, 0, 160), 4, cv2.LINE_AA, 0, 0.2)
            state = ('SEARCH' if hunt else 'GO') if go else 'STOP' if car else 'VIEW ONLY'
            text = ['error %+.2f  angle %.1f' % (e, angle) if e is not None else 'NO LANE',
                    '%s  speed %d' % (state, speed)]
            if not car:                       # 인식만 볼 때는 각도만 표시
                text = text[:1]
            if go:
                text[1] += '   L %d  R %d' % (l, r)
            for i, s in enumerate(text):
                for c, w in (((0, 0, 0), 5), ((0, 255, 0), 2)):
                    cv2.putText(view, s, (10, 32 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, w, cv2.LINE_AA)
            cv2.imshow(win, view)
            cv2.imshow('Mask', mask)
            if not placed:
                place_windows()
                placed = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(' '):
                if go:
                    go = halt('스페이스')
                elif not car:
                    print('모터가 연결되지 않아 출발할 수 없습니다.')
                else:
                    go, enc, l, r, push = True, None, 0, 0, [0, 0]
                    print('출발')
            elif key in (ord('+'), ord('='), ord('-')):
                speed = max(10, min(50, speed + (-2 if key == ord('-') else 2)))
            elif key == ord('z'):
                if go or raw is None:
                    print('정지 상태에서 선이 보일 때 z 를 누르세요.')
                else:
                    offset, err, rate = raw, 0.0, 0.0
                    print('가운데 보정: CENTER_OFFSET = %.2f' % offset)
            elif key == ord('s'):
                path = os.path.join(HERE, time.strftime('lane_%Y%m%d_%H%M%S.jpg'))
                cv2.imwrite(path, view)
                cv2.imwrite(path.replace('lane_', 'mask_'), mask)
                print('저장:', path)
            elif key == ord('c'):
                if go:
                    go = halt('카메라 변경')
                cap.release()
                cap, cam = open_cam(cam)
    except KeyboardInterrupt:
        pass
    finally:
        if car:
            car.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

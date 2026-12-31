# -*- coding: utf-8 -*-
# 바퀴가 왜 안 도는지 점검 (바퀴를 띄우고 실행, Ctrl+C = 정지)
import time

import lane

POWERS = (20, 30, 45, 60)


def spin(car, k, power, sec=1.0):
    """바퀴 하나만 돌리고 앞으로 돈 각도를 반환"""
    motor = (car.left, car.right)[k]
    sign = (lane.LEFT_SIGN, lane.RIGHT_SIGN)[k]
    before = car.degrees()[k]
    motor.start(sign * power)
    time.sleep(sec)
    moved = (car.degrees()[k] - before) * sign
    car.stop()
    time.sleep(0.5)
    return moved


def main():
    print('모터 연결 중...')
    car = lane.Car()
    result = []
    try:
        for k, name in enumerate(('왼쪽(%s)' % lane.LEFT_PORT, '오른쪽(%s)' % lane.RIGHT_PORT)):
            input('\n바퀴를 띄우고 %s 바퀴를 보면서 Enter: ' % name)
            got = []
            for p in POWERS:
                got.append(spin(car, k, p))
                print('  힘 %d -> %+d도' % (p, got[-1]))
            eye = input('  눈으로 봤을 때 바퀴가 돌았나요? 1=계속 돌았음  2=가끔만  3=안 돌았음 : ').strip()
            result.append((name, got, eye))
        input('\n두 바퀴를 같이 돌립니다. Enter: ')
        before = car.degrees()
        car.drive(25, 25)
        time.sleep(2)
        after = car.degrees()
        car.stop()
        both = [(after[0] - before[0]) * lane.LEFT_SIGN, (after[1] - before[1]) * lane.RIGHT_SIGN]
        print('  같이 돌림 (힘 25, 2초) -> 왼쪽 %+d도, 오른쪽 %+d도' % tuple(both))
    finally:
        car.stop()

    print('\n=== 결과 ===')
    for k, (name, got, eye) in enumerate(result):
        ok = [g > 20 for g in got]
        if all(ok):
            why = '정상' if both[k] > 40 else '혼자는 도는데 같이 돌리면 약함 -> 배터리 힘 부족 의심'
        elif min(got) < -20:
            why = '방향이 반대 -> 포트 테스트를 다시 해야 함'
        elif not any(ok) and eye == '1':
            why = '바퀴는 도는데 엔코더가 안 읽힘 -> 포트나 케이블 의심'
        elif not any(ok):
            why = '안 돎 -> 케이블이나 배터리 의심'
        elif ok == sorted(ok):
            why = '힘 %d부터 돎 -> 배터리 부족이나 바퀴 뻑뻑함 의심' % POWERS[ok.index(True)]
        else:
            why = '돌다 말다 함 -> 케이블 접촉이나 모터 의심'
        print('%s: %s' % (name, why))


if __name__ == '__main__':
    main()

from machine import Pin, PWM
import sys, select, time

servo = PWM(Pin(2))
servo.freq(50)                 # 50Hz (20ms)

MIN_US, MAX_US = 500, 2500     # MG996R 0~180deg pulse width
DEFAULT_SPEED = 60             # deg/s when no speed is given
STEP_MS = 20                   # update interval (one PWM period)

def write(a):
    us = MIN_US + (MAX_US - MIN_US) * a / 180
    servo.duty_ns(int(us * 1000))

cur = 90.0
target = 90.0
speed = DEFAULT_SPEED
write(cur)

poll = select.poll()
poll.register(sys.stdin, select.POLLIN)
buf = ""
last = time.ticks_ms()

while True:
    # read commands without blocking: "angle" or "angle speed"
    while poll.poll(0):
        c = sys.stdin.read(1)
        if c in "\r\n":
            parts = buf.split()
            buf = ""
            if not parts:
                continue
            try:
                target = max(0.0, min(180.0, float(parts[0])))
                speed = float(parts[1]) if len(parts) > 1 else DEFAULT_SPEED
                speed = max(1.0, min(600.0, speed))
                print("OK", target, speed)
            except ValueError:
                print("ERR", " ".join(parts))
        else:
            buf += c

    # move a little toward the target every STEP_MS
    now = time.ticks_ms()
    dt = time.ticks_diff(now, last)
    if dt >= STEP_MS:
        last = now
        if cur != target:
            step = speed * dt / 1000
            if abs(target - cur) <= step:
                cur = target
            elif target > cur:
                cur += step
            else:
                cur -= step
            write(cur)
    time.sleep_ms(2)

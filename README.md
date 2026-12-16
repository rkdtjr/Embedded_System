| Path | Description |
|---|---|
| [src/shadowless_ai](src/shadowless_ai/) | On-device hand tracking, post-processing, and observation sender (Python, Pi 5) |
| [src/control](src/control/) | 4-axis kinematics, IK, trajectory planner, and 50Hz motor control daemon (C, wiringPi) |
| [src/pico](src/pico/) | 4-axis servo & LED PWM firmware (Raspberry Pi Pico) |
| [train](train/) | Joint-3D / YOLO model training and HInt 80-case benchmarks |
| [tests](tests/) | C (ASan/UBSan) and Python invariant tests |
| [check.sh](check.sh) | Ruff, Pyright, Clang Static Analyzer, and test runner |

---

# TODO

## 1. 프로젝트 개요

AI로 손의 위치와 자세를 인식해 그림자가 적게 생기도록 조명의 위치를 자동으로 조절하는 시스템

## 2. 시스템 구성

TODO

## 3. 온디바이스 AI 구현

mediapipe 및 각종 후처리

## 4. 멀티태스킹·동기화 구현

TODO

## 5. 빌드 및 실행 방법

TODO

## 6. 데모 소개

TODO

## 7. 문제점·해결 방안·한계

TODO

## 8. 팀원 및 역할

TODO

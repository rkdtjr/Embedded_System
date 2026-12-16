# 무영 스탠드 제어 (C)
#   make pi       Raspberry Pi 5 실행 파일 (wiringPi 필요)
#   make pi-dry   wiringPi 없이 빌드: Pico로 보낼 줄을 화면에 출력
#   make sim      시뮬 구동기 (sim/bridge.py가 씀)
#   make test     단위 시험
CC      ?= gcc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra
CORE    = control.c joint.c features.c params.c vision_msg.c calib.c
HDR     = lamp.h

all: test sim

build:
	mkdir -p build

pi: build $(CORE) pi_main.c $(HDR)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -o build/lamp_ctrl pi_main.c $(CORE) -lwiringPi -lpthread -lm

pi-dry: build $(CORE) pi_main.c $(HDR)
	$(CC) $(CFLAGS) -D_GNU_SOURCE -DLINK_DRY -o build/lamp_ctrl_dry pi_main.c $(CORE) -lpthread -lm

sim: build $(CORE) sim_main.c $(HDR)
	$(CC) $(CFLAGS) -o build/lamp_sim sim_main.c $(CORE) -lm

test: build $(CORE) tests/test_core.c $(HDR)
	$(CC) $(CFLAGS) -o build/test_core tests/test_core.c $(CORE) -lm
	./build/test_core

clean:
	rm -rf build

.PHONY: all pi pi-dry sim test clean

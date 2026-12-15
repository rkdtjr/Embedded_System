/*
 * sim_main.c - 시뮬 구동기: 표준 입력/출력으로 시뮬(Python)과 한 주기씩 맞춰 돈다.
 *
 * 실물 실행 파일(pi_main.c)과 같은 코어, 같은 인식 메시지 형식을 쓴다.
 * 시간은 시뮬 시각을 받으므로 실제 시간과 상관없이 결정적으로 돈다.
 *
 * 입력 (한 줄에 하나)
 *   P <이름> <값>      파라미터 설정 (I 전에)
 *   I <now_ms>         시작
 *   V1 ...             인식 메시지 (pi와 같은 형식)
 *   T <now_ms>         제어 1주기 -> 출력 후 "." 한 줄
 *   H <now_ms>         홈 복귀 시작 (이후 T로 진행)
 *   Q                  끝
 * 출력
 *   S,<a0>,<a1>,<a2>,<a3>   Pico로 보낼 것과 같은 줄 (각도 x10)
 *   L,<밝기>                 바뀔 때만
 *   D <상태> ...             기록용
 *   .                        이번 주기 끝
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "lamp.h"

static void print_line(const char *s, void *ctx) { (void)ctx; fprintf(stderr, "# %s\n", s); }

int main(void)
{
    static char line[16384];
    LampParams P;
    LampCtrl C;
    LampOutput O;
    VisionFrame F;
    int started = 0, last_led = -1;
    int64_t prev_ms = 0;

    lamp_params_default(&P);
    setvbuf(stdout, NULL, _IOFBF, 1 << 16);

    while (fgets(line, sizeof(line), stdin)) {
        if (line[0] == 'P' && line[1] == ' ') {
            char name[64];
            double v;
            if (sscanf(line + 2, "%63s %lf", name, &v) == 2 && lamp_param_set(&P, name, v) != 0)
                fprintf(stderr, "unknown param %s\n", name);
        } else if (line[0] == 'I') {
            long long t = atoll(line + 1);
            lamp_init(&C, &P, (int64_t)t);
            prev_ms = t;
            started = 1;
            lamp_params_print(&P, print_line, NULL);
        } else if (line[0] == 'V' && started) {
            int rc = vision_parse(line, &F);
            if (rc == 0) lamp_on_frame(&C, &F, prev_ms);
            else fprintf(stderr, "bad frame (%d)\n", rc);
        } else if ((line[0] == 'T' || line[0] == 'H') && started) {
            long long t = atoll(line + 1);
            if (line[0] == 'H') lamp_go_home(&C);
            double dt = (t - prev_ms) / 1000.0;
            if (dt <= 0) dt = 0.02;
            prev_ms = t;
            lamp_step(&C, (int64_t)t, dt, &O);
            printf("S,%ld,%ld,%ld,%ld\n", lround(O.cmd[0] * 10), lround(O.cmd[1] * 10),
                   lround(O.cmd[2] * 10), lround(O.cmd[3] * 10));
            if (O.led != last_led) { printf("L,%d\n", O.led); last_led = O.led; }
            printf("D %s %d %.4f %.4f %.4f %.1f %.1f %.1f %.1f %d %.3f %.3f %.2f %.2f %.1f %d %d %lld %.1f\n",
                   lamp_state_name(O.state), O.feat.valid, O.feat.palm_ratio, O.feat.occlusion,
                   O.feat.pinch_ratio, O.feat.work_x, O.feat.work_y, O.feat.center_x, O.feat.center_y,
                   O.feat.in_view, O.palm_f, O.occ_f, O.yaw_eff_t, O.pit_eff_t, O.yaw_pref,
                   O.dist_active, O.occ_count, (long long)O.latency_ms, O.behind_f);
            printf(".\n");
            fflush(stdout);
        } else if (line[0] == 'Q') {
            break;
        }
    }
    return 0;
}

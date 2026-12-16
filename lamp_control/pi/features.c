/*
 * features.c - 손 랜드마크 21점 -> 제어에 쓰는 값
 *
 * 상태가 없는 순수 함수라서 단위 시험이 쉽다.
 *
 *   palm_px      손바닥 크기(픽셀). 손목-중지 뿌리, 손목-검지 뿌리, 검지-새끼 뿌리 x 1.4 중 최댓값
 *                (손바닥이 기울면 짧아 보이므로 최댓값을 쓴다)
 *   pinch_ratio  엄지 끝-검지 끝 거리 / palm_px
 *   work_x, y    목표점. TARGET_PINCH: 엄지·검지 끝 중점에서 검지 방향으로 work_ahead x palm_px 앞
 *                         TARGET_PALM : 손바닥 중심
 *   occlusion    작업 지점 주변 원(반지름 work_r x palm_px)의 표본점 중
 *                "작업 지점보다 카메라에 가까운" 손 부분에 가린 비율 (TARGET_PINCH에서만)
 *                집고 있는 두 손가락 끝마디는 작업의 일부라서 제외한다.
 *   in_view      손바닥 5점(0, 5, 9, 13, 17) 중 화면 안 개수
 */
#include <math.h>
#include <string.h>
#include "lamp.h"

static const int CONN[][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 4}, {0, 5}, {5, 6}, {6, 7}, {7, 8}, {5, 9}, {9, 10},
    {10, 11}, {11, 12}, {9, 13}, {13, 14}, {14, 15}, {15, 16}, {13, 17}, {0, 17},
    {17, 18}, {18, 19}, {19, 20},
};
#define NCONN ((int)(sizeof(CONN) / sizeof(CONN[0])))
static const int PALM_POLY[] = { 0, 1, 5, 9, 13, 17 };
#define NPOLY 6
static const int PALM_PTS[] = { 0, 5, 9, 13, 17 };

static float dist2d(Lm a, Lm b) { return hypotf(a.x - b.x, a.y - b.y); }

static float seg_dist(float px, float py, Lm a, Lm b)
{
    float dx = b.x - a.x, dy = b.y - a.y;
    float L2 = dx * dx + dy * dy;
    float t = L2 > 1e-9f ? ((px - a.x) * dx + (py - a.y) * dy) / L2 : 0.0f;
    if (t < 0) t = 0;
    if (t > 1) t = 1;
    return hypotf(px - (a.x + t * dx), py - (a.y + t * dy));
}

static int in_poly(float px, float py, const Hand *hd)
{
    int in = 0;
    for (int i = 0, j = NPOLY - 1; i < NPOLY; j = i++) {
        Lm a = hd->p[PALM_POLY[i]], b = hd->p[PALM_POLY[j]];
        if (((a.y > py) != (b.y > py)) &&
            (px < (b.x - a.x) * (py - a.y) / (b.y - a.y) + a.x))
            in = !in;
    }
    return in;
}

void features_compute(const Hand *hd, int w, int h, const LampParams *p, HandFeat *o)
{
    memset(o, 0, sizeof(*o));
    if (!hd || w <= 0 || h <= 0) return;

    const Lm *q = hd->p;
    /* 손 크기: 양 끝이 화면 안에 있는 뼈만 쓴다. 카메라 화각이 좁아 손목이 자주 화면 밖이고,
     * 화면 밖 좌표는 모델이 추정한 값이라 오차가 크다. 화면 안 뼈가 없을 때만 추정 좌표를 쓴다.
     * 비율: 손목-중지 뿌리 = 1, 손목-검지 뿌리 ~ 1, 검지 뿌리-새끼 뿌리 ~ 0.7 (x 1.4) */
    static const int BONE[3][2] = { {0, 9}, {0, 5}, {5, 17} };
    static const float SCALE[3] = { 1.0f, 1.0f, 1.4f };
    float palm = 0, palm_any = 0;
    for (int k = 0; k < 3; k++) {
        Lm a = q[BONE[k][0]], b = q[BONE[k][1]];
        float len = SCALE[k] * dist2d(a, b);
        if (len > palm_any) palm_any = len;
        int ina = a.x >= 0 && a.x < w && a.y >= 0 && a.y < h;
        int inb = b.x >= 0 && b.x < w && b.y >= 0 && b.y < h;
        if (ina && inb && len > palm) palm = len;
    }
    if (palm < 1.0f || p->size_inframe_only < 0.5) palm = palm_any;
    if (palm < 1.0f) return;

    o->palm_px = palm;
    o->palm_ratio = palm / (float)h;
    o->pinch_ratio = dist2d(q[4], q[8]) / palm;

    float cx = 0, cy = 0;
    for (int i = 0; i < 5; i++) { cx += q[PALM_PTS[i]].x; cy += q[PALM_PTS[i]].y; }
    o->center_x = cx / 5;  o->center_y = cy / 5;

    /* 손 넓이: 21점 볼록 껍질 (단조 사슬). 손바닥 넓이: 다각형, 부호로 도는 방향 */
    {
        int idx[LAMP_NLM], hull[2 * LAMP_NLM], k = 0;
        for (int i = 0; i < LAMP_NLM; i++) idx[i] = i;
        for (int i = 1; i < LAMP_NLM; i++)                  /* x, y 순 정렬 (삽입) */
            for (int j = i; j > 0 && (q[idx[j]].x < q[idx[j - 1]].x ||
                                      (q[idx[j]].x == q[idx[j - 1]].x && q[idx[j]].y < q[idx[j - 1]].y)); j--) {
                int t = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = t;
            }
        for (int pass = 0; pass < 2; pass++) {
            int start = k;
            for (int n = 0; n < LAMP_NLM; n++) {
                Lm c = q[idx[pass ? LAMP_NLM - 1 - n : n]];
                while (k >= start + 2) {
                    Lm a = q[hull[k - 2]], b = q[hull[k - 1]];
                    if ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) > 0) break;
                    k--;
                }
                hull[k++] = idx[pass ? LAMP_NLM - 1 - n : n];
            }
            k--;                                              /* 끝점은 다음 사슬의 시작 */
        }
        float ha = 0;
        for (int i = 0; i < k; i++) {
            Lm a = q[hull[i]], b = q[hull[(i + 1) % k]];
            ha += a.x * b.y - b.x * a.y;
        }
        float pa = 0;
        for (int i = 0; i < NPOLY; i++) {
            Lm a = q[PALM_POLY[i]], b = q[PALM_POLY[(i + 1) % NPOLY]];
            pa += a.x * b.y - b.x * a.y;
        }
        ha = 0.5f * fabsf(ha);  pa = 0.5f * pa;
        o->hand_area = ha / ((float)h * h);
        o->palm_area = fabsf(pa) / ((float)h * h);
        /* 실제 오른손이 손바닥을 카메라로 향하면 (y 아래 방향 좌표에서) 다각형이 음의 방향으로 돈다.
         * 좌표는 반전하지 않은 원본이라 MediaPipe 표시('L'/'R', 거울 영상 기준)는 실제와 반대: 'L'이 실제 오른손. */
        float hs = (hd->side == 'L' ? 1.0f : -1.0f) * (float)p->palm_sign;
        if (fabsf(pa) < 0.2f * palm * palm) o->palm_up = -1;
        else o->palm_up = pa * hs < 0 ? 1 : 0;
        int lb = (p->line_b > 12.5) ? 17 : 9;                 /* 5-17 (손바닥 폭 ~0.7 x 손바닥 길이) 또는 5-9 (그 1/3) */
        float lsc = lb == 17 ? 1.4f : 4.2f;
        float l5b = fabsf(q[5].x - q[lb].x);                  /* 좌우 성분만: 받침으로 줄일 수 있는 부분 */
        o->line_ratio = palm > 1.0f ? fminf(lsc * l5b / palm, 1.0f) : 1.0f;
    }

    for (int i = 0; i < 5; i++) {
        Lm m = q[PALM_PTS[i]];
        if (m.x >= 0 && m.x < w && m.y >= 0 && m.y < h) o->in_view++;
    }

    if ((int)p->target_mode == TARGET_PALM) {
        o->work_x = o->center_x;  o->work_y = o->center_y;
        o->occlusion = 0;
        o->valid = 1;
        return;
    }

    /* 작업 지점: 엄지·검지 끝 중점 + 검지 방향(뿌리 -> 끝)으로 조금 앞 */
    float mx = 0.5f * (q[4].x + q[8].x), my = 0.5f * (q[4].y + q[8].y);
    float dx = q[8].x - q[5].x, dy = q[8].y - q[5].y, dn = hypotf(dx, dy);
    if (dn > 1e-3f) { dx /= dn; dy /= dn; } else { dx = dy = 0; }
    o->work_x = mx + (float)p->work_ahead * palm * dx;
    o->work_y = my + (float)p->work_ahead * palm * dy;

    /* 가림: 작업 지점보다 카메라에 가까운 부분만 가리는 것으로 본다 (z가 작을수록 가까움) */
    float zw = 0.5f * (q[4].z + q[8].z) * (float)w;          /* 픽셀 단위로 */
    float zmar = (float)p->z_margin * palm;
    float rad = 0.5f * (float)p->finger_w * palm;
    float pz = 0;
    for (int i = 0; i < 5; i++) pz += q[PALM_PTS[i]].z;
    pz = pz / 5 * (float)w;
    int palm_occ = pz < zw - zmar;

    /* 손 벡터 기울기: 손바닥 중심 -> 엄지·검지 끝 중점이 카메라에서 멀어지는 각. 손끝이 더 멀면 +.
     * 카메라가 이 벡터에 수직으로 보면 0이 된다. z가 모두 0이면(깊이 없는 추적기) 쓰지 않는다. */
    for (int i = 0; i < LAMP_NLM && !o->has_z; i++)
        if (fabsf(q[i].z) > 1e-6f) o->has_z = 1;
    {
        float d = hypotf(mx - o->center_x, my - o->center_y);
        o->tilt_deg = (o->has_z && d > 1.0f) ? atan2f(zw - pz, d) * 57.29578f : 0.0f;
    }

    float R = (float)p->work_r * palm;
    int total = 0, hit = 0;
    for (int ring = 0; ring <= 3; ring++) {
        int n = ring == 0 ? 1 : 6 * ring;
        float r = R * ring / 3.0f;
        for (int k = 0; k < n; k++) {
            float ang = 6.2831853f * k / n;
            float sx = o->work_x + r * cosf(ang), sy = o->work_y + r * sinf(ang);
            int blocked = palm_occ && in_poly(sx, sy, hd);
            for (int c = 0; c < NCONN && !blocked; c++) {
                int i0 = CONN[c][0], i1 = CONN[c][1];
                if ((i0 == 3 && i1 == 4) || (i0 == 7 && i1 == 8)) continue;
                float zc = 0.5f * (q[i0].z + q[i1].z) * (float)w;
                if (zc >= zw - zmar) continue;
                if (seg_dist(sx, sy, q[i0], q[i1]) < rad) blocked = 1;
            }
            hit += blocked;
            total++;
        }
    }
    o->occlusion = (float)hit / (float)total;

    /* 작업 영역 덮임 (light_mode 4): 깊이를 보지 않고, 화면에서 손이 작업 영역 위에 있으면 덮인 것으로 본다.
     * 카메라와 LED가 붙어 있어서 카메라에서 덮여 보이면 빛도 막힌다. */
    {
        float cxa = mx + (float)p->light_ahead * palm * dx, cya = my + (float)p->light_ahead * palm * dy;
        float R2 = (float)p->light_r * palm;
        int tot = 0, hit2 = 0;
        float sx_sum = 0;
        for (int ring = 0; ring <= 4; ring++) {
            int n = ring == 0 ? 1 : 6 * ring;
            float r = R2 * ring / 4.0f;
            for (int k = 0; k < n; k++) {
                float ang = 6.2831853f * k / n;
                float sx = cxa + r * cosf(ang), sy = cya + r * sinf(ang);
                int blocked = in_poly(sx, sy, hd);
                for (int c = 0; c < NCONN && !blocked; c++) {
                    int i0 = CONN[c][0], i1 = CONN[c][1];
                    if ((i0 == 3 && i1 == 4) || (i0 == 7 && i1 == 8)) continue;   /* 집는 두 손가락 끝마디는 도구 */
                    if (seg_dist(sx, sy, q[i0], q[i1]) < rad) blocked = 1;
                }
                if (blocked) { hit2++;  sx_sum += sx - cxa; }
                tot++;
            }
        }
        o->cover = (float)hit2 / (float)tot;
        o->cover_dx = (hit2 && R2 > 1e-3f) ? sx_sum / hit2 / R2 : 0.0f;
        o->cover_x = cxa;  o->cover_y = cya;
    }
    o->valid = 1;
}

/*
 * vision_msg.c - Python(AI) -> C 인식 메시지 파싱
 *
 *   V1 <seq> <t_cap_ms> <W> <H> <n_hands> [<score> <L|R> <x0> <y0> <z0> ... <x20> <y20> <z20>] ...
 *
 * x, y는 좌우 반전하지 않은 원본 영상의 픽셀 좌표, z는 MediaPipe 형식 상대 깊이.
 */
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "lamp.h"

static const char *skip_ws(const char *s)
{
    while (*s && isspace((unsigned char)*s)) s++;
    return s;
}

static int read_num(const char **s, double *v)
{
    char *end;
    *s = skip_ws(*s);
    *v = strtod(*s, &end);
    if (end == *s) return -1;
    *s = end;
    return 0;
}

int vision_parse(const char *line, VisionFrame *f)
{
    const char *s = skip_ws(line);
    double v;

    if (strncmp(s, "V1", 2) != 0 || !isspace((unsigned char)s[2])) return -1;
    s += 2;

    memset(f, 0, sizeof(*f));
    double hdr[5];
    for (int i = 0; i < 5; i++)
        if (read_num(&s, &hdr[i])) return -2;
    f->seq = (long)hdr[0];
    f->t_cap_ms = (int64_t)hdr[1];
    f->w = (int)hdr[2];
    f->h = (int)hdr[3];
    f->n = (int)hdr[4];
    if (f->w <= 0 || f->h <= 0 || f->n < 0) return -3;

    int keep = f->n < LAMP_MAX_HANDS ? f->n : LAMP_MAX_HANDS;
    for (int k = 0; k < f->n; k++) {
        Hand tmp, *hd = k < keep ? &f->hands[k] : &tmp;
        if (read_num(&s, &v)) return -4;
        hd->score = (float)v;
        s = skip_ws(s);
        if (*s != 'L' && *s != 'R') return -4;
        hd->side = *s++;
        for (int i = 0; i < LAMP_NLM; i++) {
            double x, y, z;
            if (read_num(&s, &x) || read_num(&s, &y) || read_num(&s, &z)) return -5;
            hd->p[i].x = (float)x;  hd->p[i].y = (float)y;  hd->p[i].z = (float)z;
        }
    }
    f->n = keep;
    return 0;
}

#include <stdio.h>
#include <stdlib.h>
#include <wiringPi.h>
#include <wiringSerial.h>

#define DEV           "/dev/ttyACM0"
#define BAUD          115200
#define DEFAULT_SPEED 60              /* deg/s, same as the Pico default */

static void send_angle(int fd, int angle, int speed)
{
    serialPrintf(fd, "%d %d\n", angle, speed);
    delay(50);
    while (serialDataAvail(fd) > 0)   /* Pico reply, e.g. "OK 90.0 60.0" */
        putchar(serialGetchar(fd));
    fflush(stdout);
}

int main(int argc, char *argv[])
{
    int speed = (argc > 2) ? atoi(argv[2]) : DEFAULT_SPEED;
    if (speed < 1)
        speed = 1;

    int fd = serialOpen(DEV, BAUD);
    if (fd < 0) {
        perror("serialOpen " DEV);
        return 1;
    }
    delay(200);
    serialFlush(fd);

    if (argc > 1 && atoi(argv[1]) >= 0 && argv[1][0] != '-') {
        /* ./servo 120      -> 120 deg at default speed
           ./servo 120 30   -> 120 deg at 30 deg/s       */
        send_angle(fd, atoi(argv[1]), speed);
    } else {
        /* ./servo  or  ./servo - 30  -> sweep 0-90-180-90 */
        int seq[] = {0, 90, 180, 90};
        int prev = 90;
        for (;;) {
            for (int i = 0; i < 4; i++) {
                printf("-> %d (%d deg/s)\n", seq[i], speed);
                send_angle(fd, seq[i], speed);
                /* wait until the move finishes, plus 0.5 s pause */
                delay(abs(seq[i] - prev) * 1000 / speed + 500);
                prev = seq[i];
            }
        }
    }

    serialClose(fd);
    return 0;
}

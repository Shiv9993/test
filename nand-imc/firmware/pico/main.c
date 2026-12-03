// nandpico - raw NAND command sequencer over USB serial.
//
// The firmware is deliberately "dumb": the host (host/nandio.py) composes
// NAND operations as short sequences, the Pico executes each sequence with
// deterministic timing (no USB latency inside a sequence). This keeps every
// experiment - including aborted programs with microsecond timing - in
// Python, while the timing-critical part runs on the microcontroller.
//
// Line protocol (one command per line, replies end with OK... or ERR...):
//   PING                       -> OK nandpico 1 clk=<sys clock Hz>
//   STROBE <cycles>            set strobe width (CPU cycles)
//   WP <0|1>                   1 = allow program/erase (WP# high). Default 0.
//   DIE <0|1>                  choose CE# (0) or CE2# (1)
//   TXCLR                      clear transmit buffer
//   TX <hex>                   append bytes to transmit buffer
//   TXFILL <hh> <n>            append n copies of byte hh
//   PINS                       report R/B#, WP#, data bus with pull-up/down
//   SEQ <tok> <tok> ...        run a bus sequence. Tokens:
//       Chh   command latch          Ahh   address latch
//       Whh   write one data byte    Tn    write n bytes from TX buffer
//       Rn    read n bytes           B     wait ready (busy time recorded)
//       Un    busy-wait n us         Nn    busy-wait n CPU cycles
//       X     rewind TX read pointer
//     Reply: [DATA <hex>]  then  OK busy=<us>,<us>,...  (one per B)
//
// Example (page read, 2 col + 3 row cycles, 2112 bytes):
//   SEQ C00 A00 A00 A40 A00 A00 C30 B R2112
// Example (program aborted 150 us after confirm):
//   SEQ C80 A00 A00 A40 A00 A00 X T2112 C10 U150 CFF B
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hardware/clocks.h"
#include "nand_bus.h"
#include "pico/stdlib.h"

#define BUF_MAX 18432                  // largest page incl. spare we support
#define LINE_MAX 4600                  // host sends TX in <= 2 KB hex chunks
#define MAX_BUSY 64
#define LED_PIN 25

static uint8_t tx_buf[BUF_MAX];
static uint32_t tx_len, tx_pos;
static uint8_t rx_buf[BUF_MAX];
static char line[LINE_MAX];
static int die = 0;

static void put_hex(const uint8_t *p, uint32_t n) {
    static const char hx[] = "0123456789ABCDEF";
    char chunk[128];
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        chunk[k++] = hx[p[i] >> 4];
        chunk[k++] = hx[p[i] & 15];
        if (k == sizeof chunk) {
            fwrite(chunk, 1, k, stdout);
            k = 0;
        }
    }
    if (k) fwrite(chunk, 1, k, stdout);
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    c = (char)toupper((unsigned char)c);
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool read_line(void) {
    size_t n = 0;
    for (;;) {
        int c = getchar();
        if (c == '\r') continue;
        if (c == '\n') break;
        if (n < LINE_MAX - 1) line[n++] = (char)c;
    }
    line[n] = 0;
    return n > 0;
}

static void cmd_seq(char *args) {
    uint32_t busy[MAX_BUSY];
    int nb = 0;
    uint32_t rx_len = 0;
    const char *err = NULL;
    tx_pos = 0;
    nand_select(die);
    for (char *tok = strtok(args, " "); tok && !err; tok = strtok(NULL, " ")) {
        char t = (char)toupper((unsigned char)tok[0]);
        const char *arg = tok + 1;
        uint32_t v = 0;
        if (t == 'C' || t == 'A' || t == 'W') {
            int h = hexval(arg[0]), l = hexval(arg[1]);
            if (h < 0 || l < 0 || arg[2]) { err = "bad hex byte"; break; }
            v = (uint32_t)(h << 4 | l);
        } else if (t != 'B' && t != 'X') {
            v = (uint32_t)strtoul(arg, NULL, 10);
        }
        switch (t) {
            case 'C': nand_cmd((uint8_t)v); break;
            case 'A': nand_addr((uint8_t)v); break;
            case 'W': nand_write((uint8_t)v); break;
            case 'T':
                if (tx_pos + v > tx_len) { err = "TX underrun"; break; }
                for (uint32_t i = 0; i < v; i++) nand_write(tx_buf[tx_pos++]);
                break;
            case 'R':
                if (rx_len + v > BUF_MAX) { err = "RX overflow"; break; }
                for (uint32_t i = 0; i < v; i++) rx_buf[rx_len++] = nand_read();
                break;
            case 'B': {
                uint32_t us = 0;
                bool ok = nand_wait_ready(2000000, &us);   // 2 s (erase max ~10 ms)
                if (nb < MAX_BUSY) busy[nb++] = us;
                if (!ok) err = "R/B# timeout (wiring? power? WP#?)";
                break;
            }
            case 'U': busy_wait_us_32(v); break;
            case 'N': busy_wait_at_least_cycles(v); break;
            case 'X': tx_pos = 0; break;
            default: err = "unknown token";
        }
    }
    nand_select(-1);
    if (rx_len) {
        fputs("DATA ", stdout);
        put_hex(rx_buf, rx_len);
        fputs("\n", stdout);
    }
    if (err) {
        printf("ERR %s\n", err);
        return;
    }
    fputs("OK busy=", stdout);
    for (int i = 0; i < nb; i++) printf(i ? ",%lu" : "%lu", (unsigned long)busy[i]);
    fputs("\n", stdout);
}

static void cmd_tx(const char *hex) {
    while (hex[0] && hex[1]) {
        int h = hexval(hex[0]), l = hexval(hex[1]);
        if (h < 0 || l < 0) { puts("ERR bad hex"); return; }
        if (tx_len >= BUF_MAX) { puts("ERR TX full"); return; }
        tx_buf[tx_len++] = (uint8_t)(h << 4 | l);
        hex += 2;
    }
    printf("OK tx=%lu\n", (unsigned long)tx_len);
}

int main(void) {
    stdio_init_all();
    nand_init();
    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);
    for (;;) {
        if (!read_line()) continue;
        gpio_xor_mask(1u << LED_PIN);
        char *sp = strchr(line, ' ');
        char *args = sp ? sp + 1 : line + strlen(line);
        if (sp) *sp = 0;
        for (char *c = line; *c; c++) *c = (char)toupper((unsigned char)*c);

        if (!strcmp(line, "PING")) {
            printf("OK nandpico 1 clk=%lu\n", (unsigned long)clock_get_hz(clk_sys));
        } else if (!strcmp(line, "STROBE")) {
            nand_set_strobe_cycles((uint32_t)strtoul(args, NULL, 10));
            printf("OK strobe=%lu\n", (unsigned long)nand_get_strobe_cycles());
        } else if (!strcmp(line, "WP")) {
            nand_wp(atoi(args) != 0);
            printf("OK wp_enable_writes=%d\n", atoi(args) != 0);
        } else if (!strcmp(line, "DIE")) {
            die = atoi(args) ? 1 : 0;
            printf("OK die=%d\n", die);
        } else if (!strcmp(line, "TXCLR")) {
            tx_len = tx_pos = 0;
            puts("OK tx=0");
        } else if (!strcmp(line, "TX")) {
            cmd_tx(args);
        } else if (!strcmp(line, "TXFILL")) {
            unsigned b = 0, n = 0;
            if (sscanf(args, "%x %u", &b, &n) != 2 || tx_len + n > BUF_MAX) {
                puts("ERR TXFILL <hh> <n>");
            } else {
                memset(tx_buf + tx_len, (int)b, n);
                tx_len += n;
                printf("OK tx=%lu\n", (unsigned long)tx_len);
            }
        } else if (!strcmp(line, "PINS")) {
            uint8_t pu, pd;
            nand_bus_probe(&pu, &pd);
            printf("OK rb=%d pullup=%02X pulldown=%02X\n", nand_rb(), pu, pd);
        } else if (!strcmp(line, "SEQ")) {
            cmd_seq(args);
        } else {
            puts("ERR unknown command");
        }
        fflush(stdout);
    }
}

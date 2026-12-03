#include "nand_bus.h"

#include "hardware/gpio.h"
#include "hardware/sync.h"
#include "pico/stdlib.h"

#define DATA_MASK (0xFFu << NAND_PIN_D0)
#define CTRL_MASK ((1u << NAND_PIN_CLE) | (1u << NAND_PIN_ALE) | (1u << NAND_PIN_WE) | \
                   (1u << NAND_PIN_RE) | (1u << NAND_PIN_CE) | (1u << NAND_PIN_WP) |  \
                   (1u << NAND_PIN_CE2))

// Strobe / setup / hold time, in CPU cycles. 12 cycles @125 MHz = 96 ns,
// comfortably above ONFI mode-0 minimums (tWP/tRP 50 ns, tREA 40 ns,
// tWC/tRC 100 ns incl. the high phase). Faster is possible; slower is
// always legal on the asynchronous interface.
static uint32_t g_cyc = 12;

static inline void tdelay(void) { busy_wait_at_least_cycles(g_cyc); }

void nand_set_strobe_cycles(uint32_t cycles) { g_cyc = cycles < 4 ? 4 : cycles; }
uint32_t nand_get_strobe_cycles(void) { return g_cyc; }

static inline void bus_out(void) { gpio_set_dir_out_masked(DATA_MASK); }
static inline void bus_in(void) { gpio_set_dir_in_masked(DATA_MASK); }
static inline void bus_put(uint8_t v) { gpio_put_masked(DATA_MASK, (uint32_t)v << NAND_PIN_D0); }

void nand_init(void) {
    gpio_init_mask(DATA_MASK | CTRL_MASK | (1u << NAND_PIN_RB));
    // Idle levels: CE#/CE2#/WE#/RE# high, CLE/ALE low, WP# LOW (protected).
    gpio_put(NAND_PIN_CE, 1);
    gpio_put(NAND_PIN_CE2, 1);
    gpio_put(NAND_PIN_WE, 1);
    gpio_put(NAND_PIN_RE, 1);
    gpio_put(NAND_PIN_CLE, 0);
    gpio_put(NAND_PIN_ALE, 0);
    gpio_put(NAND_PIN_WP, 0);
    gpio_set_dir_out_masked(CTRL_MASK);
    bus_in();
    for (int i = 0; i < 8; i++) gpio_disable_pulls(NAND_PIN_D0 + i);
    gpio_set_dir(NAND_PIN_RB, GPIO_IN);
    gpio_pull_up(NAND_PIN_RB);   // weak; fit the external 10k as well
}

void nand_select(int die) {
    gpio_put(NAND_PIN_CE, die == 0 ? 0 : 1);
    gpio_put(NAND_PIN_CE2, die == 1 ? 0 : 1);
    tdelay();
}

void nand_wp(bool write_enable) { gpio_put(NAND_PIN_WP, write_enable ? 1 : 0); }

static void latch(uint pin, uint8_t v) {
    gpio_put(pin, 1);            // CLE or ALE (0xFF pin = plain data)
    bus_out();
    bus_put(v);
    gpio_put(NAND_PIN_WE, 0);
    tdelay();                    // tWP, also data setup tDS
    gpio_put(NAND_PIN_WE, 1);
    tdelay();                    // tDH / tCLH / tALH and tWH
    gpio_put(pin, 0);
    bus_in();
}

void nand_cmd(uint8_t c) { latch(NAND_PIN_CLE, c); }
void nand_addr(uint8_t a) { latch(NAND_PIN_ALE, a); }

void nand_write(uint8_t d) {
    bus_out();
    bus_put(d);
    gpio_put(NAND_PIN_WE, 0);
    tdelay();
    gpio_put(NAND_PIN_WE, 1);
    tdelay();
}

uint8_t nand_read(void) {
    bus_in();
    gpio_put(NAND_PIN_RE, 0);
    tdelay();                    // tREA
    uint8_t v = (uint8_t)((gpio_get_all() >> NAND_PIN_D0) & 0xFF);
    gpio_put(NAND_PIN_RE, 1);
    tdelay();                    // tREH / tRHZ
    return v;
}

bool nand_rb(void) { return gpio_get(NAND_PIN_RB); }

bool nand_wait_ready(uint32_t timeout_us, uint32_t *busy_us) {
    busy_wait_at_least_cycles(40);           // tWB: R/B# falls within 100 ns
    uint64_t t0 = time_us_64();
    while (!gpio_get(NAND_PIN_RB)) {
        if (time_us_64() - t0 > timeout_us) {
            if (busy_us) *busy_us = (uint32_t)(time_us_64() - t0);
            return false;
        }
    }
    if (busy_us) *busy_us = (uint32_t)(time_us_64() - t0);
    busy_wait_at_least_cycles(10);           // tRR before first RE#
    return true;
}

void nand_bus_probe(uint8_t *with_pullup, uint8_t *with_pulldown) {
    bus_in();
    for (int i = 0; i < 8; i++) gpio_pull_up(NAND_PIN_D0 + i);
    sleep_us(50);
    *with_pullup = (uint8_t)((gpio_get_all() >> NAND_PIN_D0) & 0xFF);
    for (int i = 0; i < 8; i++) gpio_pull_down(NAND_PIN_D0 + i);
    sleep_us(50);
    *with_pulldown = (uint8_t)((gpio_get_all() >> NAND_PIN_D0) & 0xFF);
    for (int i = 0; i < 8; i++) gpio_disable_pulls(NAND_PIN_D0 + i);
}

// Bit-banged asynchronous (ONFI "SDR mode 0") NAND bus for RP2040 / RP2350.
//
// Wiring (see docs/02_hardware.md). All signals are 3.3 V; the NAND must be
// a 3.3 V part (VCC = VCCQ = 3.3 V), so no level shifting is needed.
//
//   GP0..GP7  <-> IO0..IO7     (TSOP48 pins 29,30,31,32,41,42,43,44)
//   GP8        -> CLE          (pin 16)
//   GP9        -> ALE          (pin 17)
//   GP10       -> WE#          (pin 18)
//   GP11       -> RE#          (pin 8)
//   GP12       -> CE#          (pin 9)
//   GP13       -> WP#          (pin 19)   low = write protected (default)
//   GP14      <-  R/B#         (pin 7)    open drain, 10k pull-up to 3V3
//   GP15       -> CE2#         (pin 10)   only on dual-die parts, else NC
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define NAND_PIN_D0   0
#define NAND_PIN_CLE  8
#define NAND_PIN_ALE  9
#define NAND_PIN_WE   10
#define NAND_PIN_RE   11
#define NAND_PIN_CE   12
#define NAND_PIN_WP   13
#define NAND_PIN_RB   14
#define NAND_PIN_CE2  15

void nand_init(void);
void nand_set_strobe_cycles(uint32_t cycles);   // >= 8 cycles at 125 MHz = 64 ns
uint32_t nand_get_strobe_cycles(void);
void nand_select(int die);                      // -1 = none, 0 = CE#, 1 = CE2#
void nand_wp(bool write_enable);                // true -> WP# high (writes allowed)

void nand_cmd(uint8_t c);
void nand_addr(uint8_t a);
void nand_write(uint8_t d);
uint8_t nand_read(void);
bool nand_rb(void);                             // true = ready
// Wait for R/B# to go high. Returns false on timeout. *busy_us = busy time.
bool nand_wait_ready(uint32_t timeout_us, uint32_t *busy_us);
// Debug: sample data bus with pull-ups, then with pull-downs (bus released).
void nand_bus_probe(uint8_t *with_pullup, uint8_t *with_pulldown);

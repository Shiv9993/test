cmake_minimum_required(VERSION 3.13)

# Point PICO_SDK_PATH at your pico-sdk checkout (2.x), e.g.
#   export PICO_SDK_PATH=~/pico-sdk
# Board: pico (RP2040, default) or pico2 (RP2350):  cmake -DPICO_BOARD=pico2 ..
include(pico_sdk_import.cmake)

project(nandpico C CXX ASM)
set(CMAKE_C_STANDARD 11)
pico_sdk_init()

add_executable(nandpico main.c nand_bus.c)
target_link_libraries(nandpico pico_stdlib hardware_gpio hardware_sync)
target_compile_options(nandpico PRIVATE -Wall -Wextra -O2)

pico_enable_stdio_usb(nandpico 1)
pico_enable_stdio_uart(nandpico 0)
pico_add_extra_outputs(nandpico)   # produces nandpico.uf2

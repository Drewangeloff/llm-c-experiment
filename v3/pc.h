#include "pc_io.h"
extern void boot_parallel(int,void *,void (*)(void *,size_t));
extern void *boot_alloc(size_t);
static int mp;
static uint64_t origin, mhz;

static uint64_t boot_us(void) {
    return (__builtin_ia32_rdtsc()-origin)/mhz;
}

/* Measure the timestamp counter using a 10 ms one-shot on PIT channel 2. */
static void calibrate(void) {
    Byte saved=inb(0x61);
    outb(saved&~3,0x61);
    outb(0xb0,0x43);
    outb(11932&255,0x42);
    outb(11932>>8,0x42);
    origin=__builtin_ia32_rdtsc();
    outb((saved&~2)|1,0x61);
    while (!(inb(0x61)&32)) {}
    mhz=(__builtin_ia32_rdtsc()-origin+5000)/10000;
    if (!mhz) mhz=1;
    outb(saved,0x61);
}

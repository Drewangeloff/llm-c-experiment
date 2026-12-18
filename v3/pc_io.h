/* IBM PC console. The Linux x86 headers supply the port accessors.
 * The startup runtime identity maps the 80x25 color text buffer. */
#include <sys/io.h>

enum { UART = 0x3f8, COLS = 80, CELLS = COLS*25 };
static volatile uint16_t *const video = (volatile uint16_t *)0xb8000;
static unsigned cursor, ink, serial_ok;

static void color(int attr) { ink = (unsigned)attr << 8; }

static void move_cursor(void) {
    outb(15,0x3d4); outb(cursor,0x3d5);
    outb(14,0x3d4); outb(cursor>>8,0x3d5);
}

static void pc_init(void) {
    outb(0,UART+1); outb(0x80,UART+3);       /* Divisor 1, 115200 baud */
    outb(1,UART); outb(0,UART+1);
    outb(3,UART+3); outb(0xc7,UART+2);       /* 8N1, clear and enable FIFO */
    outb(3,UART+4);
    serial_ok = inb(UART+5) != 0xff;

    color(7);
    for (int i=0; i<CELLS; i++) video[i] = ink|' ';
    cursor = 0;
    move_cursor();
}

/* Map a UTF-8 sequence to one screen cell. COM1 always gets the raw bytes. */
static void put_cell(unsigned c) {
    static unsigned cp, left;
    if (c < 128) left = 0;
    else if (c >= 192) {
        left = c < 224 ? 1 : c < 240 ? 2 : 3;
        cp = c & (63 >> left);
        return;
    } else if (left) {
        cp = cp*64 + (c&63);
        if (--left) return;
        if (cp >= 0x410 && cp < 0x450)
            c = "ABVGDEZZIYKLMNOPRSTUFHCCSS'Y'EUAabvgdezziyklmnoprstufhccss'y'eua"[cp-0x410];
        else if (cp == 0x401 || cp == 0x451) c = cp == 0x401 ? 'E' : 'e';
        else if (cp == 0x2013 || cp == 0x2014) c = '-';
        else if (cp == 0x2018 || cp == 0x2019) c = '\'';
        else if (cp == 0x201c || cp == 0x201d) c = '"';
        else c = cp == 0x2022 ? '*' : '?';
    } else c = '?';

    if (c == '\n') cursor += COLS-cursor%COLS;
    else if (c == '\r') cursor -= cursor%COLS;
    else if (c == '\b') { if (cursor) cursor--; }
    else if (c == '\t') {
        do { video[cursor++] = ink|' '; } while (cursor%4);
    } else if (c >= 32 && c < 127) video[cursor++] = ink|c;
    if (cursor >= CELLS) {
        for (int i=0; i<CELLS-COLS; i++) video[i] = video[i+COLS];
        for (int i=CELLS-COLS; i<CELLS; i++) video[i] = ink|' ';
        cursor -= COLS;
    }
}

static void emit(const char *s, size_t n) {
    while (n--) {
        Byte c = *s++;
        if (serial_ok) {
            while (!(inb(UART+5)&32)) {}
            outb(c,UART);
        }
        put_cell(c);
    }
    move_cursor();
}

/* Translated PS/2 set 1, US layout. Ignore releases and drain mouse data. */
static int pc_key(void) {
    static const char keys[2][58] = {
        "\0\0" "1234567890-=\b\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./\0*\0 ",
        "\0\0!@#$%^&*()_+\b\tQWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 "
    };
    static unsigned shift, ctrl, extended;
    if (serial_ok && (inb(UART+5)&1)) return inb(UART);
    Byte status = inb(0x64);
    if (!(status&1)) return 0;
    Byte c = inb(0x60);
    if (status&32) return 0;
    if (c == 0xe0 || c == 0xe1) { extended = 1; return 0; }
    if (extended) {
        extended = 0;
        if (c == 0x53) return 127;
        if (c != 0x1c && (c&127) != 0x1d) return 0;
    }
    unsigned key = c&127;
    if (key == 0x2a || key == 0x36) {
        unsigned bit = key == 0x2a ? 1 : 2;
        if (c&128) shift &= ~bit;
        else shift |= bit;
    }
    if (key == 0x1d) ctrl = !(c&128);
    if (ctrl && c == 0x20) return 4;
    return c < sizeof keys[0] ? keys[shift != 0][c] : 0;
}

static int line(char *s, int cap) {
    static int cr;
    int n = 0;
    for (;;) {
        int c = pc_key();
        if (!c) continue;
        if (c == 4) return 0;
        if (cr && c == '\n') { cr = 0; continue; }
        cr = c == '\r';
        if (cr || c == '\n') {
            s[n] = 0;
            emit("\n",1);
            return 1;
        }
        if ((c == 8 || c == 127) && n) {
            do { n--; } while (n && ((Byte)s[n]&192) == 128);
            emit("\b \b",3);
        } else if (c >= 32 && c != 127 && n+1 < cap) {
            s[n] = (char)c;
            emit(s+n++,1);
        }
    }
}

static void pc_shutdown(void) {
    outw(0x2000,0x604);    /* QEMU */
    outw(0x2000,0xb004);   /* Bochs and older QEMU */
    outw(0x3400,0x4004);   /* VirtualBox */
    outb(0,0x501);         /* Optional QEMU isa-debug-exit */
    for (;;) {}
}

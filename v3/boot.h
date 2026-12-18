/* x64 UEFI ABI. Build with clang's Windows target to get the right calling
 * convention. Keep boot services active until shutdown. */
typedef size_t Status;
typedef const uint32_t *Guid;
typedef struct {
    void *a[7];
    Status (*map)(size_t *, void *, size_t *, size_t *, uint32_t *);
    Status (*alloc)(unsigned, size_t, void **);
    Status (*release)(void *);
    void *b[9];
    Status (*protocol)(void *, Guid, void **);
    void *c[11];
    Status (*stall)(size_t);
    Status (*watchdog)(size_t, uint64_t, size_t, void *);
    void *d[6];
    Status (*handles)(unsigned, Guid, void *, size_t *, void ***);
    Status (*locate)(Guid, void *, void **);
} Boot;
typedef struct {
    void *a[13];
    void (*reset)(unsigned, Status, size_t, void *);
} Runtime;
typedef struct { void *reset; Status (*key)(void *, uint16_t *); } Input;
typedef struct {
    void *reset;
    Status (*print)(void *, const uint16_t *);
    void *a[3];
    Status (*color)(void *, size_t);
} Output;
typedef struct {
    void *a[6]; Input *in; void *b; Output *out; void *c[2];
    Runtime *runtime; Boot *boot;
} SystemTable;
typedef struct {
    void *a[4];
    Status (*control)(void *, uint32_t *);
    Status (*write)(void *, size_t *, const void *);
    Status (*read)(void *, size_t *, void *);
} Serial;
typedef struct File File;
struct File {
    uint64_t revision;
    Status (*open)(File *, File **, const uint16_t *, uint64_t, uint64_t);
    Status (*close)(File *);
    void *remove;
    Status (*read)(File *, size_t *, void *);
    void *write;
    Status (*tell)(File *, size_t *);
    Status (*seek)(File *, uint64_t);
};
typedef struct { uint64_t revision; Status (*root)(void *, File **); } Volume;
typedef struct {
    Status (*count)(void *, size_t *, size_t *);
    void *info;
    Status (*start)(void *, void (*)(void *), Byte, void *, size_t, void *, size_t **);
} MPServices;

static Boot *bs;
static Input *keyboard;
static Output *screen;
static Serial *uart;
static MPServices *mp;
static void *pool[16];
static unsigned allocated;
static size_t used;
static uint64_t origin, mhz;

void *memcpy(void *dst, const void *src, size_t n) {
    for (size_t i=0; i<n; i++) ((Byte *)dst)[i] = ((const Byte *)src)[i];
    return dst;
}

void *memset(void *dst, int c, size_t n) {
    for (size_t i=0; i<n; i++) ((Byte *)dst)[i] = c;
    return dst;
}

static void *boot_alloc(size_t n) {
    void *ptr;
    if (allocated == sizeof(pool)/sizeof(*pool) || bs->alloc(2,n,&ptr)) return NULL;
    used += n;
    pool[allocated++] = ptr;
    return ptr;
}

static uint64_t boot_us(void) {
    return (__builtin_ia32_rdtsc()-origin)/mhz;
}

static void color(int attr) { screen->color(screen,attr); }

/* Prefer separate physical text and Serial I/O protocols when available.
 * Using console splitter output as well would echo every byte twice. */
static void console(SystemTable *st) {
    static const uint32_t serial[] = {0xbb25cf6f,0x11d2f1d4,0x90000c9a,0xfdc13f27};
    static const uint32_t text[] = {0x387477c2,0x11d269c7,0xa000398e,0x3b7269c9};
    static const uint32_t gop[] = {0x9042a9de,0x4a3823dc,0xde7afb96,0x6a5180d0};
    void **handles, *port, *out;
    size_t n;
    keyboard = st->in;
    screen = st->out;
    if (bs->locate(serial,NULL,&port) || bs->handles(2,gop,NULL,&n,&handles)) return;
    for (size_t i=0; i<n; i++)
        if (!bs->protocol(handles[i],text,&out) && out != st->out) {
            screen = out;
            uart = port;
            break;
        }
    bs->release(handles);
}

static void emit(const char *s, size_t n) {
    static unsigned cp, left;
    if (uart && n) {
        size_t size = n;
        uart->write(uart,&size,s);
    }
    while (n--) {
        unsigned c = (Byte)*s++;
        if (c < 128) cp = c, left = 0;
        else if (c >= 192) {
            left = c < 224 ? 1 : c < 240 ? 2 : 3;
            cp = c & (63 >> left);
            continue;
        } else if (left) {
            cp = cp*64 + (c & 63);
            if (--left) continue;
        } else cp = '?';
        uint16_t ch[] = {cp < 65536 ? cp : '?',0};
        screen->print(screen,cp == '\n' ? u"\r\n" : ch);
    }
}

static void num(uint64_t x) {
    char buf[21];
    size_t i = sizeof buf;
    do { buf[--i] = '0'+x%10; x /= 10; } while (x);
    emit(buf+i,sizeof buf-i);
}

/* Read raw serial bytes, plus UCS-2 keys from the firmware console. */
static int line(char *s, int cap) {
    static int cr;
    int n = 0;
    for (;;) {
        uint16_t key[2];
        uint32_t flags;
        size_t len = 1;
        Byte bytes[3];
        unsigned c;
        if (uart && !uart->control(uart,&flags) && !(flags & 0x100) &&
            !uart->read(uart,&len,bytes) && len == 1) c = bytes[0];
        else {
            if (keyboard->key(keyboard,key)) { bs->stall(1000); continue; }
            c = key[1];
            if (key[0] == 23) return 0;
            if (c >= 2048) bytes[0] = 224 | (c>>12), len = 3;
            else if (c >= 128) bytes[0] = 192 | (c>>6), len = 2;
            else bytes[0] = c, len = 1;
            if (len == 3) bytes[1] = 128 | ((c>>6)&63);
            if (len > 1) bytes[len-1] = 128 | (c&63);
        }
        if (c == 4) return 0;
        if (cr && c == '\n') { cr = 0; continue; }
        cr = c == '\r';
        if (cr || c == '\n') {
            say("\n");
            s[n] = 0;
            return 1;
        }
        if ((c == 8 || c == 127) && n) {
            do { n--; } while (n && ((Byte)s[n]&192) == 128);
            say("\b \b");
        } else if (c >= 32 && c != 127 && n+(int)len < cap) {
            memcpy(s+n,bytes,len);
            emit(s+n,len);
            n += (int)len;
        }
    }
}

/* StartupAllAPs blocks until all callbacks finish or firmware stops them.
 * No callback invokes firmware. On failure recompute all rows on the BSP. */
static void (*work)(void *, size_t);
static unsigned claimed, parts;
static void ap_work(void *arg) {
    unsigned i = __atomic_fetch_add(&claimed,1,__ATOMIC_RELAXED);
    if (i < parts) work(arg,i);
}

static void boot_parallel(int count, void *arg, void (*fn)(void *, size_t)) {
    if (count > 1 && mp) {
        work = fn;
        parts = count;
        __atomic_store_n(&claimed,0,__ATOMIC_RELAXED);
        if (!mp->start(mp,ap_work,0,NULL,30000000,arg,NULL) &&
            __atomic_load_n(&claimed,__ATOMIC_RELAXED) >= parts) return;
        say("MP Services failed, falling back to one core.\n");
        mp = NULL;
    }
    for (int i=0; i<count; i++) fn(arg,i);
}

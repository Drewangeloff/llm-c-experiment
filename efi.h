/* x64 UEFI uses the Windows calling convention. Only name the slots we call. */
typedef size_t Status;
typedef struct {
    void *a[8];
    Status (*alloc)(unsigned, size_t, void **);
    Status (*release)(void *);
    void *b[2];
    Status (*wait)(size_t, void **, size_t *);
    void *c[6];
    Status (*protocol)(void *, const uint32_t *, void **);
    void *d[12];
    Status (*watchdog)(size_t, uint64_t, size_t, void *);
#ifdef LLM_FAST
    void *e[7];
    Status (*locate)(const uint32_t *, void *, void **);
#endif
} Boot;
typedef struct { void *reset; Status (*key)(void *, uint16_t *); void *ready; } Input;
typedef struct { void *reset; Status (*print)(void *, const uint16_t *); } Output;
typedef struct {
    void *a[6]; Input *in; void *b; Output *out; void *c[3]; Boot *boot;
} SystemTable;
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
static SystemTable *uefi;
static int run(const unsigned char *, size_t);

/* A UTF-8 code point can span several generated tokens. UEFI uses UCS-2. */
static void emit(const char *s, size_t n) {
    static unsigned cp, left;
    while (n--) {
        unsigned c = (unsigned char)*s++;
        if (c < 128) cp = c, left = 0;
        else if (c >= 192) {
            left = c < 224 ? 1 : c < 240 ? 2 : 3;
            cp = c & (63 >> left);
            continue;
        } else if (left) {
            cp = cp * 64 + (c & 63);
            if (--left) continue;
        } else cp = '?';
        uint16_t ch[] = {cp < 65536 ? cp : '?', 0};
        Output *out = uefi->out;
        out->print(out, cp == '\n' ? u"\r\n" : ch);
    }
}

static int line(char *s, int cap) {
    Input *in = uefi->in;
    int n = 0, full = 0;
    for (;;) {
        uint16_t key[2];
        size_t index;
        if (uefi->boot->wait(1, &in->ready, &index)) return 0;
        if (in->key(in, key)) continue;
        unsigned c = key[1];
        if (key[0] == 23 || c == 4) return 0; /* Esc or Ctrl-D */
        if (c == '\r' || c == '\n') {
            emit("\n", 1);
            s[n] = 0;
            return full ? -1 : 1;
        }
        if (full) continue;
        if (c == '\b' && n) {
            --n;
            emit("\b \b", 3);
        } else if (c >= 32 && c < 127) {
            if (n + 1 >= cap) full = 1;
            else { s[n] = (char)c; emit(s + n++, 1); }
        }
    }
}

Status efi_main(void *image, SystemTable *st) {
    static const uint32_t loaded[] = {0x5b1b31a1, 0x11d29562, 0xa0003f8e, 0x3b7269c9};
    static const uint32_t fs[] = {0x964e5b22, 0x11d26459, 0xa000398e, 0x3b7269c9};
    Boot *b = st->boot;
    void *p, *model = NULL;
    File *root = NULL, *file = NULL;
    size_t bytes, done = 0;
    int error = 1;
    uefi = st;
    b->watchdog(0, 0, 0, NULL);
    say("Loading MODEL.BIN\n");
    if (b->protocol(image, loaded, &p) ||
        b->protocol(((void **)p)[3], fs, &p) || /* LoadedImage.DeviceHandle */
        ((Volume *)p)->root(p, &root) ||
        root->open(root, &file, u"\\MODEL.BIN", 1, 0) ||
        file->seek(file, UINT64_MAX) || file->tell(file, &bytes) ||
        !bytes || file->seek(file, 0) || b->alloc(2, bytes, &model)) goto failed;
    while (done < bytes) {
        size_t count = bytes - done;
        if (count > 1048576) count = 1048576;
        if (file->read(file, &count, (char *)model + done) || !count) goto failed;
        done += count;
    }
    error = run(model, bytes);
    goto finish;
failed:
    say("Cannot load MODEL.BIN. Check file and RAM.\n");
finish:
    if (model) b->release(model);
    if (file) file->close(file);
    if (root) root->close(root);
    say("Press Enter to exit.\n");
    char tmp[2];
    line(tmp, sizeof tmp);
    return error ? (UINT64_C(1) << 63) | 1 : 0;
}

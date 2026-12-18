/* Original interactive and batch commands, using the same decoder as the CLI. */
static int single_turn, poweroff, print_tokens;
static char *initial;
static int position;
static uint64_t ready_us;

static void num(uint64_t x) {
    char buf[21];
    size_t i = sizeof buf;
    do { buf[--i] = '0'+x%10; x /= 10; } while (x);
    emit(buf+i,sizeof buf-i);
}

static void write_text(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    emit(s,n);
}

/* Parse a UTF-8 config in place. Quoted values allow a backslash escape. */
static int boot_options(char *s) {
    while (*s) {
        while (*s && (Byte)*s <= ' ') s++;
        if (!*s) break;
        char *key = s;
        while ((Byte)*s > ' ' && *s != '=') s++;
        if (*s != '=') return 0;
        *s++ = 0;
        int quote = *s == '"' || *s == '\'' ? *s++ : 0;
        char *value = s, *out = s;
        while (*s && (quote ? *s != quote : (Byte)*s > ' ')) {
            if (quote && *s == '\\' && s[1]) s++;
            *out++ = *s++;
        }
        if (quote && !*s) return 0;
        if (*s) s++;
        *out = 0;
        if (same(key,"prompt")) { initial = value; continue; }

        uint64_t x = 0;
        char *p = value;
        while (*p >= '0' && *p <= '9') {
            unsigned digit = *p++-'0';
            if (x > (UINT64_MAX-digit)/10) return 0;
            x = 10*x + digit;
        }
        if (same(key,"temp") || same(key,"topp")) {
            double f = (double)x, place = 1;
            if (*p == '.') {
                p++;
                while (*p >= '0' && *p <= '9') f += (*p++-'0')*(place *= .1);
            }
            if (*p || !*value || (*value == '.' && !value[1])) return 0;
            if (same(key,"temp")) temp = (float)f;
            else if (f <= 1) topp = (float)f;
            else return 0;
        } else if (*p || p == value) return 0;
        else if (same(key,"ctx") && x <= INT32_MAX) context = (int)x;
        else if (same(key,"threads") && x <= 64) threads = (int)x;
        else if (same(key,"max_tokens") && x <= 8192) limit = (int)x;
        else if (same(key,"seed")) seed = x ? x : 1;
        else if (x > 1) return 0;
        else if (same(key,"think")) think = (int)x;
        else if (same(key,"raw")) raw = (int)x;
        else if (same(key,"single_turn")) single_turn = (int)x;
        else if (same(key,"shutdown")) poweroff = (int)x;
        else if (same(key,"print_tokens")) print_tokens = (int)x;
        else return 0;
    }
    return 1;
}

static void token_csv(int count) {
    for (int i=0; i<count; i++) {
        if (i) say(",");
        num(ids[i]);
    }
    say("\n");
}

/* Display an integer number of hundredths with exactly two decimals. */
static void decimal2(uint64_t x) {
    num(x/100);
    say(".");
    if (x%100 < 10) say("0");
    num(x%100);
}

static void stats(int tokens, int passes, uint64_t us) {
    num(tokens);
    say(" tok in ");
    decimal2((us+5)/10);
    say(" ms (");
    decimal2(us ? (uint64_t)passes*100000000/us : 0);
    say(" tok/s");
}

static void answer(const char *s, int batch, int bench) {
    int n = encode(s);
    if (n <= 0) { say("Invalid or empty prompt.\n"); return; }
    int keep = !single_turn && !bench;
    if (!keep) position = 0;
    if (position && position+n+64 >= context) {
        say("[chat] context full, resetting KV-cache\n");
        position = 0;
    }
    if (n > context) n = context;
    if (print_tokens) { say("PROMPT_TOKENS:"); token_csv(n); }

    uint64_t start = boot_us();
    for (int i=0; i<n; i++) forward(ids[i],position++,i+1 == n);
    uint64_t pref = boot_us();
    ID id = next();
    uint64_t first = boot_us();
    int generated = 0, stop = bench ? 64 : limit;
    while (generated < stop && id != model->eos[0] && id != model->eos[1]) {
        ids[generated++] = id;
        emit(pieces+offset[id],offset[id+1]-offset[id]);
        if (generated == stop || position == context) break;
        forward(id,position++,1);
        id = next();
    }
    uint64_t done = boot_us();
    say("\n");
    if (keep) {
        if (generated && generated == stop && position < context) forward(id,position++,0);
        if (!raw && position+2 < context) {
            forward(END,position++,0);
            forward(NL,position++,0);
        }
    }
    if (print_tokens) { say("GEN_TOKENS:"); token_csv(generated); }
    color(10);
    say("[asm-llm-os] prefill: ");
    stats(n,n,pref-start);
    say(")\n[asm-llm-os] decode : ");
    stats(generated,generated > 1 ? generated-1 : generated,done-first);
    say(", cores="); num(mp ? threads : 1);
    say(") ctx="); num(position); say("/"); num(context); say("\n");
    if (!keep) position = 0;
    if (batch) {
        say("[asm-llm-os] boot   : ready "); decimal2(ready_us/10);
        say(" ms | boot->1st-tok "); decimal2(first/10); say(" ms\n");
    }
}

static void help(void) {
    color(7);
    say("Chat commands: /clear /new /reset /think /nothink /bench /help /halt /quit exit\n");
}

static void chat_loop(void) {
    static char input[8193];
    if (initial) {
        say("Prompt: "); write_text(initial); say("\n");
        answer(initial,1,0);
        if (poweroff) return;
    }
    help();
    for (;;) {
        color(10);
        say("\nasm-llm> ");
        color(15);
        if (!line(input,sizeof input)) return;
        char *s = input;
        while (*s == ' ' || *s == '\t') s++;
        char *end = s;
        while (*end) end++;
        while (end > s && (end[-1] == ' ' || end[-1] == '\t')) *--end = 0;
        if (!*s) continue;
        if (same(s,"/halt") || same(s,"/quit") || same(s,"exit")) return;
        if (same(s,"/clear") || same(s,"/reset") || same(s,"/new")) {
            position = 0;
            say("[chat] history cleared (ctx=0/"); num(context); say(")\n");
        } else if (same(s,"/think")) {
            think = 1; say("[mode] think=1 (Qwen3 reasoning enabled)\n");
        } else if (same(s,"/nothink")) {
            think = 0; say("[mode] think=0 (direct answer mode)\n");
        } else if (same(s,"/help")) help();
        else if (same(s,"/bench")) answer("Explain how a CPU cache works in 3 concise sentences.",0,1);
        else answer(s,0,0);
    }
}

#ifdef PC
#include "pc_chat.h"
#else
/* Descriptors can be larger than the UEFI 2.x minimum. Sum the pages
 * containing normal RAM and firmware data, excluding MMIO and holes. */
static size_t ram_mib(void) {
    static uint64_t map[4096];
    size_t size = sizeof map, stride, key, pages = 0;
    uint32_t version;
    if (bs->map(&size,map,&key,&stride,&version) || stride < 40) return 0;
    for (size_t off=0; off+stride<=size; off+=stride) {
        const uint64_t *d = (const void *)((const Byte *)map+off);
        unsigned type = (unsigned)d[0];
        if ((type >= 1 && type <= 7) || type == 9 || type == 10) pages += d[3];
    }
    return pages/256;
}

static void boot_init(size_t bytes) {
    static const uint32_t smp[] = {0x3fdda605,0x4f46a76e,0xf41229ad,0x083d1b53};
    size_t total = 1, enabled = 1;
    void *service;
    if (!bs->locate(smp,NULL,&service)) {
        mp = service;
        if (mp->count(mp,&total,&enabled)) { total = enabled = 1; mp = NULL; }
    }
    int available = enabled > 65 ? 64 : enabled >= 3 ? (int)enabled-1 : 1;
    if (!threads || threads > available) threads = available;
    ready_us = boot_us();
    color(11);
    say("llm.c v3 | Qwen3 | x86-64 UEFI\n");
    color(7);
    say("CPU   : x86-64 | TSC "); num(mhz); say(" MHz\n");
    say("SMP   : "); num(enabled); say("/"); num(total);
    say(" x86-64 cores online | workers="); num(threads); say("\n");
    size_t ram = ram_mib();
    say("RAM   : ");
    if (ram) { num(ram); say(" MiB | "); }
    num(used>>20); say(" MiB allocated | Boot: ");
    decimal2(ready_us/10); say(" ms\nModel : Q8_0 ("); num(bytes>>20);
    say(" MiB, "); num(L); say("L, ctx="); num(context); say(")\n");
}

Status efi_main(void *image, SystemTable *st) {
    static const uint32_t loaded[] = {0x5b1b31a1,0x11d29562,0xa0003f8e,0x3b7269c9};
    static const uint32_t fs[] = {0x964e5b22,0x11d26459,0xa000398e,0x3b7269c9};
    static char config[8193];
    void *p;
    File *root = NULL, *file = NULL;
    size_t bytes, done = 0;
    int error = 1;
    bs = st->boot;
    bs->watchdog(0,0,0,NULL);
    origin = __builtin_ia32_rdtsc();
    bs->stall(20000);
    mhz = (__builtin_ia32_rdtsc()-origin+10000)/20000;
    if (!mhz) mhz = 1;
    console(st);
    say("Loading MODEL.BIN\n");
    context = 2048;
    threads = 0;
    if (bs->protocol(image,loaded,&p) || bs->protocol(((void **)p)[3],fs,&p) ||
        ((Volume *)p)->root(p,&root)) goto failed;
    if (!root->open(root,&file,u"\\LLM.CFG",1,0)) {
        size_t size = sizeof config;
        if (file->read(file,&size,config) || size == sizeof config) goto failed;
        file->close(file);
        file = NULL;
        config[size] = 0;
        if (!boot_options(config)) { say("Invalid LLM.CFG options.\n"); goto finish; }
    }
    if (root->open(root,&file,u"\\MODEL.BIN",1,0) ||
        file->seek(file,UINT64_MAX) || file->tell(file,&bytes) ||
        !bytes || bytes > UINT32_MAX || file->seek(file,0)) goto failed;
    Byte *data = boot_alloc(bytes);
    if (!data) goto failed;
    while (done < bytes) {
        size_t count = bytes-done;
        if (count > 1048576) count = 1048576;
        if (file->read(file,&count,data+done) || !count) goto failed;
        done += count;
    }
    file->close(file);
    file = NULL;
    if (!load(data,bytes)) { say("Invalid Qwen3 model or insufficient memory.\n"); goto finish; }
    boot_init(bytes);
    chat_loop();
    say("Powering off bare-metal VM...\n");
    st->runtime->reset(2,0,0,NULL); /* EfiResetShutdown */
    error = 0;
    goto finish;
failed:
    say("Cannot read model or configuration. Check disk and RAM.\n");
finish:
    if (file) file->close(file);
    if (root) root->close(root);
    while (allocated) bs->release(pool[--allocated]);
    return error ? (UINT64_C(1)<<63) | 1 : 0;
}
#endif

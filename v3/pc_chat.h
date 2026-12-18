/* Same options, REPL, KV state and timings for both boot protocols. */
void pc_main(const void *data,size_t bytes,const char *args,int cores,size_t ram) {
    extern char pc_brand[];
    static char config[8193];
    pc_init();
    calibrate();
    say("Loading MODEL.BIN\n");
    if (args) {
        /* QEMU and GRUB prepend the path of the kernel. */
        const char *p=args;
        while (*p && (Byte)*p>' ' && *p!='=') p++;
        if (*p!='=') args=p;
        size_t i=0;
        while (args[i] && i<sizeof config-1) { config[i]=args[i]; i++; }
        if (args[i] || !boot_options(config)) {
            say("Invalid Multiboot options.\n");
            pc_shutdown();
        }
    }
    if (!data || !load(data,bytes)) {
        say("Invalid model module or insufficient RAM.\n");
        pc_shutdown();
    }
    mp=cores;
    if (!threads || threads>cores) threads=cores;
    if (threads>64) threads=64;
    ready_us=boot_us();
    color(11);
    say("llm.c v3 | Qwen3 | x86-64 Multiboot 1\n");
    color(7);
    say("CPU   : "); write_text(pc_brand); say(" (AVX2+FMA)\n");
    say("SMP   : "); num(cores); say("/"); num(cores);
    say(" x86-64 cores online | workers="); num(threads);
    say("\nRAM   : "); num(ram); say(" MiB | TSC "); num(mhz);
    say(" MHz | Boot: "); decimal2(ready_us/10);
    say(" ms\nModel : Q8_0 ("); num(bytes>>20); say(" MiB, ");
    num(L); say("L, ctx="); num(context); say(")\n");
    chat_loop();
    say("Powering off bare-metal VM...\n");
    pc_shutdown();
}

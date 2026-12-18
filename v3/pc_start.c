/* Optional Multiboot 1 port. Only this translation unit uses libcflat headers. */
#include "libcflat.h"
#include "alloc_phys.h"
#include "processor.h"
#include "smp.h"

extern char *initrd;
extern u32 initrd_size;
extern const char *__args;
extern void pc_main(const void *, size_t, const char *, int, size_t);

/* The sole module is the model, not a text environment. Keep the command
 * line intact for quoted prompts and avoid the runtime's short argv buffer. */
void __wrap_setup_libcflat(void) {}
void __wrap___setup_args(void) {}

static void enable_fp(void *unused)
{
    (void)unused;
    write_cr0((read_cr0() & ~(X86_CR0_EM|X86_CR0_TS)) | X86_CR0_MP);
    write_cr4(read_cr4() | X86_CR4_OSFXSR | X86_CR4_OSXMMEXCPT);
}

static void *argument;
static void (*task)(void *, size_t);
static void dispatch(void *i) { task(argument,(size_t)i); }

void boot_parallel(int n, void *arg, void (*fn)(void *,size_t))
{
    argument = arg;
    task = fn;
    for (int i=n-1; i>0; --i) on_cpu_async(i,dispatch,(void *)(size_t)i);
    fn(arg,0);
    while (cpus_active()>1) pause();
}

static size_t lo, hi;
void *boot_alloc(size_t bytes)
{
    if (lo>=hi || bytes>hi-lo) return NULL;
    size_t p = lo;
    lo += bytes;
    return (void *)p;
}

int main(void)
{
    phys_addr_t first, last;
    phys_alloc_get_unused(&first,&last);
    lo = first;
    hi = last < (1ull<<32) ? last : (1ull<<32);
    size_t ram = hi>>20, start = (size_t)initrd, end = start+initrd_size;
    /* GRUB may put the module high, QEMU usually puts it low. */
    if (start<hi && end>lo) {
        if (start>lo && (end>=hi || start-lo>hi-end)) hi=start;
        else lo=(end+63)&~63ul;
    }
    on_cpus(enable_fp,NULL);
    pc_main(initrd,initrd_size,__args,cpu_count(),ram);
    return 0;
}

/* Optional Multiboot 1 port. Only this translation unit uses libcflat headers. */
#include "libcflat.h"
#include "alloc_phys.h"
#include "processor.h"
#include "smp.h"
#include "acpi.h"

extern char *initrd;
extern u32 initrd_size;
extern const char *__args;
extern void pc_main(const void *, size_t, const char *, int, size_t);
extern unsigned __real_fwcfg_get_nb_cpus(void);
extern void __real_setup_multiboot(u32 *);
char pc_brand[49];

/* The sole module is the model, not a text environment. Keep the command
 * line intact for quoted prompts and avoid the runtime's short argv buffer. */
void __wrap_setup_libcflat(void) {}
void __wrap___setup_args(void) {}

/* Count enabled local APIC and x2APIC entries, with a firmware fallback for
 * UEFI GRUB. On a machine without either table, count started processors. */
unsigned __wrap_fwcfg_get_nb_cpus(void)
{
    unsigned n=0;
    struct acpi_table_madt *t=find_acpi_table_addr(MADT_SIGNATURE);
    if (t) {
        u8 *p=(u8 *)(t+1), *end=(u8 *)t+t->length;
        while (p+2<=end && p[1]>=2 && p+p[1]<=end) {
            if (p[0]==0 && p[1]>=8) n+=p[4]&1;
            if (p[0]==9 && p[1]>=16) n+=p[8]&1;
            p+=p[1];
        }
    }
    if (!n) n=__real_fwcfg_get_nb_cpus();
    /* The runtime waits for exact equality. A transient snapshot could
     * miss a processor that is still starting. Prefer the firmware count. */
    if (n && n<=MAX_TEST_CPUS) return n;
    u64 start=rdtsc();
    while (rdtsc()-start<500000000) pause();
    return atomic_read(&cpu_online_count);
}

/* Keep only a contiguous type-1 range below 4 GiB. Exclude the kernel,
 * its BSS and the model, including when GRUB loads the module high. */
static size_t lo,hi,ram;
static void region(size_t a,size_t b) {
    a=(a+63)&~63ul;
    if (a<b && b-a>hi-lo) lo=a,hi=b;
}
void __wrap_setup_multiboot(u32 *info)
{
    struct entry { u32 size; u64 base,bytes; u32 type; } __attribute__((packed));
    __real_setup_multiboot(info);
    phys_addr_t first,last;
    phys_alloc_get_unused(&first,&last);
    size_t start=(size_t)initrd, end=start+initrd_size;
    size_t p=info[12], stop=p+info[11];
    if (info[0]&64) {
        while (p+sizeof(struct entry)<=stop) {
            const struct entry *e=(void *)p;
            p+=4ul+e->size;
            if (e->size<20 || p>stop) break;
            if (e->type!=1 || e->base>=1ull<<32) continue;
            size_t a=e->base>first ? e->base : first;
            size_t b=e->bytes>(1ull<<32)-e->base ? 1ull<<32 : e->base+e->bytes;
            ram+=b-e->base;
            region(a,b<start ? b : start);
            region(a>end ? a : end,b);
        }
    } else {
        ram=last<(1ull<<32) ? last : 1ull<<32;
        region(first,ram<start ? ram : start);
        region(first>end ? first : end,ram);
    }
    printf("Model %u MiB, largest free range %u MiB\n", initrd_size>>20, (unsigned)((hi-lo)>>20));
}

static void enable_fp(void *unused)
{
    (void)unused;
    write_cr0((read_cr0() & ~(X86_CR0_EM|X86_CR0_TS)) | X86_CR0_MP);
    write_cr4(read_cr4() | X86_CR4_OSFXSR | X86_CR4_OSXMMEXCPT | X86_CR4_OSXSAVE);
    write_xcr0(7);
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

void *boot_alloc(size_t bytes)
{
    if (lo>=hi || bytes>hi-lo) return NULL;
    size_t p = lo;
    lo += bytes;
    return (void *)p;
}

int main(void)
{
    unsigned need=(1u<<26)|(1u<<28)|(1u<<29)|(1u<<12);
    if ((cpuid(1).c&need)!=need || !(cpuid(7).b&32)) {
        printf("Requires AVX2, FMA, F16C and XSAVE\n");
        return 1;
    }
    for (int i=0;i<3;i++) {
        struct cpuid part=cpuid(0x80000002u+i);
        memcpy(pc_brand+16*i,&part,sizeof part);
    }
    on_cpus(enable_fp,NULL);
    pc_main(initrd,initrd_size,__args,cpu_count(),ram>>20);
    return 0;
}

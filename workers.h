/* One team per prompt and reply. The caller runs partition zero, then
 * waits for all writers before publishing the next projection. */
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#ifdef __linux__
#include <sched.h>
#endif

enum { READY, RUN, STOP };
typedef struct {
    _Alignas(128) atomic_int state;
    pthread_t id;
} Worker;
static Worker team[64];
static int members;
static struct {
    void (*fn)(void *, size_t);
    void *arg;
    int count;
} job;

/* Most gaps are a few microseconds. Back off if a core is descheduled
 * or the output stream stalls. No helpers survive a return to stdin. */
static int wait_for_change(Worker *w, int state) {
    int value, spins = 1 << 19;
    while ((value = atomic_load_explicit(&w->state,memory_order_acquire)) == state) {
        if (spins) spins--;
        else nanosleep(&(struct timespec){0,50000},NULL);
    }
    return value;
}

static void do_parts(int first) {
    for (int i=first; i<job.count; i+=members) job.fn(job.arg,i);
}

static void *serve(void *arg) {
    Worker *w = arg;
    while (wait_for_change(w,READY) == RUN) {
        do_parts((int)(w-team));
        atomic_store_explicit(&w->state,READY,memory_order_release);
    }
    return NULL;
}

static void start_team(void) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __linux__
    cpu_set_t allowed;
    if (!sched_getaffinity(0,sizeof allowed,&allowed)) cpus = CPU_COUNT(&allowed);
#endif
    /* Keep the requested partition count even if we get fewer threads. */
    for (members=1; members<threads && members<cpus; members++) {
        Worker *w = team+members;
        atomic_store(&w->state,READY);
        if (pthread_create(&w->id,NULL,serve,w)) break;
    }
}

static void stop_team(void) {
    for (int i=1; i<members; i++) atomic_store(&team[i].state,STOP);
    for (int i=1; i<members; i++) pthread_join(team[i].id,NULL);
}

static void parallel(int count, void *arg, void (*fn)(void *, size_t)) {
    if (count == 1) { fn(arg,0); return; }
    job.fn = fn;
    job.arg = arg;
    job.count = count;
    int active = count < members ? count : members;
    for (int i=1; i<active; i++)
        atomic_store_explicit(&team[i].state,RUN,memory_order_release);
    do_parts(0);
    for (int i=1; i<active; i++) wait_for_change(team+i,RUN);
}

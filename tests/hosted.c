/* Exercise the hosted fast path directly, with no model download. */
#define main llm_main
#include "../llm.c"
#undef main
#include <assert.h>
#include <math.h>

static void visit(void *arg, size_t i) {
    atomic_int *visits = arg;
    assert(i < 64);
    atomic_fetch_add(&visits[i],1);
}

int main(void) {
    /* Reuse, shrink and expand the active subset. Also assign many
     * partitions to a smaller team, as on a CPU-restricted host. */
    for (threads=1; threads<=3; threads++) {
        start_team();
        for (int k=0; k<256; k++) {
            atomic_int visits[64] = {0};
            int n = 1 + k*37%64;
            parallel(n,visits,visit);
            for (int j=0; j<64; j++) assert(visits[j] == (j<n));
        }
        stop_team();
    }

    for (int i=0; i<V; i++) logits[i] = -3;
    assert(next() == 0);
    logits[V-1] = -1;
    assert(next() == V-1);
    for (int i=31; i>0; i--) {
        logits[i] = -1;
        assert(next() == (ID)i);
    }
    logits[1] = NAN;
    assert(next() == 2);
    logits[0] = NAN;
    assert(next() == 0);
    puts("Worker handoff and greedy selection passed");
    return 0;
}

/* llm.asm 48feccb, shared/tokenizer.asm. The complete UTF-8 byte string
 * is one BPE piece. The input cap applies before merges, even in chat. */
static COMPACT int encode(const char *s) {
    int n = 0;
#ifndef EFI
    if (csv) {
        s = csv;
        csv = NULL;
        for (;;) {
            if (n == MAX_TOKENS || *s < '0' || *s > '9') return -1;
            ID id = 0;
            do {
                id = 10*id + (*s++ - '0');
                if (id >= (ID)V) return -1;
            } while (*s >= '0' && *s <= '9');
            ids[n++] = id;
            if (!*s) return n;
            if (*s++ != ',') return -1;
        }
    }
#endif
    if (!raw) {
        ids[n++] = START;
        ids[n++] = 872;
        ids[n++] = NL;
    }
    int begin = n, room = raw ? MAX_TOKENS : MAX_TOKENS-16;
    while (n-begin < room && *s) ids[n++] = byte_id[(Byte)*s++];

    /* Repeatedly choose the lowest rank, keeping the leftmost tie.
     * Bound the linear probe even for a corrupted, completely full table. */
    for (;;) {
        ID rank = UINT32_MAX, token = 0;
        int at = -1;
        for (int i=begin; i+1<n; i++) {
            uint64_t key = (uint64_t)ids[i]<<32 | ids[i+1];
            ID slot = (key*UINT64_C(0x9e3779b97f4a7c15))>>45;
            for (int j=0; ; j++, slot=(slot+1)&MASK) {
                if (j > MASK) return -1;
                const Merge *m = table+slot;
                if (m->rank == UINT32_MAX) break;
                if (m->key != key) continue;
                if (m->rank < rank) rank = m->rank, token = m->token, at = i;
                break;
            }
        }
        if (at < 0) break;
        if (token >= (ID)V) return -1;
        ids[at] = token;
        n--;
        for (int i=at+1; i<n; i++) ids[i] = ids[i+1];
    }
    if (!raw) {
        /* Close user, open assistant, optionally supply an empty think block. */
        static const ID tail[] = {END, NL, START, 77091, NL, 151667, 271, 151668, 271};
        for (int i=0; i<(think ? 5 : 9); i++) ids[n++] = tail[i];
    }
    return n;
}

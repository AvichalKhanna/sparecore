/* mine_spec.h: lever 8a, speculative decoding beside a partial CUDA expert tier.
 *
 * colibri turns prompt-lookup drafts off whenever the CUDA tier holds only part of the experts:
 * a verify's rows then mix device and CPU arithmetic, so the text is not guaranteed to match
 * plain decoding bit for bit (docs/speculative.md). Every token kept is still the model's own
 * greedy choice at its position, computed over the verify's rows, and colibri's gate
 * (spec_gate.h) drafts only while its measured T(n) says a verify pays. On a 4 GB GPU the tier
 * is always partial, so stock colibri never drafts there.
 *
 * MINE_SPEC_TIER=1 lifts that one condition (DeltaNet on a device, CACHE_ROUTE and qpack still
 * turn drafts off). Not lossy in the sense of a smaller model, but outputs may differ from plain
 * decoding in rounding; Phase 6 checks it against MINE_SPEC_TIER=0, Phase 7 gates it.
 */
#ifndef MINE_SPEC_H
#define MINE_SPEC_H

static int mine_spec_tier(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MINE_SPEC_TIER");
        on = e && atoi(e) != 0;
        if (on) fprintf(stderr, "[mine] speculative drafts allowed beside a partial CUDA expert tier (MINE_SPEC_TIER=1)\n");
    }
    return on;
}

#endif /* MINE_SPEC_H */

#ifndef __GATHER_EXT_H_
#define __GATHER_EXT_H_

/* Options of the extended experiments (src/gather_ext.cc), set by main.c.
 * A negative fma/loads, order == 0, distinct == 0 and chain == 0 mean "off". */
typedef struct {
    int stride;    /* -s: lane distance in elements */
    int elems;     /* --elems: data array size in elements (L1-resident) */
    int fma;       /* --fma N */
    int loads;     /* --loads N */
    char order;    /* --order a|b|c */
    int dist;      /* --dist d (order c) */
    int distinct;  /* --distinct K */
    int shuffle;   /* --shuffle (distinct) */
    int chain;     /* --chain */
} ext_opts_t;

#ifdef __cplusplus
extern "C" {
#endif
int gather_ext_run(const ext_opts_t* o);
#ifdef __cplusplus
}
#endif

#endif

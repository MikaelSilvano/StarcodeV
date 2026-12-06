/*
** sv_alloc.h -- checked malloc, calloc and realloc for the host code.
**
** StarcodeV can't do anything useful once an allocation fails, and a NULL
** that slips through only shows up later as a segmentation fault somewhere
** else. These wrappers print the call site and the request size, then exit.
** A zero-byte request is passed through unchecked, since malloc(0) is allowed
** to return NULL.
*/
#ifndef _SV_ALLOC_HEADER
#define _SV_ALLOC_HEADER

#include <stdio.h>
#include <stdlib.h>

static inline void *sv_alloc_check(void *p, size_t n, const char *what,
                                   const char *file, int line) {
    if (p == NULL && n > 0) {
        fprintf(stderr, "starcodev: %s of %zu bytes failed (%s:%d)\n",
                what, n, file, line);
        exit(EXIT_FAILURE);
    }
    return p;
}

#define sv_malloc(n)     sv_alloc_check(malloc(n), (size_t)(n), "malloc", __FILE__, __LINE__)
#define sv_calloc(k, n)  sv_alloc_check(calloc((k), (n)), (size_t)(k) * (size_t)(n), "calloc", __FILE__, __LINE__)
#define sv_realloc(p, n) sv_alloc_check(realloc((p), (n)), (size_t)(n), "realloc", __FILE__, __LINE__)

#endif

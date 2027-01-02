/* For cross/build.sh only: the two functions tract-linalg's SVE kernels take from <string.h>. */
#ifndef RASPIDR_CROSS_STRING_H
#define RASPIDR_CROSS_STRING_H
#include <stddef.h>
void *memcpy(void *restrict dst, const void *restrict src, size_t n);
void *memset(void *dst, int c, size_t n);
#endif

/* For cross/build.sh only: clang leaves <stddef.h> to the system on musl targets, and the build has no sysroot. */
#ifndef RASPIDR_CROSS_STDDEF_H
#define RASPIDR_CROSS_STDDEF_H
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;
typedef __WCHAR_TYPE__ wchar_t;
#define NULL ((void *)0)
#define offsetof(t, m) __builtin_offsetof(t, m)
#endif

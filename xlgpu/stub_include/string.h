/* Minimal libc stub: declarations only; tex_harness.c defines them. */
#pragma once
#include <stddef.h>
void* memset(void* d, int v, size_t n);
void* memcpy(void* d, const void* s, size_t n);
int memcmp(const void* a, const void* b, size_t n);

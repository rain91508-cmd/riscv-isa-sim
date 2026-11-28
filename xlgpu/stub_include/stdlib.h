/* Minimal libc stub for the bare-metal harness: tex_pattern.h includes
 * <stdlib.h> for malloc/free; the harness provides a bump allocator. */
#pragma once
#include <stddef.h>
void* malloc(size_t n);
void free(void* p);

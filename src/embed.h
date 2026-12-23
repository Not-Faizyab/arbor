// How to place a file inside the program: Windows names its read-only data section differently.
#pragma once
#if defined(_WIN32)
#define ARBOR_DATA_SECTION ".section .rdata,\"dr\"\n"
#define ARBOR_CODE_SECTION ".text\n"
#else
#define ARBOR_DATA_SECTION ".section .rodata\n"
#define ARBOR_CODE_SECTION ".previous\n"
#endif

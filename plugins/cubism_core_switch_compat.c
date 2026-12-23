// Switch 上链接 Linux/aarch64 版 libLive2DCubismCore.a 的兼容垫片。
// 该静态库的 PlatformLogger_Linux.c.o 引用了 glibc 的 `stdout` 数据符号，
// 而 devkitA64 的 newlib 把 stdout 定义成宏（_REENT_STDOUT），没有导出同名符号；
// 这里提供一个普通的 `FILE *stdout` 全局变量并指向 newlib 当前 stdout 流。
#if defined(__SWITCH__) || defined(_KRKRSDL3_SWITCH)
#include <stdio.h>
#include <sys/reent.h>

#ifdef stdout
#undef stdout
#endif

FILE *stdout = NULL;

__attribute__((constructor)) static void krkr_cubism_stdout_init(void)
{
    stdout = _REENT_STDOUT(_REENT);
}
#endif

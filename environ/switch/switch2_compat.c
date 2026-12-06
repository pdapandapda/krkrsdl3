// Switch 2 (libounce / portlibs/switch2) 专用兼容层。
//
// 只在 NINTENDO_SWITCH2 时参与编译（cmake_environ.txt），Switch 1 不受影响。
//
// 背景：portlibs/switch2 的 ffmpeg 端口（libavformat 63.1.101）里，
// os_support.o 定义了 ff_getaddrinfo / ff_gai_strerror / ff_freeaddrinfo /
// ff_socket_nonblock，却漏了 ff_getnameinfo；而 network.o、rtsp.o 仍然引用它
// （portlibs/switch 的 ffmpeg 61.x 里 os_support.o 是有的）。
// 静态链接时这两个目标文件一定会被协议注册表拉进来，于是整条链接报
// `undefined reference to ff_getnameinfo`。
//
// 这里按 ffmpeg 上游 libavformat/os_support.c 里的等价逻辑补一个实现：
// 只做数值形式（NI_NUMERICHOST / NI_NUMERICSERV 的行为），不查 DNS，
// 与上游在 HAVE_GETNAMEINFO=0 时的语义一致。

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>

#ifndef EAI_FAMILY
#  define EAI_FAMILY (-6)
#endif
#ifndef EAI_FAIL
#  define EAI_FAIL (-4)
#endif

int ff_getnameinfo(const struct sockaddr *sa, socklen_t salen,
                   char *host, size_t hostlen,
                   char *serv, size_t servlen, int flags);

int ff_getnameinfo(const struct sockaddr *sa, socklen_t salen,
                   char *host, size_t hostlen,
                   char *serv, size_t servlen, int flags)
{
    (void)flags;

    if (!sa)
        return EAI_FAIL;

    switch (sa->sa_family)
    {
    case AF_INET:
    {
        if (salen < (socklen_t)sizeof(struct sockaddr_in))
            return EAI_FAMILY;
        const struct sockaddr_in* sin = (const struct sockaddr_in*)sa;
        if (host && hostlen)
        {
            if (!inet_ntop(AF_INET, &sin->sin_addr, host, (socklen_t)hostlen))
                return EAI_FAIL;
        }
        if (serv && servlen)
            snprintf(serv, servlen, "%u", (unsigned)ntohs(sin->sin_port));
        return 0;
    }
    case AF_INET6:
    {
        if (salen < (socklen_t)sizeof(struct sockaddr_in6))
            return EAI_FAMILY;
        const struct sockaddr_in6* sin6 = (const struct sockaddr_in6*)sa;
        if (host && hostlen)
        {
            if (!inet_ntop(AF_INET6, &sin6->sin6_addr, host, (socklen_t)hostlen))
                return EAI_FAIL;
        }
        if (serv && servlen)
            snprintf(serv, servlen, "%u", (unsigned)ntohs(sin6->sin6_port));
        return 0;
    }
    default:
        return EAI_FAMILY;
    }
}

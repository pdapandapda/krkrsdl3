// 极简 spdlog 兼容日志（Live2D 插件移植自 PocketKrKr，原用 spdlog/fmt）。
// 只支持 "{}" 占位符；输出到 stderr，同时进入引擎日志（TVPAddLog 在 cpp 里调用）。
#pragma once
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

namespace live2d_log_impl
{
inline void appendFmt(std::ostringstream &os, const char *fmt, size_t len)
{
    os.write(fmt, static_cast<std::streamsize>(len));
}
template <typename T, typename... Rest>
void appendFmt(std::ostringstream &os, const char *fmt, size_t len, const T &value, const Rest &...rest)
{
    size_t pos = 0;
    while (pos + 1 < len && !(fmt[pos] == '{' && fmt[pos + 1] == '}'))
        ++pos;
    if (pos + 1 < len)
    {
        os.write(fmt, static_cast<std::streamsize>(pos));
        os << value;
        appendFmt(os, fmt + pos + 2, len - pos - 2, rest...);
    }
    else
    {
        appendFmt(os, fmt, len);
    }
}
inline void emit(const char *level, const std::string &msg)
{
    std::fprintf(stderr, "[krkrlive2d][%s] %s\n", level, msg.c_str());
    std::fflush(stderr);
}
} // namespace live2d_log_impl

namespace spdlog
{
template <typename... Args>
inline void logf(const char *level, const char *fmt, const Args &...args)
{
    if (!fmt)
        return;
    const size_t len = std::strlen(fmt);
    std::ostringstream os;
    live2d_log_impl::appendFmt(os, fmt, len, args...);
    live2d_log_impl::emit(level, os.str());
}
template <typename... Args> inline void debug(const char *fmt, const Args &...args) { logf("debug", fmt, args...); }
template <typename... Args> inline void info(const char *fmt, const Args &...args) { logf("info", fmt, args...); }
template <typename... Args> inline void warn(const char *fmt, const Args &...args) { logf("warn", fmt, args...); }
template <typename... Args> inline void error(const char *fmt, const Args &...args) { logf("error", fmt, args...); }
} // namespace spdlog

#define L2D_LOGI(...) ::spdlog::info(__VA_ARGS__)
#define L2D_LOGW(...) ::spdlog::warn(__VA_ARGS__)

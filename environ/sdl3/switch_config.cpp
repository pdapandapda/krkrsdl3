#ifdef _KRKRSDL3_SWITCH

#include "switch_config.h"

#include <cstdio>
#include <string>

namespace krkrsdl3 {
namespace {

std::string Trim(const std::string& in)
{
    size_t b = in.find_first_not_of(" \t\r\n");
    if (b == std::string::npos)
        return std::string();
    size_t e = in.find_last_not_of(" \t\r\n");
    return in.substr(b, e - b + 1);
}

} // namespace

SwitchConfig LoadSwitchConfig()
{
    SwitchConfig cfg;
    std::FILE* fp = std::fopen(kSwitchConfigPath, "r");
    if (!fp)
        return cfg;

    char buf[1024];
    while (std::fgets(buf, sizeof(buf), fp))
    {
        std::string line = Trim(buf);
        if (line.empty() || line[0] == '#' || line[0] == ';' || line[0] == '[')
            continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos)
            continue;
        const std::string key = Trim(line.substr(0, eq));
        std::string val = Trim(line.substr(eq + 1));
        // 允许写成 "路径" 带引号
        if (val.size() >= 2 && val.front() == '"' && val.back() == '"')
            val = val.substr(1, val.size() - 2);
        if (key == "renderer")
            cfg.renderer = val;
        else if (key == "last_target")
            cfg.last_target = val;
        else if (key == "fps")
            cfg.show_fps = !(val == "0" || val == "off" || val == "false" || val == "no");
        else if (key == "perf")
            cfg.perf = !(val == "0" || val == "off" || val == "false" || val == "no");
        else if (key == "logfile")
            cfg.logfile = !(val == "0" || val == "off" || val == "false" || val == "no");
    }
    std::fclose(fp);
    return cfg;
}

void SaveSwitchConfig(const SwitchConfig& cfg)
{
    std::FILE* fp = std::fopen(kSwitchConfigPath, "w");
    if (!fp)
        return;
    std::fprintf(fp, "# krkrsdl3 - 内置选择器写出的配置\n");
    std::fprintf(fp, "# renderer: auto / vulkan / opengl / software\n");
    std::fprintf(fp, "# perf=1: 输出 [perf]/[vkprof] 每帧耗时分解（排查卡顿用，平时保持 0）\n");
    std::fprintf(fp, "# logfile=1: 把日志镜像到 sdmc:/krkrsdl3.log（排查启动闪退用，平时保持 0）\n");
    std::fprintf(fp, "renderer=%s\n", cfg.renderer.empty() ? "auto" : cfg.renderer.c_str());
    std::fprintf(fp, "fps=%d\n", cfg.show_fps ? 1 : 0);
    std::fprintf(fp, "perf=%d\n", cfg.perf ? 1 : 0);
    std::fprintf(fp, "logfile=%d\n", cfg.logfile ? 1 : 0);
    std::fprintf(fp, "last_target=%s\n", cfg.last_target.c_str());
    std::fclose(fp);
}

} // namespace krkrsdl3

#endif

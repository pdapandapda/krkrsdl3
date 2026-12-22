// krkr kernel entry for the unified vnrun frontend.
//
// krkrsdl3 is an SDL3 callback-style app (SDL_MAIN_USE_CALLBACKS): upstream
// links sdl3_entry.cpp which lets SDL_main.h synthesize main() and calls
// SDL_EnterAppMainCallbacks(SDL_AppInit, ...). For the shared-library build we
// drop sdl3_entry.cpp and invoke SDL_EnterAppMainCallbacks ourselves from the
// exported vn_kernel_api entry.
#define SDL_MAIN_USE_CALLBACKS
#define SDL_MAIN_NOIMPL
#include <SDL3/SDL_main.h>

#include <dirent.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

#include "vn_kernel.h"

static bool is_regular_file(const char *p)
{
    struct stat st;
    return p && stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static bool is_directory(const char *p)
{
    struct stat st;
    return p && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string join(const std::string &dir, const char *name)
{
    return dir + "/" + name;
}

static bool has_suffix_ci(const std::string &s, const char *suffix)
{
    size_t sl = strlen(suffix);
    if (s.size() <= sl) return false;
    return strcasecmp(s.c_str() + s.size() - sl, suffix) == 0;
}

// Resolve a user path (file or directory) to the .xp3 archive KiriKiri loads.
static bool resolve_xp3(const std::string &path, std::string &out)
{
    if (is_regular_file(path.c_str())) {
        out = path;
        return true;
    }
    if (!is_directory(path.c_str())) return false;

    if (is_regular_file(join(path, "data.xp3").c_str())) {
        out = join(path, "data.xp3");
        return true;
    }
    if (is_regular_file(join(path, "GameData/data.xp3").c_str())) {
        out = join(path, "GameData/data.xp3");
        return true;
    }

    // otherwise first *.xp3 in name order
    std::vector<std::string> found;
    DIR *d = opendir(path.c_str());
    if (!d) return false;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        std::string full = join(path, de->d_name);
        if (has_suffix_ci(full, ".xp3") && is_regular_file(full.c_str()))
            found.push_back(full);
    }
    closedir(d);
    if (found.empty()) return false;
    std::sort(found.begin(), found.end());
    out = found.front();
    return true;
}

static int krkr_kernel_run(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "krkr kernel: missing game path\n");
        return 2;
    }
    std::string entry;
    if (!resolve_xp3(argv[1], entry)) {
        fprintf(stderr, "krkr kernel: no .xp3 archive found under: %s\n", argv[1]);
        return 2;
    }

    // -silent：SDL 初始化音频前把驱动设为 dummy（与上游说明一致）
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-silent") == 0 || strncmp(argv[i], "-silent=", 8) == 0)
            setenv("SDL_AUDIODRIVER", "dummy", 0);
    }

    // krkrsdl3: krkrsdl3 <data.xp3> [extra options...]
    // argv[0] 必须是真实可执行文件的绝对路径：krkrsdl3 用 argv[0] 计算
    // TVPNativeExeDir，再据此定位旁边的 Res/（字体/光标）；给个裸名字会得到
    // 空的 exe 目录并在启动时报 'Not supported media type ""'。
    char exe_buf[PATH_MAX];
    ssize_t exe_len = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    std::string argv0 = "krkrsdl3";
    if (exe_len > 0) {
        exe_buf[exe_len] = '\0';
        argv0 = exe_buf;
    }

    std::vector<char *> args;
    args.push_back((char *)argv0.c_str());
    args.push_back((char *)entry.c_str());
    for (int i = 2; i < argc; i++) args.push_back(argv[i]);
    args.push_back(nullptr);

    return SDL_EnterAppMainCallbacks((int)args.size() - 1, args.data(),
                                     SDL_AppInit, SDL_AppIterate,
                                     SDL_AppEvent, SDL_AppQuit);
}

static const vn_kernel_api g_api = {
    VN_KERNEL_ABI_VERSION,
    "krkr",
    "KiriKiri (krkrsdl3)",
    "KiriKiri (吉里吉里) .xp3 script engine",
    krkr_kernel_run,
};

VN_KERNEL_EXPORT const vn_kernel_api *vn_kernel_get_api(void)
{
    return &g_api;
}

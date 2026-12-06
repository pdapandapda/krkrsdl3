#ifdef _KRKRSDL3_SWITCH

#include "switch_launcher.h"
#include "switch_config.h"

#include <SDL3/SDL.h>
#include <SDL3_ttf/SDL_ttf.h>
#include <switch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <vector>

extern "C" void SwitchPumpNativeTouch(void (*cb)(uint64_t id, float x, float y, int type));
// 与真实运行时同一个探测函数（switch_core.cpp）：核掩码随启动方式/机型变化
extern "C" int SwitchAvailableCoreCount(u64* out_mask);
// 系统语言是否为中文（跟随主机设置：简中/繁中/港台都算中文）
extern "C" int SwitchSystemLanguageIsChinese(void);

// 界面语言：默认中文，主机不是中文环境时整块切成英文。
// 用 Tr("中文", "English") 在调用点就地取，字符串不集中到表里，
// 以后加一句文案不用再回头改索引。
static bool g_ui_en = false;
static inline const char* Tr(const char* zh, const char* en)
{
    return g_ui_en ? en : zh;
}

namespace krkrsdl3 {
namespace {

enum class EntryType {
    ParentDir, // .. 返回上级
    Directory, // 普通子目录（A 进入，Y 直接作为游戏目录运行）
    LaunchFile // data.xp3 / startup.tjs / *.xp3（A 直接启动）
};

struct BrowserEntry {
    EntryType type;
    std::string name;      // 显示名称
    std::string full_path; // 完整路径
    std::string tag;       // 右侧标签
};

struct TouchTapState {
    bool tapped = false;
    float x = 0.0f;
    float y = 0.0f;
};

static TouchTapState g_tap;

// 逻辑坐标(1280x720) → 实际输出的缩放系数。TV 1080p 时为 1.5。
// 文字按 1/scale 的尺寸绘制，配合 render scale 就能以原生分辨率出字，
// 在 1080p 上不会糊成一片。
static float g_ui_scale = 1.0f;

enum class LauncherPage { Browse, Settings };

// 设置页：渲染后端选项。auto = 跟随默认（Switch 上优先 vulkan）
struct RendererOption {
    const char* key;  // 写进 ini 的值
    const char* label_zh;
    const char* label_en;
    const char* desc_zh;
    const char* desc_en;
};

static const RendererOption kRendererOptions[] = {
    {"auto", "自动（推荐）", "Auto (recommended)",
     "跟随默认：Switch 上优先 vulkan，不可用时自动回退",
     "Follow the default: prefer vulkan, fall back when unavailable"},
    {"vulkan", "vulkan", "vulkan",
     "NVK 原生 Vulkan：最快，日常用这个",
     "Native NVK Vulkan: fastest, use this by default"},
    {"opengl", "opengl", "opengl",
     "EGL / GLES：兼容性更好，但明显更卡",
     "EGL / GLES: better compatibility, noticeably slower"},
    {"software", "software", "software",
     "CPU 软渲染：最慢，仅作应急",
     "CPU rasterizer: slowest, emergency only"},
};
static constexpr int kRendererOptionCount =
    static_cast<int>(sizeof(kRendererOptions) / sizeof(kRendererOptions[0]));

static int RendererIndexOf(const std::string& value)
{
    if (value.empty())
        return 0;
    for (int i = 0; i < kRendererOptionCount; ++i) {
        if (value == kRendererOptions[i].key)
            return i;
    }
    return 0;
}

// 右上角设置齿轮的位置（逻辑坐标 1280x720）。绘制与触屏命中都用这一份。
constexpr float kGearCx = 1280.0f - 56.0f;
constexpr float kGearCy = 43.0f;
constexpr float kGearRadius = 20.0f;
constexpr float kGearHitR = 30.0f;

// 齿轮是程序化生成的贴图：8 个梯形齿 + 圆盘 + 中心孔。
// 不用 SDL_RenderGeometry —— Switch 2 走软件渲染器（画进 SDL_Surface），
// 软件渲染器不支持 geometry；贴图方式在两个后端上都成立。
// 生成时按 4 倍超采样，缩小采样时自带抗锯齿。
static SDL_Texture* g_gearTexture[2] = {nullptr, nullptr};
static int g_gearTextureKey[2] = {-1, -1};

static int GearPixelSize(float radius, float scale)
{
    return static_cast<int>(radius * 1.10f * 2.0f * scale * 4.0f);
}

static SDL_Texture* GetGearTexture(SDL_Renderer* renderer, float radius, bool hot, float scale)
{
    const int idx = hot ? 1 : 0;
    const int key = GearPixelSize(radius, scale);
    if (g_gearTexture[idx] && g_gearTextureKey[idx] == key)
        return g_gearTexture[idx];

    if (g_gearTexture[idx]) {
        SDL_DestroyTexture(g_gearTexture[idx]);
        g_gearTexture[idx] = nullptr;
    }

    const int px = key;
    SDL_Surface* s = SDL_CreateSurface(px, px, SDL_PIXELFORMAT_RGBA32);
    if (!s)
        return nullptr;

    const float c = px * 0.5f;
    const float R = c / 1.10f;            // 外齿半径 1.10R 正好贴边
    constexpr float kToothHalf = 0.115f;  // 每个齿的半角
    constexpr float kTeeth = 8.0f;
    const float step = 6.2831853f / kTeeth;

    const int bodyR = hot ? 158 : 204, bodyG = hot ? 209 : 217, bodyB = hot ? 255 : 237;
    const int holeR = 30, holeG = 36, holeB = 52;

    SDL_LockSurface(s);
    auto* base = static_cast<u8*>(s->pixels);
    for (int y = 0; y < px; ++y) {
        u8* row = base + static_cast<size_t>(y) * s->pitch;
        const float dy = (y + 0.5f) - c;
        for (int x = 0; x < px; ++x) {
            const float dx = (x + 0.5f) - c;
            const float r = std::sqrt(dx * dx + dy * dy);

            bool inside = r <= 0.86f * R;
            if (!inside && r <= 1.10f * R) {
                const float a = std::atan2(dy, dx);
                float m = std::fmod(a + step * 0.5f, step);
                if (m < 0.0f)
                    m += step;
                if (std::fabs(m - step * 0.5f) <= kToothHalf)
                    inside = true;
            }
            if (!inside)
                continue;

            const bool isHole = r <= 0.34f * R;
            row[x * 4 + 0] = static_cast<u8>(isHole ? holeR : bodyR);
            row[x * 4 + 1] = static_cast<u8>(isHole ? holeG : bodyG);
            row[x * 4 + 2] = static_cast<u8>(isHole ? holeB : bodyB);
            row[x * 4 + 3] = 255;
        }
    }
    SDL_UnlockSurface(s);

    SDL_Texture* tex = SDL_CreateTextureFromSurface(renderer, s);
    SDL_DestroySurface(s);
    g_gearTexture[idx] = tex;
    g_gearTextureKey[idx] = key;
    return tex;
}

static void DrawGear(SDL_Renderer* renderer, float cx, float cy, float radius, bool hot, float scale)
{
    SDL_Texture* tex = GetGearTexture(renderer, radius, hot, scale > 0.0f ? scale : 1.0f);
    if (!tex)
        return;
    const float outer = radius * 1.10f;
    const SDL_FRect dst{cx - outer, cy - outer, outer * 2.0f, outer * 2.0f};
    SDL_RenderTexture(renderer, tex, nullptr, &dst);
}

static void LauncherTouchCallback(uint64_t /*id*/, float x, float y, int type)
{
    if (type == 3) {
        g_tap.tapped = true;
        g_tap.x = x;
        g_tap.y = y;
    }
}

static bool FileExists(const std::string& path)
{
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool DirExists(const std::string& path)
{
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string NormalizeDir(const std::string& path)
{
    if (path.empty() || path == "sdmc:" || path == "sdmc:/")
        return "sdmc:/";
    std::string res = path;
    while (res.size() > 6 && res.back() == '/')
        res.pop_back();
    return res;
}

static std::string GetParentDir(const std::string& current)
{
    std::string norm = NormalizeDir(current);
    if (norm == "sdmc:/")
        return "sdmc:/";
    size_t pos = norm.find_last_of('/');
    if (pos == std::string::npos || pos <= 5) // "sdmc:/" 的 '/' 在索引 5
        return "sdmc:/";
    return norm.substr(0, pos);
}

// 摇杆死区与游戏内保持一致（15% 径向），幅值映射到 0..1
static float StickAxis(int32_t raw)
{
    float v = static_cast<float>(raw) / 32767.0f;
    if (v < -1.0f) v = -1.0f;
    if (v > 1.0f) v = 1.0f;
    return v;
}

static bool HasGameMarker(const std::string& dir_path)
{
    std::string base = (dir_path == "sdmc:/") ? "sdmc:/" : (dir_path + "/");
    return FileExists(base + "data.xp3") || FileExists(base + "startup.tjs");
}

// 上次运行的目标是不是"启动文件"（data.xp3 / startup.tjs / *.xp3）。
// 这类路径要按"游戏目录"来预选，不能直接高亮文件本身。
static bool IsLaunchTargetName(const std::string& path)
{
    const size_t slash = path.find_last_of('/');
    const std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
    if (strcasecmp(name.c_str(), "startup.tjs") == 0)
        return true;
    const size_t len = name.size();
    return len > 4 && strcasecmp(name.c_str() + len - 4, ".xp3") == 0;
}

std::vector<BrowserEntry> ListDirectory(const std::string& current_dir)
{
    std::string norm = NormalizeDir(current_dir);
    std::vector<BrowserEntry> entries;

    if (norm != "sdmc:/") {
        entries.push_back({EntryType::ParentDir,
                           std::string(".. ") + Tr("（返回上一级目录）", "(parent directory)"),
                           GetParentDir(norm), Tr("B 返回", "B back")});
    }

    DIR* dir = opendir(norm.c_str());
    if (!dir)
        return entries;

    std::string base = (norm == "sdmc:/") ? "sdmc:/" : (norm + "/");
    std::vector<BrowserEntry> dirs;
    std::vector<BrowserEntry> files;

    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        const char* dname = ent->d_name;
        if (dname[0] == '.')
            continue;

        std::string full = base + dname;
        if (DirExists(full)) {
            bool is_game = HasGameMarker(full);
            dirs.push_back({
                EntryType::Directory,
                std::string(dname) + "/",
                full,
                is_game ? Tr("[目录 - 可启动]  A打开 / Y运行", "[dir - launchable]  A open / Y run")
                        : Tr("[目录]  A打开 / Y运行", "[dir]  A open / Y run")
            });
        } else if (FileExists(full)) {
            size_t len = std::strlen(dname);
            bool is_xp3 = (len > 4 && strcasecmp(dname + len - 4, ".xp3") == 0);
            bool is_tjs = (strcasecmp(dname, "startup.tjs") == 0);
            if (is_xp3 || is_tjs) {
                files.push_back({
                    EntryType::LaunchFile,
                    dname,
                    full,
                    is_tjs ? Tr("[入口脚本]  A启动", "[entry script]  A launch")
                           : Tr("[XP3封包]  A启动", "[XP3 pack]  A launch")
                });
            }
        }
    }
    closedir(dir);

    auto by_name = [](const BrowserEntry& a, const BrowserEntry& b) {
        return strcasecmp(a.name.c_str(), b.name.c_str()) < 0;
    };
    std::sort(dirs.begin(), dirs.end(), by_name);
    std::sort(files.begin(), files.end(), by_name);

    entries.insert(entries.end(), dirs.begin(), dirs.end());
    entries.insert(entries.end(), files.begin(), files.end());
    return entries;
}

static void DrawText(SDL_Renderer* renderer, TTF_Font* font, const std::string& text,
                     float x, float y, SDL_Color color)
{
    if (!font || text.empty())
        return;
    SDL_Surface* surf = TTF_RenderText_Blended(font, text.c_str(), text.size(), color);
    if (!surf)
        return;
    SDL_Texture* tex = SDL_CreateTextureFromSurface(renderer, surf);
    if (tex) {
        // 字形已按 g_ui_scale 放大过；这里按 1/scale 落位，
        // 布局坐标仍是 1280x720 那一套。
        const float inv = (g_ui_scale > 0.0f) ? (1.0f / g_ui_scale) : 1.0f;
        SDL_FRect dst{x, y, static_cast<float>(surf->w) * inv, static_cast<float>(surf->h) * inv};
        SDL_RenderTexture(renderer, tex, nullptr, &dst);
        SDL_DestroyTexture(tex);
    }
    SDL_DestroySurface(surf);
}

} // namespace

bool RunSwitchGameLauncher(std::string& out_target_path, SwitchConfig& cfg)
{
    g_ui_en = (SwitchSystemLanguageIsChinese() == 0);
    if (!TTF_Init()) {
        SDL_Log("[LAUNCHER] TTF_Init failed: %s", SDL_GetError());
        return false;
    }

    // 按当前运行模式取原生分辨率：便携 1280x720，TV(dock) 1920x1080。
    // 以前固定建 1920x1080 的窗，但 SDL/VI 那层实际只拿到 720p 的 NWindow，
    // 于是 1280x720 的画面就贴在 1080p 屏幕左上角，只占 2/3，右下全黑。
    int native_w = 1280, native_h = 720;
    {
        const AppletOperationMode mode = appletGetOperationMode();
        if (mode != AppletOperationMode_Handheld) {
            native_w = 1920;
            native_h = 1080;
        }
        SDL_Log("[LAUNCHER] operation mode=%d (%s) native=%dx%d",
                (int)mode, mode == AppletOperationMode_Handheld ? "handheld" : "tv",
                native_w, native_h);
    }

    SDL_Window* win = nullptr;
    SDL_Surface* canvas = nullptr;
    SDL_Renderer* renderer = nullptr;

#if defined(_KRKRSDL3_SWITCH2)
    // Switch 2（libounce / VI2）上 SDL 那条路走不通：默认 NWindow 没有 binder
    // 缓冲队列，SDL 的 Switch 视频驱动和 EGL 都靠 dequeue/queue 提交画面，
    // 这些调用在 Switch 2 上会失败 —— renderer 建得出来、present 却什么都不
    // 上屏，表现就是"选择器没有渲染"、全黑。
    // 改用 libnx 的软件 framebuffer（framebuffer.h 明确说明这是 Switch 2 上
    // 唯一可用的路径）：CPU 画到 SDL_Surface，再 framebufferBegin/End 提交。
    canvas = SDL_CreateSurface(native_w, native_h, SDL_PIXELFORMAT_RGBA32);
    if (!canvas) {
        SDL_Log("[LAUNCHER] SDL_CreateSurface failed: %s", SDL_GetError());
        TTF_Quit();
        return false;
    }
    renderer = SDL_CreateSoftwareRenderer(canvas);
    if (!renderer) {
        SDL_Log("[LAUNCHER] SDL_CreateSoftwareRenderer failed: %s", SDL_GetError());
        SDL_DestroySurface(canvas);
        TTF_Quit();
        return false;
    }

    Framebuffer fb{};
    const bool fb_ok = R_SUCCEEDED(framebufferCreate(&fb, nwindowGetDefault(), native_w, native_h,
                                                     PIXEL_FORMAT_RGBA_8888, 2)) &&
                       R_SUCCEEDED(framebufferMakeLinear(&fb));
    SDL_Log("[LAUNCHER] software canvas %dx%d, framebuffer ok=%d", native_w, native_h, (int)fb_ok);

    auto presentCanvas = [&]() {
        if (!fb_ok)
            return;
        u32 stride = 0;
        void* dst = framebufferBegin(&fb, &stride);
        if (!dst)
            return;
        const auto* src = static_cast<const u8*>(canvas->pixels);
        for (int y = 0; y < native_h; ++y)
            std::memcpy(static_cast<u8*>(dst) + static_cast<size_t>(y) * stride,
                        src + static_cast<size_t>(y) * canvas->pitch,
                        static_cast<size_t>(native_w) * 4);
        framebufferEnd(&fb);
    };
#else
    win = SDL_CreateWindow("Kirikiri SDL3 Launcher", native_w, native_h,
                           SDL_WINDOW_FULLSCREEN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_OPENGL);
    if (!win) {
        SDL_Log("[LAUNCHER] SDL_CreateWindow failed: %s", SDL_GetError());
        TTF_Quit();
        return false;
    }

    // 列出可用驱动并逐个显式尝试，失败原因逐条打进日志 —— 否则只有一句
    // "Couldn't find matching render driver"，什么也判断不了。
    {
        const int driver_count = SDL_GetNumRenderDrivers();
        for (int i = 0; i < driver_count; ++i)
            SDL_Log("[LAUNCHER] render driver[%d]=%s", i, SDL_GetRenderDriver(i));

        // 先确保 EGL 已加载（建 GL 上下文之前）
        if (!SDL_GL_LoadLibrary(nullptr))
            SDL_Log("[LAUNCHER] SDL_GL_LoadLibrary failed: %s", SDL_GetError());
        else
            SDL_Log("[LAUNCHER] SDL_GL_LoadLibrary ok");

        static const char* kRendererCandidates[] = {nullptr, "opengles2", "opengl", "gpu", "software"};
        for (const char* name : kRendererCandidates) {
            renderer = SDL_CreateRenderer(win, name);
            SDL_Log("[LAUNCHER] SDL_CreateRenderer(%s) -> %s", name ? name : "auto",
                    renderer ? "OK" : SDL_GetError());
            if (renderer)
                break;
        }
    }
    if (!renderer) {
        SDL_Log("[LAUNCHER] no usable SDL render driver, giving up");
        SDL_DestroyWindow(win);
        TTF_Quit();
        return false;
    }
    SDL_SetRenderVSync(renderer, 1);

    auto presentCanvas = [&]() { SDL_RenderPresent(renderer); };
#endif

    // 布局坐标固定按 1280x720 写，实际输出由 render scale 拉伸到原生分辨率
    // （便携 1.0x，TV 1.5x）。不用 logical presentation：Switch 后端上它
    // 既没生效也掩盖了真实输出尺寸。
    float applied_scale = 0.0f;
    int applied_out_w = 0, applied_out_h = 0;
    auto apply_output_scale = [&]() {
        int ow = 0, oh = 0;
        SDL_GetRenderOutputSize(renderer, &ow, &oh);
        if (ow <= 0 || oh <= 0)
            return;
        if (ow == applied_out_w && oh == applied_out_h)
            return;
        applied_out_w = ow;
        applied_out_h = oh;
        applied_scale = static_cast<float>(ow) / 1280.0f;
        const float sy = static_cast<float>(oh) / 720.0f;
        SDL_SetRenderViewport(renderer, nullptr);
        SDL_SetRenderScale(renderer, applied_scale, sy);
        SDL_Log("[LAUNCHER] output=%dx%d scale=%.2fx%.2f (logical 1280x720)",
                ow, oh, applied_scale, sy);
    };
    apply_output_scale();
    g_ui_scale = (applied_scale > 0.0f) ? applied_scale : 1.0f;

    const char* font_candidates[] = {
        "romfs:/DroidSansFallback.ttf",
        "sdmc:/switch/krkrsdl3/DroidSansFallback.ttf",
        "sdmc:/DroidSansFallback.ttf"
    };
    TTF_Font* font_title = nullptr;
    TTF_Font* font_item = nullptr;
    TTF_Font* font_sub = nullptr;
    for (const char* fp : font_candidates) {
        if (FileExists(fp)) {
            // 按输出缩放放大字号，配合 DrawText 里的 1/scale 落位，
            // 1080p 下文字是原生像素而不是 1.5 倍拉伸的位图
            const float s = g_ui_scale;
            font_title = TTF_OpenFont(fp, static_cast<float>(28) * s);
            font_item = TTF_OpenFont(fp, static_cast<float>(23) * s);
            font_sub = TTF_OpenFont(fp, static_cast<float>(18) * s);
            if (font_item)
                break;
        }
    }

    PadState pad;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&pad);

    std::string current_dir = DirExists("sdmc:/kirikiri") ? "sdmc:/kirikiri" : "sdmc:/";

    // 上次跑过的目标：把光标停在它上面，但**不停在启动文件本身**。
    // 上次是 sdmc:/kirikiri/motoyan/data.xp3 这种启动文件时，如果直接高亮
    // data.xp3，玩家一进来按一下 A 就又把上次的游戏拉起来了（看起来像"自动加载"）。
    // 改成高亮它所在的游戏目录：A 进目录、再 A 启动，两次动作都由玩家确认。
    std::string wanted_path;
    if (!cfg.last_target.empty()) {
        const std::string target = NormalizeDir(cfg.last_target);
        const std::string parent = GetParentDir(target);
        if (IsLaunchTargetName(target)) {
            const std::string grandparent = GetParentDir(parent);
            current_dir = DirExists(grandparent) ? grandparent : current_dir;
            wanted_path = parent;
        } else {
            current_dir = DirExists(parent) ? parent : current_dir;
            wanted_path = target;
        }
    }
    std::vector<BrowserEntry> items = ListDirectory(current_dir);
    int selected = 0;
    int scroll_offset = 0;
    const int visible_rows = 8;

    if (!wanted_path.empty() && !items.empty()) {
        for (size_t i = 0; i < items.size(); ++i) {
            if (NormalizeDir(items[i].full_path) == wanted_path) {
                selected = static_cast<int>(i);
                break;
            }
        }
        if (selected >= visible_rows)
            scroll_offset = selected - visible_rows + 1;
    }

    Uint64 last_repeat_tick = 0;
    bool prev_stick_up = false;
    bool prev_stick_down = false;
    Uint64 action_cooldown_until = SDL_GetTicks() + 250; // 启动后先防抖 250ms，避免 NetLoader 残留按键误触
    bool accepted = false;
    bool running = true;

    LauncherPage page = LauncherPage::Browse;
    int renderer_idx = RendererIndexOf(cfg.renderer);
    int settings_row = 0; // 0 = 渲染后端, 1 = FPS 开关
    Uint64 settings_saved_tick = 0;

    auto change_dir = [&](const std::string& next_dir) {
        current_dir = NormalizeDir(next_dir);
        items = ListDirectory(current_dir);
        selected = 0;
        scroll_offset = 0;
    };

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_WINDOW_RESIZED ||
                       ev.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                // 掌机↔TV 切换后输出尺寸会变，重新算一次缩放
                applied_out_w = applied_out_h = 0;
                apply_output_scale();
            }
        }

        g_tap.tapped = false;
        SwitchPumpNativeTouch(LauncherTouchCallback);

        padUpdate(&pad);
        u64 kDown = padGetButtonsDown(&pad);
        u64 kHeld = padGetButtons(&pad);
        Uint64 now = SDL_GetTicks();

        bool can_act = (now >= action_cooldown_until);

        // ---- 设置页：渲染后端 + FPS 开关，改完立刻写 ini ----
        if (page == LauncherPage::Settings) {
            // 触屏：点行即刻切换；点右上角齿轮返回列表
            if (g_tap.tapped) {
                g_tap.tapped = false;
                const float px = g_tap.x * 1280.0f;
                const float py = g_tap.y * 720.0f;
                const float gx = px - kGearCx, gy = py - kGearCy;
                action_cooldown_until = now + 180;
                if (gx * gx + gy * gy <= kGearHitR * kGearHitR) {
                    page = LauncherPage::Browse;
                    continue;
                }
                if (py >= 140.0f && py <= 218.0f) {
                    settings_row = 0;
                    renderer_idx = (renderer_idx + 1) % kRendererOptionCount;
                    cfg.renderer = kRendererOptions[renderer_idx].key;
                    SaveSwitchConfig(cfg);
                    settings_saved_tick = now;
                    SDL_Log("[LAUNCHER] renderer -> %s (touch)", cfg.renderer.c_str());
                    continue;
                }
                if (py >= 232.0f && py <= 310.0f) {
                    settings_row = 1;
                    cfg.show_fps = !cfg.show_fps;
                    SaveSwitchConfig(cfg);
                    settings_saved_tick = now;
                    SDL_Log("[LAUNCHER] fps -> %d (touch)", (int)cfg.show_fps);
                    continue;
                }
            }
            if (can_act && (kDown & HidNpadButton_Plus)) {
                running = false;
                break;
            }
            if (can_act && (kDown & HidNpadButton_B)) {
                action_cooldown_until = now + 180;
                page = LauncherPage::Browse;
                continue;
            }
            if (can_act && (kDown & (HidNpadButton_AnyUp | HidNpadButton_AnyDown))) {
                action_cooldown_until = now + 150;
                settings_row = (settings_row == 0) ? 1 : 0;
                continue;
            }
            const bool next = (kDown & (HidNpadButton_Right | HidNpadButton_A)) != 0;
            const bool prev = (kDown & HidNpadButton_Left) != 0;
            if (can_act && (next || prev)) {
                action_cooldown_until = now + 180;
                if (settings_row == 0) {
                    renderer_idx = (renderer_idx + (next ? 1 : kRendererOptionCount - 1)) % kRendererOptionCount;
                    cfg.renderer = kRendererOptions[renderer_idx].key;
                    SDL_Log("[LAUNCHER] renderer -> %s (saved to %s)", cfg.renderer.c_str(),
                            kSwitchConfigPath);
                } else {
                    // FPS 是开关，左右都当切换
                    cfg.show_fps = !cfg.show_fps;
                    SDL_Log("[LAUNCHER] fps -> %d (saved to %s)", (int)cfg.show_fps,
                            kSwitchConfigPath);
                }
                SaveSwitchConfig(cfg);
                settings_saved_tick = now;
                continue;
            }

            apply_output_scale();
            SDL_SetRenderDrawColor(renderer, 20, 24, 34, 255);
            SDL_RenderClear(renderer);
            SDL_SetRenderDrawColor(renderer, 30, 36, 52, 255);
            SDL_FRect s_header{0, 0, 1280, 86};
            SDL_RenderFillRect(renderer, &s_header);
            DrawText(renderer, font_title, std::string(Tr("设置", "Settings")), 50.0f, 20.0f,
                     SDL_Color{240, 244, 255, 255});
            DrawText(renderer, font_sub,
                     std::string(Tr("保存到 ", "Saved to ")) + kSwitchConfigPath,
                     50.0f, 56.0f, SDL_Color{150, 162, 185, 255});
            DrawGear(renderer, kGearCx, kGearCy, kGearRadius, true, applied_scale);

            // 两行：0 = 渲染后端，1 = FPS 开关
            const float row_y[2] = {140.0f, 232.0f};
            const float row_h = 78.0f;

            SDL_FRect card0{50.0f, row_y[0], 1180.0f, row_h};
            SDL_SetRenderDrawColor(renderer, settings_row == 0 ? 58 : 40,
                                   settings_row == 0 ? 115 : 48,
                                   settings_row == 0 ? 215 : 66, 255);
            SDL_RenderFillRect(renderer, &card0);
            DrawText(renderer, font_item, std::string(Tr("渲染后端", "Renderer")), 74.0f,
                     row_y[0] + 24.0f, SDL_Color{255, 255, 255, 255});
            DrawText(renderer, font_item,
                     std::string(Tr(kRendererOptions[renderer_idx].label_zh,
                                    kRendererOptions[renderer_idx].label_en)),
                     760.0f, row_y[0] + 24.0f, SDL_Color{255, 255, 255, 255});

            SDL_FRect card1{50.0f, row_y[1], 1180.0f, row_h};
            SDL_SetRenderDrawColor(renderer, settings_row == 1 ? 58 : 40,
                                   settings_row == 1 ? 115 : 48,
                                   settings_row == 1 ? 215 : 66, 255);
            SDL_RenderFillRect(renderer, &card1);
            DrawText(renderer, font_item, std::string(Tr("显示 FPS", "Show FPS")), 74.0f,
                     row_y[1] + 24.0f, SDL_Color{255, 255, 255, 255});
            DrawText(renderer, font_item,
                     std::string(cfg.show_fps ? Tr("开", "On") : Tr("关", "Off")),
                     760.0f, row_y[1] + 24.0f,
                     cfg.show_fps ? SDL_Color{140, 235, 170, 255} : SDL_Color{230, 160, 150, 255});

            // 选中行的说明
            std::string desc;
            if (settings_row == 0)
                desc = std::string(Tr("说明: ", "Note: ")) +
                       Tr(kRendererOptions[renderer_idx].desc_zh,
                          kRendererOptions[renderer_idx].desc_en) +
                       Tr("    （右 / A: 下一个，左: 上一个）",
                          "    (right / A: next, left: previous)");
            else
                desc = std::string(Tr("说明: 屏幕左上角显示帧率；游戏内 Y 键仍可临时切换（不写盘）",
                                      "Note: frame rate at top-left; Y in game still toggles it "
                                      "temporarily (not saved)"));
            DrawText(renderer, font_sub, desc, 50.0f, 342.0f, SDL_Color{185, 198, 224, 255});
            DrawText(renderer, font_sub, std::string(Tr("上 / 下: 选择设置项", "Up / Down: pick a row")),
                     50.0f, 376.0f, SDL_Color{150, 162, 185, 255});

            std::string last_line = Tr("上次运行: ", "Last played: ");
            last_line += cfg.last_target.empty() ? std::string(Tr("（无）", "(none)")) : cfg.last_target;
            DrawText(renderer, font_sub, last_line, 50.0f, 430.0f, SDL_Color{150, 162, 185, 255});

            // 实时核数：hbmenu(applet)=3，Sphaira 应用模式=4，后继机型更多。
            // 与引擎里 TVPGetProcessorNum() 用的是同一个来源。
            {
                u64 mask = 0;
                const int cores = SwitchAvailableCoreCount(&mask);
                char buf[128];
                std::snprintf(buf, sizeof(buf),
                              Tr("可用核心: %d 核（coremask 0x%llx）", "Cores: %d (coremask 0x%llx)"),
                              cores, (unsigned long long)mask);
                DrawText(renderer, font_sub, std::string(buf), 50.0f, 462.0f,
                         SDL_Color{150, 162, 185, 255});
            }

            if (settings_saved_tick != 0 && (now - settings_saved_tick) < 2000) {
                DrawText(renderer, font_sub, std::string(Tr("已保存", "Saved")), 760.0f, 376.0f,
                         SDL_Color{140, 235, 170, 255});
            }

            SDL_SetRenderDrawColor(renderer, 26, 31, 44, 255);
            SDL_FRect s_footer{0, 650, 1280, 70};
            SDL_RenderFillRect(renderer, &s_footer);
            DrawText(renderer, font_sub,
                     Tr("B: 返回列表    +: 退出    改动立即写入 ini，下次启动继续生效",
                        "B: back to list    +: exit    changes are saved to ini immediately"),
                     50.0f, 664.0f, SDL_Color{185, 198, 224, 255});

            presentCanvas();
            SDL_Delay(16);
            continue;
        }

        // 顶栏右上角齿轮（触屏点它进设置）
        if (g_tap.tapped) {
            const float px = g_tap.x * 1280.0f;
            const float py = g_tap.y * 720.0f;
            const float gx = px - kGearCx, gy = py - kGearCy;
            if (gx * gx + gy * gy <= kGearHitR * kGearHitR) {
                g_tap.tapped = false;
                action_cooldown_until = now + 180;
                page = LauncherPage::Settings;
                continue;
            }
        }

        // + 键随时退出；B 键非根目录返回上一级，根目录退出
        if (can_act && (kDown & HidNpadButton_Plus)) {
            running = false;
            break;
        }
        if (can_act && (kDown & HidNpadButton_B)) {
            action_cooldown_until = now + 180;
            if (current_dir != "sdmc:/") {
                change_dir(GetParentDir(current_dir));
                continue;
            } else {
                running = false;
                break;
            }
        }

        // X 键刷新当前目录
        if (can_act && (kDown & HidNpadButton_X)) {
            action_cooldown_until = now + 180;
            change_dir(current_dir);
            continue;
        }

        // - 键进入设置页（渲染后端）
        if (can_act && (kDown & HidNpadButton_Minus)) {
            action_cooldown_until = now + 180;
            page = LauncherPage::Settings;
            continue;
        }

        if (!items.empty()) {
            int total = static_cast<int>(items.size());

            // 左摇杆与 D-pad 等价导航（15% 径向死区，与游戏内一致）。
            // libnx 的 y 正方向是"上"，这里用 sy > 0.5 表示上推。
            const HidAnalogStickState st = padGetStickPos(&pad, 0);
            const float sy = StickAxis(st.y);
            const bool stick_up = (sy > 0.5f);
            const bool stick_down = (sy < -0.5f);

            bool move_up = (kDown & HidNpadButton_AnyUp) != 0 || (stick_up && !prev_stick_up);
            bool move_down = (kDown & HidNpadButton_AnyDown) != 0 || (stick_down && !prev_stick_down);
            prev_stick_up = stick_up;
            prev_stick_down = stick_down;

            if (move_up || move_down) {
                last_repeat_tick = now + 320;
            } else if (now >= last_repeat_tick) {
                if ((kHeld & HidNpadButton_AnyUp) || stick_up) {
                    move_up = true;
                    last_repeat_tick = now + 150;
                } else if ((kHeld & HidNpadButton_AnyDown) || stick_down) {
                    move_down = true;
                    last_repeat_tick = now + 150;
                }
            }

            if (move_up) {
                selected = (selected - 1 + total) % total;
            } else if (move_down) {
                selected = (selected + 1) % total;
            } else if (kDown & HidNpadButton_L) {
                selected = std::max(0, selected - visible_rows);
            } else if (kDown & HidNpadButton_R) {
                selected = std::min(total - 1, selected + visible_rows);
            }

            if (selected < scroll_offset)
                scroll_offset = selected;
            if (selected >= scroll_offset + visible_rows)
                scroll_offset = selected - visible_rows + 1;

            const BrowserEntry& cur = items[selected];

            // 触屏点击：点左边主体相当于 A（进目录/启动文件），点最右侧 220px 区域且为目录相当于 Y（直接运行该目录）
            if (g_tap.tapped) {
                float px = g_tap.x * 1280.0f;
                float py = g_tap.y * 720.0f;
                const float list_x = 50.0f, list_w = 1180.0f;
                const float list_y0 = 104.0f, row_h = 64.0f;
                if (px >= list_x && px <= list_x + list_w && py >= list_y0) {
                    int row = static_cast<int>((py - list_y0) / row_h);
                    int idx = scroll_offset + row;
                    if (row >= 0 && row < visible_rows && idx < total) {
                        selected = idx;
                        const BrowserEntry& tapped_item = items[idx];
                        if (tapped_item.type == EntryType::ParentDir) {
                            change_dir(tapped_item.full_path);
                            continue;
                        } else if (tapped_item.type == EntryType::Directory) {
                            if (px >= list_x + list_w - 230.0f) {
                                out_target_path = tapped_item.full_path;
                                accepted = true;
                                running = false;
                            } else {
                                change_dir(tapped_item.full_path);
                                continue;
                            }
                        } else {
                            out_target_path = tapped_item.full_path;
                            accepted = true;
                            running = false;
                        }
                    }
                }
            }

            // A 键：进入目录 或 启动选中文件
            if (can_act && (kDown & HidNpadButton_A)) {
                action_cooldown_until = now + 180;
                if (cur.type == EntryType::ParentDir || cur.type == EntryType::Directory) {
                    change_dir(cur.full_path);
                    continue;
                } else if (cur.type == EntryType::LaunchFile) {
                    out_target_path = cur.full_path;
                    accepted = true;
                    running = false;
                }
            }

            // Y 键：把当前高亮目录（或当前所在目录）直接作为游戏目录运行
            if (can_act && (kDown & HidNpadButton_Y)) {
                action_cooldown_until = now + 180;
                if (cur.type == EntryType::Directory) {
                    out_target_path = cur.full_path;
                    accepted = true;
                    running = false;
                } else if (current_dir != "sdmc:/") {
                    out_target_path = current_dir;
                    accepted = true;
                    running = false;
                }
            }
        }

        // 顶栏显示当前路径
        // 每帧确认一次输出尺寸（掌机↔TV 切换时窗口尺寸会变，没事件也能跟上）
        apply_output_scale();
        SDL_SetRenderDrawColor(renderer, 20, 24, 34, 255);
        SDL_RenderClear(renderer);

        SDL_SetRenderDrawColor(renderer, 30, 36, 52, 255);
        SDL_FRect header{0, 0, 1280, 86};
        SDL_RenderFillRect(renderer, &header);

        DrawText(renderer, font_title, std::string(Tr("当前目录: ", "Directory: ")) + current_dir, 50.0f, 24.0f,
                 SDL_Color{240, 244, 255, 255});
        // 右上角齿轮：设置入口（触屏可点）
        DrawGear(renderer, kGearCx, kGearCy, kGearRadius, false, applied_scale);

        // 列表区
        if (items.empty()) {
            DrawText(renderer, font_item,
                     Tr("（当前目录为空，按 B 键返回上一级目录）",
                        "(empty directory - press B to go up)"),
                     80.0f, 220.0f, SDL_Color{255, 190, 120, 255});
        } else {
            int total = static_cast<int>(items.size());
            int end = std::min(total, scroll_offset + visible_rows);
            for (int i = scroll_offset; i < end; ++i) {
                int row = i - scroll_offset;
                float y = 104.0f + row * 64.0f;
                bool is_sel = (i == selected);
                const BrowserEntry& item = items[i];

                SDL_FRect card{50.0f, y, 1180.0f, 56.0f};
                if (is_sel) {
                    SDL_SetRenderDrawColor(renderer, 58, 115, 215, 255);
                } else {
                    SDL_SetRenderDrawColor(renderer, 34, 40, 56, 255);
                }
                SDL_RenderFillRect(renderer, &card);

                // 如果是文件夹，右侧画一个明显的“直接运行”按钮色块（支持触屏直接点）
                if (item.type == EntryType::Directory) {
                    SDL_FRect run_btn{50.0f + 1180.0f - 220.0f, y + 6.0f, 210.0f, 44.0f};
                    SDL_SetRenderDrawColor(renderer, is_sel ? 38 : 44, is_sel ? 160 : 120, 96, 255);
                    SDL_RenderFillRect(renderer, &run_btn);
                    DrawText(renderer, font_sub, Tr("Y / 点此直接运行", "Y / tap to run"),
                             run_btn.x + 22.0f, y + 15.0f,
                             SDL_Color{255, 255, 255, 255});
                }

                SDL_Color name_color = SDL_Color{230, 235, 245, 255};
                if (item.type == EntryType::Directory)
                    name_color = is_sel ? SDL_Color{255, 255, 255, 255} : SDL_Color{150, 210, 255, 255};
                else if (item.type == EntryType::LaunchFile)
                    name_color = is_sel ? SDL_Color{255, 255, 255, 255} : SDL_Color{170, 245, 190, 255};

                DrawText(renderer, font_item, item.name, 74.0f, y + 12.0f, name_color);

                if (item.type != EntryType::Directory) {
                    DrawText(renderer, font_sub, item.tag, 960.0f, y + 16.0f,
                             is_sel ? SDL_Color{235, 242, 255, 255}
                                    : SDL_Color{150, 162, 185, 255});
                }
            }
        }

        // 底栏操作说明
        SDL_SetRenderDrawColor(renderer, 26, 31, 44, 255);
        SDL_FRect footer{0, 650, 1280, 70};
        SDL_RenderFillRect(renderer, &footer);
        DrawText(renderer, font_sub,
                 Tr("A: 打开目录/启动文件   Y: 直接运行高亮目录   B: 返回上级(根目录退出)   X: 刷新",
                    "A: open / launch   Y: run highlighted dir   B: up (exit at root)   X: refresh"),
                 50.0f, 664.0f, SDL_Color{185, 198, 224, 255});
        DrawText(renderer, font_sub,
                 Tr("摇杆 / D-pad: 选择    L / R: 翻页    -: 设置(或点右上角齿轮)    +: 退出",
                    "Stick / D-pad: select    L / R: page    -: settings (or the gear)    +: exit"),
                 50.0f, 692.0f, SDL_Color{140, 155, 182, 255});

        presentCanvas();
        SDL_Delay(16);
    }

    // 选定了就把目标记进 ini，下次进选择器直接停在它上面
    if (accepted) {
        cfg.last_target = out_target_path;
        SaveSwitchConfig(cfg);
        SDL_Log("[LAUNCHER] target=%s renderer=%s (saved to %s)",
                cfg.last_target.c_str(), cfg.renderer.c_str(), kSwitchConfigPath);
    }

    if (font_title) TTF_CloseFont(font_title);
    if (font_item) TTF_CloseFont(font_item);
    if (font_sub) TTF_CloseFont(font_sub);
    SDL_DestroyRenderer(renderer);
#if defined(_KRKRSDL3_SWITCH2)
    framebufferClose(&fb);
    SDL_DestroySurface(canvas);
#else
    SDL_DestroyWindow(win);
#endif
    TTF_Quit();

    return accepted;
}

} // namespace krkrsdl3
#endif

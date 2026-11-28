#ifdef _KRKRSDL3_SWITCH

#include "switch_launcher.h"

#include <SDL3/SDL.h>
#include <SDL3_ttf/SDL_ttf.h>
#include <switch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <vector>

extern "C" void SwitchPumpNativeTouch(void (*cb)(uint64_t id, float x, float y, int type));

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

static bool HasGameMarker(const std::string& dir_path)
{
    std::string base = (dir_path == "sdmc:/") ? "sdmc:/" : (dir_path + "/");
    return FileExists(base + "data.xp3") || FileExists(base + "startup.tjs");
}

static std::vector<BrowserEntry> ListDirectory(const std::string& current_dir)
{
    std::string norm = NormalizeDir(current_dir);
    std::vector<BrowserEntry> entries;

    if (norm != "sdmc:/") {
        entries.push_back({EntryType::ParentDir, ".. （返回上一级目录）", GetParentDir(norm), "B 返回"});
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
                is_game ? "[目录 - 可启动]  A打开 / Y运行" : "[目录]  A打开 / Y运行"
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
                    is_tjs ? "[入口脚本]  A启动" : "[XP3封包]  A启动"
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
        SDL_FRect dst{x, y, static_cast<float>(surf->w), static_cast<float>(surf->h)};
        SDL_RenderTexture(renderer, tex, nullptr, &dst);
        SDL_DestroyTexture(tex);
    }
    SDL_DestroySurface(surf);
}

} // namespace

bool RunSwitchGameLauncher(std::string& out_target_path)
{
    if (!TTF_Init()) {
        SDL_Log("[LAUNCHER] TTF_Init failed: %s", SDL_GetError());
        return false;
    }

    SDL_Window* win = SDL_CreateWindow("Kirikiri SDL3 Launcher", 1920, 1080,
                                       SDL_WINDOW_FULLSCREEN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_OPENGL);
    if (!win) {
        SDL_Log("[LAUNCHER] SDL_CreateWindow failed: %s", SDL_GetError());
        TTF_Quit();
        return false;
    }

    SDL_Renderer* renderer = SDL_CreateRenderer(win, nullptr);
    if (!renderer) {
        SDL_Log("[LAUNCHER] SDL_CreateRenderer failed: %s", SDL_GetError());
        SDL_DestroyWindow(win);
        TTF_Quit();
        return false;
    }
    SDL_SetRenderLogicalPresentation(renderer, 1280, 720, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(renderer, 1);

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
            font_title = TTF_OpenFont(fp, 28);
            font_item = TTF_OpenFont(fp, 23);
            font_sub = TTF_OpenFont(fp, 18);
            if (font_item)
                break;
        }
    }

    PadState pad;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&pad);

    std::string current_dir = DirExists("sdmc:/kirikiri") ? "sdmc:/kirikiri" : "sdmc:/";
    std::vector<BrowserEntry> items = ListDirectory(current_dir);
    int selected = 0;
    int scroll_offset = 0;
    const int visible_rows = 8;

    Uint64 last_repeat_tick = 0;
    Uint64 action_cooldown_until = SDL_GetTicks() + 250; // 启动后先防抖 250ms，避免 NetLoader 残留按键误触
    bool accepted = false;
    bool running = true;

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
                SDL_SetRenderLogicalPresentation(renderer, 1280, 720, SDL_LOGICAL_PRESENTATION_LETTERBOX);
            }
        }

        g_tap.tapped = false;
        SwitchPumpNativeTouch(LauncherTouchCallback);

        padUpdate(&pad);
        u64 kDown = padGetButtonsDown(&pad);
        u64 kHeld = padGetButtons(&pad);
        Uint64 now = SDL_GetTicks();

        bool can_act = (now >= action_cooldown_until);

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

        if (!items.empty()) {
            int total = static_cast<int>(items.size());
            bool move_up = (kDown & HidNpadButton_AnyUp) != 0;
            bool move_down = (kDown & HidNpadButton_AnyDown) != 0;

            if (move_up || move_down) {
                last_repeat_tick = now + 320;
            } else if (now >= last_repeat_tick) {
                if (kHeld & HidNpadButton_AnyUp) {
                    move_up = true;
                    last_repeat_tick = now + 150;
                } else if (kHeld & HidNpadButton_AnyDown) {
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
        SDL_SetRenderDrawColor(renderer, 20, 24, 34, 255);
        SDL_RenderClear(renderer);

        SDL_SetRenderDrawColor(renderer, 30, 36, 52, 255);
        SDL_FRect header{0, 0, 1280, 86};
        SDL_RenderFillRect(renderer, &header);

        DrawText(renderer, font_title, "当前目录: " + current_dir, 50.0f, 24.0f,
                 SDL_Color{240, 244, 255, 255});

        // 列表区
        if (items.empty()) {
            DrawText(renderer, font_item, "（当前目录为空，按 B 键返回上一级目录）",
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
                    DrawText(renderer, font_sub, "Y / 点此直接运行", run_btn.x + 22.0f, y + 15.0f,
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
                 "A: 打开目录/启动文件   Y: 直接运行高亮目录   B: 返回上级(根目录退出)   X: 刷新   +: 退出",
                 50.0f, 672.0f, SDL_Color{185, 198, 224, 255});

        SDL_RenderPresent(renderer);
        SDL_Delay(16);
    }

    if (font_title) TTF_CloseFont(font_title);
    if (font_item) TTF_CloseFont(font_item);
    if (font_sub) TTF_CloseFont(font_sub);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(win);
    TTF_Quit();

    return accepted;
}

} // namespace krkrsdl3
#endif

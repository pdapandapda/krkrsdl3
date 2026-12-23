#include "tjsCommHead.h"

#include "TVPMoviePresenter.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

extern bool g_vnDiagEnabled;

#include "LayerBitmap.h"
#include "NativeEventQueue.h"
#include "TVPStorage.h"
#include "PlatformView.h"
#include "TVPCompositor.h"

namespace krkrsdl3
{

namespace
{

// 音量/平衡在 iTVPVideoOverlay 里用 0..100000 的整数表示。
constexpr float kAudioScale = 100000.0f;

// ---------------------------------------------------------------------------
// 视频帧率/耗时诊断（[MV] 行，每 ~60 帧或 1.2s 输出一次；stdout → nxlink）
//   ivAvg/ivMax : 相邻新帧到达间隔（应贴近 16.7ms，抖动大即掉帧/卡顿来源）
//   lateAvg/Max : 帧比时钟晚到多久（Advance 取帧时 now - pts）
//   cbAvg/Max   : 主线程把帧写进图层并通知（同步回调）的耗时
//   dec/conv/slot: 解码线程每帧耗时分解（解码 / YUV→RGBA 转换 / 等帧环空位）
// 每个 presenter 独立统计（kag.movies 可能有多个实例并发回调）。
// ---------------------------------------------------------------------------
struct MoviePerfStats
{
    std::chrono::steady_clock::time_point winStart {};
    std::chrono::steady_clock::time_point lastFrame {};
    int frames = 0, cbs = 0;
    double ivSum = 0, ivMax = 0;
    int ivCount = 0;
    double lateSum = 0, lateMax = 0;
    double cbSum = 0, cbMax = 0;
    double advSum = 0, advMax = 0;
    double qSum = 0;
    int qMax = 0;
};
struct MovieStatsSlot
{
    const void* owner = nullptr;
    MoviePerfStats st;
};
MovieStatsSlot g_mvSlots[4];

MoviePerfStats& MvStatsFor(const void* owner)
{
    for (auto& slot : g_mvSlots)
    {
        if (slot.owner == owner)
            return slot.st;
    }
    for (auto& slot : g_mvSlots)
    {
        if (slot.owner == nullptr)
        {
            slot.owner = owner;
            slot.st = MoviePerfStats {};
            return slot.st;
        }
    }
    // 槽位用尽（正常不会）：用第一个
    return g_mvSlots[0].st;
}

inline double MvMillis(std::chrono::steady_clock::time_point a,
                       std::chrono::steady_clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void MvPerfReport(MoviePerfStats& st, std::chrono::steady_clock::time_point now,
                  tTVPMoviePlayer* player)
{
    if (st.winStart.time_since_epoch().count() == 0)
    {
        st.winStart = now;
        return;
    }
    const double wall = std::chrono::duration<double>(now - st.winStart).count();
    if (wall < 1.2 && st.frames < 60)
        return;
    const double n = st.frames > 0 ? (double)st.frames : 1.0;
    const double ni = st.ivCount > 0 ? (double)st.ivCount : 1.0;
    const double nc = st.cbs > 0 ? (double)st.cbs : 1.0;
    double decMs = 0, convMs = 0, slotMs = 0;
    int decFrames = 0;
    double demuxMs = 0, audioMs = 0;
    int emptySleeps = 0, loops = 0;
    if (player)
    {
        player->TakeDecodePerf(&decMs, &convMs, &slotMs, &decFrames);
        player->TakeLoopPerf(&demuxMs, &audioMs, &emptySleeps, &loops);
    }
    if (st.frames > 0 && ::g_vnDiagEnabled)
    {
        const double nd = decFrames > 0 ? (double)decFrames : 1.0;
        std::printf("[MV] frames=%d rate=%.1f/s ivAvg=%.1fms ivMax=%.1fms lateAvg=%.1fms "
                    "lateMax=%.1fms cbAvg=%.2fms cbMax=%.2fms dec=%.2f conv=%.2f slot=%.2fms "
                    "dmx=%.2f aud=%.2f idle=%d lp=%d qAvg=%.1f qMax=%d iters=%d\n",
                    st.frames, wall > 0.001 ? st.frames / wall : 0.0,
                    st.ivSum / ni, st.ivMax, st.lateSum / n, st.lateMax,
                    st.cbSum / nc, st.cbMax, decMs / nd, convMs / nd, slotMs / nd,
                    demuxMs / nd, audioMs / nd, emptySleeps, loops,
                    st.qSum / n, st.qMax, st.cbs);
        std::fflush(stdout);
    }
    st.winStart = now;
    st.frames = st.cbs = 0;
    st.ivSum = st.ivMax = 0;
    st.ivCount = 0;
    st.lateSum = st.lateMax = 0;
    st.cbSum = st.cbMax = 0;
    st.advSum = st.advMax = 0;
    st.qSum = 0;
    st.qMax = 0;
}

} // namespace

tTVPMoviePresenter::tTVPMoviePresenter(tMode mode)
  : mode_(mode)
{
    player_ = new tTVPMoviePlayer();

    if (mode_ != tMode::Layer)
    {
        sprite_ = new TVPSprite;
        sprite_->isVisible = false;
        sprite_->type = 2;
        sprite_->xPos = 0;
        sprite_->yPos = 0;
    }

    TVPAddContinuousEventHook(this);
}

tTVPMoviePresenter::~tTVPMoviePresenter()
{
    TVPRemoveContinuousEventHook(this);

    delete player_;
    player_ = nullptr;

    DestroySprite();
}

void tTVPMoviePresenter::Release()
{
    if (--refCount_ == 0)
        delete this;
}

//---------------------------------------------------------------------------
// 打开
//---------------------------------------------------------------------------

void tTVPMoviePresenter::Open(iTVPVideoCallback* callback,
                              TJS::tTJSBinaryStream* stream,
                              const tjs_char* name,
                              const tjs_char* type,
                              uint64_t size)
{
    (void)type;
    (void)size;

    callback_ = callback;
    file_ = ttstr(name);
    hasFile_ = true;
    opened_ = player_->Open(stream, file_);
    completePosted_ = false;

    if (opened_ && (mode_ == tMode::Overlay || mode_ == tMode::Mixer))
        visible_ = true;
}

//---------------------------------------------------------------------------
// 逐帧驱动
//---------------------------------------------------------------------------

void tTVPMoviePresenter::OnContinuousCallback(tjs_uint64 tick)
{
    (void)tick;

    if (!opened_ && !player_->Finished())
        return;

    ++MvStatsFor(this).cbs;

    if (mode_ == tMode::Layer)
        TickLayer();
    else
        TickOverlay();

    if (!completePosted_ && player_->Finished())
    {
        completePosted_ = true;
        PostEvent(true);
    }
}

void tTVPMoviePresenter::TickOverlay()
{
    if (player_->Advance())
        UploadSprite();
    else
        ApplyVisibility(); // 定位后新帧还没到：这一段不要显示旧纹理
}

void tTVPMoviePresenter::ApplyVisibility()
{
    if (sprite_ == nullptr)
        return;

    const bool hasFrame = player_->HasFrontFrame();
    const bool show = visible_ && hasFrame;

    sprite_->isVisible = show;
}

void tTVPMoviePresenter::TickLayer()
{
    // 图层由调用方按需取帧，这里只负责通知「有新帧了」。
    const auto t0 = std::chrono::steady_clock::now();
    const bool advanced = player_->Advance();
    const auto t1 = std::chrono::steady_clock::now();
    MoviePerfStats& st = MvStatsFor(this);
    if (advanced)
    {
        if (st.winStart.time_since_epoch().count() == 0)
            st.winStart = t1;
        if (st.lastFrame.time_since_epoch().count() != 0)
        {
            const double iv = MvMillis(st.lastFrame, t1);
            st.ivSum += iv;
            if (iv > st.ivMax)
                st.ivMax = iv;
            ++st.ivCount;
        }
        st.lastFrame = t1;
        const double late = player_->Position() - player_->FrontPts();
        if (late >= 0.0)
        {
            st.lateSum += late;
            if (late > st.lateMax)
                st.lateMax = late;
        }
        const int q = player_->PendingCount();
        st.qSum += q;
        if (q > st.qMax)
            st.qMax = q;
        const double adv = MvMillis(t0, t1);
        st.advSum += adv;
        if (adv > st.advMax)
            st.advMax = adv;

        PostEvent(false);
        const auto t2 = std::chrono::steady_clock::now();
        const double cb = MvMillis(t1, t2);
        st.cbSum += cb;
        if (cb > st.cbMax)
            st.cbMax = cb;
        ++st.frames;
        MvPerfReport(st, t2, player_);
    }
    else
    {
        MvPerfReport(st, t1, player_);
    }
}

void tTVPMoviePresenter::UploadSprite()
{
    if (sprite_ == nullptr)
        return;

    int width = 0;
    int height = 0;
    const uint8_t* pixels = player_->FrontPixels(&width, &height);
    if (pixels == nullptr || width <= 0 || height <= 0)
        return;

    if (sprite_->texture == nullptr || spriteWidth_ != width || spriteHeight_ != height)
    {
        if (sprite_->texture != nullptr)
        {
            sprite_->isVisible = false; // 旧纹理马上要被销毁，先别画
            TVPDepartTexture(sprite_);
            TVPDestroyTexture(sprite_);
        }
        sprite_->width = width;
        sprite_->height = height;
        TVPCreateTexture(*sprite_);
        TVPJoinTexture(sprite_);
        spriteWidth_ = width;
        spriteHeight_ = height;
    }

    TVPUpdateTexture(sprite_, const_cast<uint8_t*>(pixels), width, height, width * 4);
    ApplyVisibility();
}

void tTVPMoviePresenter::DestroySprite()
{
    if (sprite_ == nullptr)
        return;

    if (sprite_->texture != nullptr)
    {
        TVPDepartTexture(sprite_);
        TVPDestroyTexture(sprite_);
    }
    delete sprite_;
    sprite_ = nullptr;
}

void tTVPMoviePresenter::PostEvent(bool complete)
{
    if (callback_ == nullptr)
        return;

    NativeEvent event(WM_GRAPHNOTIFY);
    event.WParam = complete ? EC_COMPLETE : EC_UPDATE;
    event.LParam = complete ? 0 : static_cast<uintptr_t>(std::max(0, player_->FrameIndex()));

    if (complete)
        callback_->PostEvent(event);
    else
        callback_->WndProc(event);
}

//---------------------------------------------------------------------------
// 播放控制
//---------------------------------------------------------------------------

void tTVPMoviePresenter::SetWindow(class tTJSNI_Window* window)
{
    (void)window;
    // 逐帧驱动已在构造时挂到内核的连续事件钩子上。
}

void tTVPMoviePresenter::SetMessageDrainWindow(void* window)
{
    (void)window;
}

void tTVPMoviePresenter::SetRect(int left, int top, int right, int bottom)
{
    (void)left;
    (void)top;
    (void)right;
    (void)bottom;
}

void tTVPMoviePresenter::SetVisible(bool visible)
{
    visible_ = visible;
    ApplyVisibility();
}

void tTVPMoviePresenter::Play()
{
    player_->Play();
    visible_ = true;

    // 注意：这里不能直接把 sprite 点亮 —— 复用缓存的 overlay 时，
    // 纹理里还是上一次播放的最后一帧。
    ApplyVisibility();
}

void tTVPMoviePresenter::Pause()
{
    player_->Pause();
}

void tTVPMoviePresenter::Stop()
{
    player_->Pause();
    visible_ = false;
    ApplyVisibility();
}

void tTVPMoviePresenter::SetPosition(uint64_t tick)
{
    player_->Seek(static_cast<double>(tick));
    // 同步熄灯：定位后到新帧解出来之前，画面不该还停在上一次的位置。
    ApplyVisibility();
}

void tTVPMoviePresenter::GetPosition(uint64_t* tick)
{
    if (tick)
        *tick = static_cast<uint64_t>(player_->Position());
}

void tTVPMoviePresenter::GetStatus(tTVPVideoStatus* status)
{
    if (status == nullptr)
        return;

    if (!opened_)
        *status = vsStopped;
    else if (player_->Finished())
        *status = vsEnded;
    else if (player_->IsPlaying())
        *status = vsPlaying;
    else
        *status = vsPaused;
}

void tTVPMoviePresenter::Rewind()
{
    RestartPlayback();
}

void tTVPMoviePresenter::RestartPlayback()
{
    if (!hasFile_)
    {
        player_->Seek(0.0);
        ApplyVisibility();
        return;
    }

    // 重开失败（文件被移走之类）就退回到普通定位，至少还能继续用。
    tTJSBinaryStream* stream = nullptr;
    try
    {
        stream = TVPCreateStream(file_);
    }
    catch (...)
    {
        stream = nullptr;
    }

    if (stream == nullptr)
    {
        player_->Seek(0.0);
        ApplyVisibility();
        return;
    }

    // 播放参数跨重建保留。
    const float volume = player_->GetVolume();
    const float pan = player_->GetPan();

    delete player_;
    player_ = new tTVPMoviePlayer();

    opened_ = player_->Open(stream, file_);
    player_->SetLoopSegment(loopBegin_, loopEnd_);
    player_->SetVolume(volume);
    player_->SetPan(pan);

    completePosted_ = false;
    layerFrameValid_ = false;
    bufferIndex_ = 0;

    // 新的播放器还没有任何帧：sprite 保持熄灯，等第一帧上传后由
    // ApplyVisibility() 点亮。
    ApplyVisibility();
}

void tTVPMoviePresenter::SetFrame(int frame)
{
    const double fps = player_->Fps();
    if (fps <= 0.0)
        return;
    player_->Seek(frame * TVPMovieMsPerSecond / fps);
}

void tTVPMoviePresenter::GetFrame(int* frame)
{
    if (frame)
        *frame = player_->FrameIndex();
}

void tTVPMoviePresenter::GetFPS(double* fps)
{
    if (fps)
        *fps = player_->Fps();
}

void tTVPMoviePresenter::GetNumberOfFrame(int* count)
{
    if (count)
        *count = player_->FrameCount();
}

void tTVPMoviePresenter::GetTotalTime(int64_t* total)
{
    if (total)
        *total = static_cast<int64_t>(player_->Duration());
}

void tTVPMoviePresenter::GetVideoSize(long* width, long* height)
{
    int w = 0;
    int h = 0;
    player_->GetVideoSize(&w, &h);
    if (width)
        *width = w;
    if (height)
        *height = h;
}

void tTVPMoviePresenter::SetPlayRate(double rate)
{
    player_->SetRate(rate);
}

void tTVPMoviePresenter::GetPlayRate(double* rate)
{
    if (rate)
        *rate = player_->GetRate();
}

//---------------------------------------------------------------------------
// 音频
//---------------------------------------------------------------------------

void tTVPMoviePresenter::SetAudioBalance(long balance)
{
    player_->SetPan(static_cast<float>(balance) / kAudioScale);
}

void tTVPMoviePresenter::GetAudioBalance(long* balance)
{
    if (balance)
        *balance = static_cast<long>(player_->GetPan() * kAudioScale);
}

void tTVPMoviePresenter::SetAudioVolume(long volume)
{
    player_->SetVolume(static_cast<float>(volume) / kAudioScale);
}

void tTVPMoviePresenter::GetAudioVolume(long* volume)
{
    if (volume)
        *volume = static_cast<long>(player_->GetVolume() * kAudioScale);
}

void tTVPMoviePresenter::GetNumberOfAudioStream(unsigned long* count)
{
    if (count)
        *count = static_cast<unsigned long>(player_->AudioStreamCount());
}

void tTVPMoviePresenter::SelectAudioStream(unsigned long index)
{
    player_->SelectAudioStream(static_cast<int>(index));
}

void tTVPMoviePresenter::GetEnableAudioStreamNum(long* index)
{
    if (index)
        *index = player_->AudioStream();
}

void tTVPMoviePresenter::DisableAudioStream(void)
{
    player_->SetVolume(0.0f);
}

//---------------------------------------------------------------------------
// 视频流
//---------------------------------------------------------------------------

void tTVPMoviePresenter::GetNumberOfVideoStream(unsigned long* count)
{
    if (count)
        *count = static_cast<unsigned long>(player_->VideoStreamCount());
}

void tTVPMoviePresenter::SelectVideoStream(unsigned long index)
{
    (void)index; // 多视频流切换需要重开解码器，当前不提供
}

void tTVPMoviePresenter::GetEnableVideoStreamNum(long* index)
{
    if (index)
        *index = 0;
}

//---------------------------------------------------------------------------
// 图层输出
//---------------------------------------------------------------------------

tTVPBaseTexture* tTVPMoviePresenter::GetFrontBuffer()
{
    if (buffers_[0] == nullptr || buffers_[1] == nullptr)
        return nullptr;

    int width = 0;
    int height = 0;
    const uint8_t* pixels = player_->FrontPixels(&width, &height);

    // 没有新帧时继续交出上一帧，避免图层被清空。
    if (pixels == nullptr || width <= 0 || height <= 0)
        return layerFrameValid_ ? buffers_[bufferIndex_] : nullptr;

    bufferIndex_ = 1 - bufferIndex_;
    tTVPBaseTexture* target = buffers_[bufferIndex_];
    target->Update(pixels, static_cast<unsigned int>(width) * 4, 0, 0, width, height);
    layerFrameValid_ = true;
    return target;
}

void tTVPMoviePresenter::SetVideoBuffer(tTVPBaseTexture* buff1, tTVPBaseTexture* buff2, long size)
{
    (void)size;
    buffers_[0] = buff1;
    buffers_[1] = buff2;
    bufferIndex_ = 0;
}

//---------------------------------------------------------------------------
// 停帧 / 混合 / 调色 —— 引擎接口要求实现，当前后端不提供这些能力
//---------------------------------------------------------------------------

void tTVPMoviePresenter::SetStopFrame(int frame)
{
    (void)frame;
}

void tTVPMoviePresenter::GetStopFrame(int* frame)
{
    if (frame)
        *frame = -1;
}

void tTVPMoviePresenter::SetDefaultStopFrame() {}

void tTVPMoviePresenter::SetMixingBitmap(class tTVPBaseTexture* dest, float alpha)
{
    (void)dest;
    (void)alpha;
}

void tTVPMoviePresenter::ResetMixingBitmap() {}

void tTVPMoviePresenter::SetMixingMovieAlpha(float alpha)
{
    (void)alpha;
}

void tTVPMoviePresenter::GetMixingMovieAlpha(float* alpha)
{
    if (alpha)
        *alpha = 1.0f;
}

void tTVPMoviePresenter::SetMixingMovieBGColor(unsigned long color)
{
    (void)color;
}

void tTVPMoviePresenter::GetMixingMovieBGColor(unsigned long* color)
{
    if (color)
        *color = 0xFF000000;
}

void tTVPMoviePresenter::PresentVideoImage() {}

void tTVPMoviePresenter::GetContrastRangeMin(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetContrastRangeMax(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetContrastDefaultValue(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetContrastStepSize(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetContrast(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::SetContrast(float value)
{
    (void)value;
}

void tTVPMoviePresenter::GetBrightnessRangeMin(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetBrightnessRangeMax(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetBrightnessDefaultValue(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetBrightnessStepSize(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetBrightness(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::SetBrightness(float value)
{
    (void)value;
}

void tTVPMoviePresenter::GetHueRangeMin(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetHueRangeMax(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetHueDefaultValue(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetHueStepSize(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetHue(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::SetHue(float value)
{
    (void)value;
}

void tTVPMoviePresenter::GetSaturationRangeMin(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetSaturationRangeMax(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetSaturationDefaultValue(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetSaturationStepSize(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::GetSaturation(float* value)
{
    if (value)
        *value = 0.0f;
}

void tTVPMoviePresenter::SetSaturation(float value)
{
    (void)value;
}

void tTVPMoviePresenter::SetLoopSegement(int beginFrame, int endFrame)
{
    loopBegin_ = beginFrame;
    loopEnd_ = endFrame;
    player_->SetLoopSegment(beginFrame, endFrame);
}

} // namespace krkrsdl3

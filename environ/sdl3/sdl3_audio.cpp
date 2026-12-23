#include "tjsCommHead.h"
#include "PlatformAudio.h"
#include "PlatformMutex.h"
#include "TVPSystem.h"
#include "TVPDebug.h"
#include <iomanip>
#include <unordered_set>
#include <algorithm>
#include <vector>
#include <mutex>
#include <cstring>

#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_log.h>
#include <SDL3/SDL_init.h>

static SDL_AudioDeviceID g_shared_device = 0;
static std::vector<SDL_AudioStream*> g_idle_streams;
static constexpr size_t TVP_AUDIO_STREAM_POOL = 8;

static std::mutex g_audio_dev_mtx;

// 对刚启动的 PCM 数据前 64 帧做线性淡入，消除波形瞬态跳变爆音
static void ApplyFadeIn(void* buf, unsigned int len, SDL_AudioFormat fmt, int channels)
{
    if (!buf || len == 0 || channels <= 0)
        return;
    const int ramp_frames = 64;
    if (fmt == SDL_AUDIO_S16LE)
    {
        int16_t* samples = static_cast<int16_t*>(buf);
        int total_frames = (int)(len / (sizeof(int16_t) * channels));
        int frames = std::min(total_frames, ramp_frames);
        for (int f = 0; f < frames; ++f)
        {
            float gain = (float)f / (float)ramp_frames;
            for (int c = 0; c < channels; ++c)
                samples[f * channels + c] = (int16_t)(samples[f * channels + c] * gain);
        }
    }
    else if (fmt == SDL_AUDIO_S32LE)
    {
        int32_t* samples = static_cast<int32_t*>(buf);
        int total_frames = (int)(len / (sizeof(int32_t) * channels));
        int frames = std::min(total_frames, ramp_frames);
        for (int f = 0; f < frames; ++f)
        {
            float gain = (float)f / (float)ramp_frames;
            for (int c = 0; c < channels; ++c)
                samples[f * channels + c] = (int32_t)(samples[f * channels + c] * gain);
        }
    }
    else if (fmt == SDL_AUDIO_F32LE)
    {
        float* samples = static_cast<float*>(buf);
        int total_frames = (int)(len / (sizeof(float) * channels));
        int frames = std::min(total_frames, ramp_frames);
        for (int f = 0; f < frames; ++f)
        {
            float gain = (float)f / (float)ramp_frames;
            for (int c = 0; c < channels; ++c)
                samples[f * channels + c] *= gain;
        }
    }
    else if (fmt == SDL_AUDIO_U8)
    {
        uint8_t* samples = static_cast<uint8_t*>(buf);
        int total_frames = (int)(len / channels);
        int frames = std::min(total_frames, ramp_frames);
        for (int f = 0; f < frames; ++f)
        {
            float gain = (float)f / (float)ramp_frames;
            for (int c = 0; c < channels; ++c)
            {
                int centered = (int)samples[f * channels + c] - 128;
                samples[f * channels + c] = (uint8_t)(128 + (int)(centered * gain));
            }
        }
    }
}

class tTVPSoundBufferSDL : public iTVPSoundBuffer
{
public:
    bool _playing = false;
    bool _bound = false;
    bool _need_fade_in = true;
    float _volume = 1.0f;
    float _pan = 0.0f;

    tjs_uint _bufferLimitCount = 0;
    int totalBufferSize = 0;
    tjs_uint* _bufferSizeCache;
    int _bufferIdx = -1;
    tTJSCriticalSection _buffer_mtx;

    int queued = 0, processed = 0;

    SDL_AudioDeviceID sdl_audio_device = 0;
    SDL_AudioStream* _stream = NULL;
    SDL_AudioSpec spec;
    tjs_int BitsPerSample = 0;
    bool _is_float = false;
    int _frame_size = 0;

    void UpdateQueueData()
    {
        int dataVar = SDL_GetAudioStreamQueued(_stream);
        int newSize = dataVar;
        int idxVar = _bufferIdx;
        if (idxVar < 0)
            return;
        if (dataVar < _frame_size)
        {
            queued = 0;
        }
        else
        {
            queued = 0;
            while (dataVar > 0)
            {
                dataVar -= _bufferSizeCache[idxVar];
                idxVar--;
                if (idxVar < 0)
                    idxVar = _bufferLimitCount - 1;
                queued++;
            }
        }

        int tmp = totalBufferSize;
        totalBufferSize = newSize - dataVar;
        dataVar = tmp;
        idxVar = _bufferIdx;
        processed = -queued;
        while (dataVar > 0)
        {
            dataVar -= _bufferSizeCache[idxVar];
            idxVar--;
            if (idxVar < 0)
                idxVar = _bufferLimitCount - 1;
            processed++;
        }
    }

    tTVPSoundBufferSDL(tTVPWaveFormat& fmt, int bufcount)
      : _bufferLimitCount(bufcount),
        _frame_size((fmt.BitsPerSample / 8) * fmt.Channels)
    {
        if (_frame_size <= 0)
            _frame_size = 4;
        _bufferSizeCache = new tjs_uint[bufcount];
        memset(&spec, 0, sizeof(spec));
        spec.freq = fmt.SamplesPerSec;
        spec.channels = fmt.Channels;
        BitsPerSample = fmt.BitsPerSample;
        _is_float = fmt.IsFloat;
        if (fmt.IsFloat)
        {
            spec.format = (fmt.BitsPerSample == 32) ? SDL_AUDIO_F32LE : SDL_AUDIO_UNKNOWN;
        }
        else
        {
            switch (fmt.BitsPerSample)
            {
                case 8:
                    spec.format = SDL_AUDIO_U8;
                    break;
                case 16:
                    spec.format = SDL_AUDIO_S16LE;
                    break;
                case 32:
                    spec.format = SDL_AUDIO_S32LE;
                    break;
                default:
                    spec.format = SDL_AUDIO_UNKNOWN;
                    break;
            }
        }
    }

    virtual bool Init() override
    {
        if (spec.format == SDL_AUDIO_UNKNOWN)
        {
            SDL_Log("Couldn't create audio stream: Unknow Format!");
            return false;
        }

        {
            std::lock_guard<std::mutex> lock(g_audio_dev_mtx);
            sdl_audio_device = g_shared_device;
            if (!g_idle_streams.empty())
            {
                _stream = g_idle_streams.back();
                g_idle_streams.pop_back();
            }
        }
        if (!_stream && sdl_audio_device)
        {
            _stream = SDL_CreateAudioStream(&spec, nullptr);
        }
        if (!_stream || !sdl_audio_device || !SDL_SetAudioStreamFormat(_stream, &spec, nullptr))
        {
            if (_stream)
            {
                if (SDL_GetAudioStreamDevice(_stream) != 0)
                    SDL_UnbindAudioStream(_stream);
                SDL_DestroyAudioStream(_stream);
                _stream = nullptr;
            }
            return false;
        }
        // Switch 的 SDL 音频驱动在 SDL_UnbindAudioStream/SDL_BindAudioStream 时会
        // 等设备锁（音频线程在 PlayDevice 里等硬件缓冲），每次 100ms+。而
        // WaveSoundBuffer 每次 stop/play 都会走 Pause/Play —— 之前在这里反复
        // unbind/bind，造成每次语音/音效起停卡住主线程 ~100-160ms。
        // 改为：流长期保持绑定，暂停=清空+静音，播放=恢复音量，不再碰设备锁。
        // 流可能来自空闲池（之前已绑定过，不随对象销毁而解绑）：
        // 用 SDL 内部状态判断是否真的未绑定，避免重复 Bind 导致崩溃。
        if (SDL_GetAudioStreamDevice(_stream) == 0)
        {
            if (!SDL_BindAudioStream(sdl_audio_device, _stream))
            {
                SDL_UnbindAudioStream(_stream);
                SDL_DestroyAudioStream(_stream);
                _stream = nullptr;
                return false;
            }
        }
        _bound = true;
        _need_fade_in = true;
        SDL_ClearAudioStream(_stream);
        SDL_SetAudioStreamGain(_stream, 0.0f);
        return true;
    }

    virtual ~tTVPSoundBufferSDL()
    {
        Stop();

        if (_stream)
        {
            SDL_SetAudioStreamGetCallback(_stream, nullptr, nullptr);
            SDL_SetAudioStreamGain(_stream, 0.0f);
            SDL_ClearAudioStream(_stream);
            // 保持绑定状态归还空闲池（Init 会用 SDL_GetAudioStreamDevice 检测）
            _bound = true;

            std::lock_guard<std::mutex> lock(g_audio_dev_mtx);
            if (g_shared_device && g_idle_streams.size() < TVP_AUDIO_STREAM_POOL)
                g_idle_streams.push_back(_stream);
            else
                SDL_DestroyAudioStream(_stream);
            _stream = nullptr;
        }
        delete[] _bufferSizeCache;
    }

    virtual void Release() override { delete this; }
    virtual void Play() override
    {
        if (_playing)
            return;
        if (_stream)
            SDL_SetAudioStreamGain(_stream, _volume);
        _playing = true;
    }
    virtual void Pause() override
    {
        if (!_playing)
            return;
        if (_stream)
        {
            // 不走 unbind（会等设备锁 100ms+）：静音并清空残留数据即可。
            SDL_SetAudioStreamGain(_stream, 0.0f);
            SDL_ClearAudioStream(_stream);
        }
        _playing = false;
    }

    virtual void Stop() override
    {
        Pause();
        totalBufferSize = 0;
        _bufferIdx = -1;
        Reset();
    }
    virtual void Reset() override
    {
        if (_stream)
        {
            SDL_ClearAudioStream(_stream);
            SDL_SetAudioStreamFormat(_stream, &spec, nullptr);
        }
        _need_fade_in = true;
        queued = 0;
        processed = 0;
    }
    virtual bool IsPlaying() override { return _playing; }
    virtual void SetVolume(float v) override
    {
        _volume = v;
        if (_stream)
            SDL_SetAudioStreamGain(_stream, v);
    }
    virtual float GetVolume() override
    {
        return _volume;
    }
    virtual void SetPan(float v) override { _pan = v; }
    virtual float GetPan() override { return _pan; }
    virtual void AppendBuffer(const void* _inbuf, unsigned int inlen) override
    {
        if (inlen <= 0 || !_stream)
            return;

        tTJSCSH lk(_buffer_mtx);
        UpdateQueueData();
        if (queued >= _bufferLimitCount)
            return;

        ++_bufferIdx;
        if (_bufferIdx >= _bufferLimitCount)
            _bufferIdx = 0;

        if (_need_fade_in)
        {
            std::vector<uint8_t> tmp(static_cast<const uint8_t*>(_inbuf), static_cast<const uint8_t*>(_inbuf) + inlen);
            ApplyFadeIn(tmp.data(), inlen, spec.format, spec.channels);
            SDL_PutAudioStreamData(_stream, tmp.data(), inlen);
            _need_fade_in = false;
        }
        else
        {
            SDL_PutAudioStreamData(_stream, _inbuf, inlen);
        }

        _bufferSizeCache[_bufferIdx] = inlen;
        totalBufferSize += inlen;
    }
    virtual bool IsBufferValid() override
    {
        tTJSCSH lk(_buffer_mtx);
        UpdateQueueData();
        if (processed > 0)
            return true;
        return (processed + queued) < _bufferLimitCount;
    }
    virtual bool IsValidFormat(tTVPWaveFormat& fmt) override
    {
        if (spec.freq != fmt.SamplesPerSec || BitsPerSample != fmt.BitsPerSample ||
            spec.channels != fmt.Channels || _is_float != fmt.IsFloat)
            return false;
        return true;
    }
    virtual tjs_uint GetCurrentPlaySamples() override
    {
        return _stream ? SDL_GetAudioStreamQueued(_stream) / _frame_size : 0;
    }
    virtual int GetRemainBuffers() override
    {
        tTJSCSH lk(_buffer_mtx);
        UpdateQueueData();
        return queued;
    }
    virtual tjs_uint GetLatencySamples() override { return 0; }
    virtual float GetLatencySeconds() override { return 0; }

    virtual void SetPosition(float x, float y, float z) override
    {
    }
};

void TVPInitDirectSound(int freq)
{
    std::lock_guard<std::mutex> lock(g_audio_dev_mtx);
    if (g_shared_device)
        return;

    // 8192 帧硬件缓冲 + 设备常开，避免快进时频繁启停硬件后端或单核欠载
    // 2048 帧 (~43ms) 足够稳且延迟低；8192 帧会让 Switch audren 双缓冲单次
    // PlayDevice 等待高达 170ms，并放大设备锁竞争。
    SDL_SetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, "2048");
    SDL_AudioSpec dev_spec = { SDL_AUDIO_S16, 2, 48000 };
    g_shared_device = SDL_OpenAudioDevice(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &dev_spec);
    if (!g_shared_device)
    {
        SDL_Log("Couldn't open default audio device: %s", SDL_GetError());
        return;
    }
    SDL_ResumeAudioDevice(g_shared_device);

    SDL_AudioSpec source{SDL_AUDIO_S16LE, 2, freq > 0 ? freq : 44100};
    for (size_t i = 0; i < TVP_AUDIO_STREAM_POOL; ++i)
    {
        SDL_AudioStream* stream = SDL_CreateAudioStream(&source, nullptr);
        if (!stream)
            break;
        g_idle_streams.push_back(stream);
    }
}

void TVPUninitDirectSound()
{
    std::lock_guard<std::mutex> lock(g_audio_dev_mtx);
    for (auto* stream : g_idle_streams)
    {
        if (SDL_GetAudioStreamDevice(stream) != 0)
            SDL_UnbindAudioStream(stream);
        SDL_DestroyAudioStream(stream);
    }
    g_idle_streams.clear();
    if (g_shared_device)
        SDL_CloseAudioDevice(g_shared_device);
    g_shared_device = 0;
}

iTVPSoundBuffer* TVPCreateSoundBuffer(tTVPWaveFormat& fmt, int bufcount)
{
    tTVPSoundBufferSDL* s = new tTVPSoundBufferSDL(fmt, bufcount);
    if (s == nullptr)
        return nullptr;
    if (s->Init())
        return s;
    delete s;
    return nullptr;
}

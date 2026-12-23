// Live2D (Cubism) 在 krkrsdl3 中的 GL 上下文桥、KTX/PNG 纹理加载与 FBO→Layer 上传。
// GL 调用直接走系统 libGLESv2（与 Cubism Framework 一致），不经过引擎 krkr_gl 分发。
#include "live2d_gl_bridge.h"
#include "live2d_log.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>

#include <png.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "tjs.h"
#include "tjsNative.h"
#include "tjsNativeLayer.h"
#include "TVPCompositor.h"

// sdl3_app.cpp：恢复引擎自己的 GL 上下文（非 GL 后端时为 no-op）。
extern "C" void TVPPluginRestoreEngineGLContext();

#define GLES_LOGI(...) ((void)0)
#define GLES_LOGW(...) ((void)0)

namespace {

struct KtxHeader {
    uint8_t  identifier[12];
    uint32_t endianness;
    uint32_t glType;
    uint32_t glTypeSize;
    uint32_t glFormat;
    uint32_t glInternalFormat;
    uint32_t glBaseInternalFormat;
    uint32_t pixelWidth;
    uint32_t pixelHeight;
    uint32_t pixelDepth;
    uint32_t numberOfArrayElements;
    uint32_t numberOfFaces;
    uint32_t numberOfMipmapLevels;
    uint32_t bytesOfKeyValueData;
};

// ---------------------------------------------------------------------------
// Software BC7 (BPTC) RGBA8 decoder for GL_COMPRESSED_RGBA_BPTC_UNORM
// Reference: Khronos Data Format Specification §17, Microsoft BC7 Format
// ---------------------------------------------------------------------------

struct BC7ModeInfo {
    uint8_t ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2;
};
static const BC7ModeInfo kBC7Mode[8] = {
    {3,4,0,0,4,0,1,0,3,0},{2,6,0,0,6,0,0,1,3,0},{3,6,0,0,5,0,0,0,2,0},{2,6,0,0,7,0,1,0,2,0},
    {1,0,2,1,5,6,0,0,2,3},{1,0,2,0,7,8,0,0,2,2},{1,0,0,0,7,7,1,0,4,0},{2,6,0,0,5,5,1,0,2,0},
};

static const uint16_t kBC7P2[64] = {
    0xCCCC,0x8888,0xEEEE,0xECC8,0xC880,0xFEEC,0xFEC8,0xEC80,
    0xC800,0xFFEC,0xFE80,0xE800,0xFFE8,0xFF00,0xFFF0,0xF000,
    0xF710,0x008E,0x7100,0x08CE,0x008C,0x7310,0x3100,0x8CCE,
    0x088C,0x3110,0x6666,0x366C,0x17E8,0x0FF0,0x718E,0x399C,
    0xAAAA,0xF0F0,0x5A5A,0x33CC,0x3C3C,0x55AA,0x9696,0xA55A,
    0x73CE,0x13C8,0x324C,0x3BDC,0x6996,0xC33C,0x9966,0x0660,
    0x0272,0x04E4,0x4E40,0x2720,0xC936,0x936C,0x39C6,0x639C,
    0x9336,0x9CC6,0x817E,0xE718,0xCCF0,0x0FCC,0x7744,0xEE22,
};

static const uint32_t kBC7P3[64] = {
    0xAA685050,0x6A5A5040,0x5A5A4200,0x5450A0A8,0xA5A50000,0xA0A05050,0x5555A0A0,0x5A5A5050,
    0xAA550000,0xAA555500,0xAAAA5500,0x90906090,0x94949494,0xA4A4A4A4,0xA9A59450,0x2A0A4250,
    0xA5945040,0x0A425054,0xA5A5A500,0x55A0A0A0,0xA8A85454,0x6A6A4040,0xA4A45000,0x1A1A0500,
    0x0050A4A4,0xAAA59090,0x14696914,0x69691400,0xA08585A0,0xAA821414,0x50A4A450,0x6A5A0200,
    0xA9A58000,0x5090A0A0,0xA8A09050,0x24242424,0x00AA5500,0x24924924,0x24492424,0xAA549524,
    0x0A0A0A0A,0xAA985002,0x0000A5A5,0x96960000,0xA5A5000A,0xA0A0A5A5,0x96000000,0x40804080,
    0xA9A8A9A8,0xAAAAAA44,0x2A4A5254,0x00000000,0xAAAAAAAA,0xAA0A0AAA,0x0A0A0A00,0x0000AAAA,
    0xAAA0AAA0,0x0A0A0000,0x0AA00AA0,0xAA00AA00,0x00AA00AA,0xA0A00A0A,0x0A0A0000,0xAAAA0000,
};

static const uint8_t kBC7A2[64] = {
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15, 2, 8, 2, 2, 8, 8,15, 2, 8, 2, 2, 8, 8, 2, 2,
    15,15, 6, 8, 2, 8,15,15, 2, 8, 2, 2, 2,15,15, 6,
     6, 2, 6, 8,15,15, 2, 2,15,15,15,15,15, 2, 2,15,
};
static const uint8_t kBC7A3a[64] = {
     3, 3,15,15, 8, 3,15,15, 8, 8, 6, 6, 6, 5, 3, 3,
     3, 3, 8,15, 3, 3, 6,10, 5, 8, 8, 6, 8, 5,15,15,
     8,15, 3, 5, 6,10, 8,15,15, 3,15, 5,15,15,15,15,
     3,15, 5, 5, 5, 8, 5,10, 5,10, 8,13,15,12, 3, 3,
};
static const uint8_t kBC7A3b[64] = {
    15, 8, 8, 3,15,15, 3, 8,15,15,15,15,15,15,15, 8,
    15, 8,15, 3,15, 8,15, 8, 3,15, 6,10,15,15,10, 8,
    15, 3,15,10,10, 8, 9,10, 6,15, 8,15, 3, 6, 6, 8,
    15, 3,15,15,15,15,15,15,15,15,15,15, 3,15,15, 8,
};

static const uint8_t kBC7W2[4]  = {0,21,43,64};
static const uint8_t kBC7W3[8]  = {0,9,18,27,37,46,55,64};
static const uint8_t kBC7W4[16] = {0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};

static inline uint8_t bc7Lerp(int e0, int e1, int w) {
    return static_cast<uint8_t>(((64 - w) * e0 + w * e1 + 32) >> 6);
}

static void DecodeBC7Block(const uint8_t *src, uint8_t out[4][4][4]) {
    uint64_t lo, hi;
    std::memcpy(&lo, src, 8);
    std::memcpy(&hi, src + 8, 8);

    uint32_t modeBits = static_cast<uint32_t>(lo) & 0xFF;
    if (!modeBits) { std::memset(out, 0, 64); return; }
    int mode = __builtin_ctz(modeBits);

    int bp = mode + 1;
    auto rd = [&](int n) -> uint32_t {
        if (!n) return 0;
        uint32_t v;
        if (bp < 64) {
            v = static_cast<uint32_t>(lo >> bp);
            if (bp + n > 64)
                v |= static_cast<uint32_t>(hi << (64 - bp));
        } else {
            v = static_cast<uint32_t>(hi >> (bp - 64));
        }
        bp += n;
        return v & ((1u << n) - 1);
    };

    const BC7ModeInfo &m = kBC7Mode[mode];
    int part = rd(m.pb), rot = rd(m.rb), isel = rd(m.isb);

    int ep[3][2][4] = {};
    for (int c = 0; c < 3; c++)
        for (int s = 0; s < m.ns; s++) { ep[s][0][c] = rd(m.cb); ep[s][1][c] = rd(m.cb); }
    if (m.ab)
        for (int s = 0; s < m.ns; s++) { ep[s][0][3] = rd(m.ab); ep[s][1][3] = rd(m.ab); }

    int numCh = m.ab ? 4 : 3;
    if (m.epb) {
        for (int s = 0; s < m.ns; s++)
            for (int e = 0; e < 2; e++) {
                int pb = rd(1);
                for (int c = 0; c < numCh; c++) ep[s][e][c] = (ep[s][e][c] << 1) | pb;
            }
    } else if (m.spb) {
        for (int s = 0; s < m.ns; s++) {
            int pb = rd(1);
            for (int e = 0; e < 2; e++)
                for (int c = 0; c < numCh; c++) ep[s][e][c] = (ep[s][e][c] << 1) | pb;
        }
    }

    int cbits = m.cb + ((m.epb || m.spb) ? 1 : 0);
    int abits = m.ab ? m.ab + ((m.epb || m.spb) ? 1 : 0) : 0;
    for (int s = 0; s < m.ns; s++)
        for (int e = 0; e < 2; e++) {
            for (int c = 0; c < 3; c++)
                ep[s][e][c] = (ep[s][e][c] << (8 - cbits)) | (ep[s][e][c] >> (2 * cbits - 8));
            if (m.ab)
                ep[s][e][3] = (ep[s][e][3] << (8 - abits)) | (ep[s][e][3] >> (2 * abits - 8));
            else
                ep[s][e][3] = 255;
        }

    int anchors[3] = {0, 0, 0};
    if (m.ns >= 2) anchors[1] = kBC7A2[part];
    if (m.ns >= 3) { anchors[1] = kBC7A3a[part]; anchors[2] = kBC7A3b[part]; }

    const uint8_t *wt1 = (m.ib == 2) ? kBC7W2 : (m.ib == 3) ? kBC7W3 : kBC7W4;
    int idx1[16];
    for (int i = 0; i < 16; i++) {
        int sub = 0;
        if (m.ns == 2) sub = (kBC7P2[part] >> i) & 1;
        else if (m.ns == 3) sub = (kBC7P3[part] >> (2*i)) & 3;
        bool isAnc = (i == anchors[sub]);
        idx1[i] = rd(m.ib - (isAnc ? 1 : 0));
    }

    int idx2[16] = {};
    const uint8_t *wt2 = nullptr;
    if (m.ib2) {
        wt2 = (m.ib2 == 2) ? kBC7W2 : (m.ib2 == 3) ? kBC7W3 : kBC7W4;
        for (int i = 0; i < 16; i++)
            idx2[i] = rd(m.ib2 - (i == 0 ? 1 : 0));
    }

    for (int i = 0; i < 16; i++) {
        int px = i & 3, py = i >> 2;
        int sub = 0;
        if (m.ns == 2) sub = (kBC7P2[part] >> i) & 1;
        else if (m.ns == 3) sub = (kBC7P3[part] >> (2*i)) & 3;

        int w1 = wt1[idx1[i]];
        uint8_t r = bc7Lerp(ep[sub][0][0], ep[sub][1][0], w1);
        uint8_t g = bc7Lerp(ep[sub][0][1], ep[sub][1][1], w1);
        uint8_t b = bc7Lerp(ep[sub][0][2], ep[sub][1][2], w1);
        uint8_t a = bc7Lerp(ep[sub][0][3], ep[sub][1][3], w1);

        if (m.ib2) {
            int w2v = wt2[idx2[i]];
            if (isel == 0) a = bc7Lerp(ep[sub][0][3], ep[sub][1][3], w2v);
            else { r = bc7Lerp(ep[sub][0][0], ep[sub][1][0], w2v);
                   g = bc7Lerp(ep[sub][0][1], ep[sub][1][1], w2v);
                   b = bc7Lerp(ep[sub][0][2], ep[sub][1][2], w2v); }
        }

        if (rot == 1)      { uint8_t t = a; a = r; r = t; }
        else if (rot == 2) { uint8_t t = a; a = g; g = t; }
        else if (rot == 3) { uint8_t t = a; a = b; b = t; }

        out[py][px][0] = r; out[py][px][1] = g; out[py][px][2] = b; out[py][px][3] = a;
    }
}

static bool DecodeBPTC_RGBA(const uint8_t *data, uint32_t dataSize,
                            uint32_t w, uint32_t h,
                            std::vector<uint8_t> &outRGBA) {
    uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4;
    uint32_t expected = bw * bh * 16;
    if (dataSize < expected) return false;

    outRGBA.resize(static_cast<size_t>(w) * h * 4);

    auto decodeRows = [&](uint32_t rowStart, uint32_t rowEnd) {
        for (uint32_t by = rowStart; by < rowEnd; by++) {
            const uint8_t *block = data + static_cast<size_t>(by) * bw * 16;
            for (uint32_t bx = 0; bx < bw; bx++, block += 16) {
                uint8_t rgba[4][4][4];
                DecodeBC7Block(block, rgba);
                uint32_t px0 = bx * 4, py0 = by * 4;
                if (px0 + 4 <= w && py0 + 4 <= h) {
                    for (int y = 0; y < 4; y++) {
                        uint32_t dstY = py0 + y;
                        size_t off = (static_cast<size_t>(dstY) * w + px0) * 4;
                        std::memcpy(&outRGBA[off], rgba[y], 16);
                    }
                } else {
                    for (int y = 0; y < 4; y++) {
                        uint32_t srcY = py0 + y;
                        if (srcY >= h) break;
                        uint32_t dstY = srcY;
                        for (int x = 0; x < 4; x++) {
                            uint32_t px = px0 + x;
                            if (px >= w) break;
                            size_t off = (static_cast<size_t>(dstY) * w + px) * 4;
                            std::memcpy(&outRGBA[off], rgba[y][x], 4);
                        }
                    }
                }
            }
        }
    };

    constexpr uint32_t kMinRowsForThreading = 64;
    unsigned numThreads = 1;
    if (bh > kMinRowsForThreading) {
        unsigned hw = std::thread::hardware_concurrency();
        numThreads = std::min(std::max(hw, 1u), 8u);
    }

    auto t0 = std::chrono::steady_clock::now();

    if (numThreads <= 1) {
        decodeRows(0, bh);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(numThreads);
        uint32_t rowsPerThread = bh / numThreads;
        uint32_t remainder = bh % numThreads;
        uint32_t start = 0;
        for (unsigned t = 0; t < numThreads; t++) {
            uint32_t end = start + rowsPerThread + (t < remainder ? 1 : 0);
            threads.emplace_back(decodeRows, start, end);
            start = end;
        }
        for (auto &t : threads) t.join();
    }

    auto t1 = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    GLES_LOGI("BC7 decode %ux%u: %lld ms (%u threads, %u block-rows)",
              w, h, (long long)ms, numThreads, bh);
    spdlog::info("krkrgles: BC7 decode {}x{}: {} ms ({} threads)", w, h, ms, numThreads);

    return true;
}

static bool IsBPTCFormat(GLenum fmt) { return fmt == 0x8E8C; }

// ---------------------------------------------------------------------------
// Software ETC2 + EAC RGBA8 decoder (fallback for ANGLE GLES backend)
// ---------------------------------------------------------------------------

const int kETC2ModifierTable[8][4] = {
    {  2,   8,  -2,   -8}, {  5,  17,  -5,  -17}, {  9,  29,  -9,  -29}, { 13,  42, -13,  -42},
    { 18,  60, -18,  -60}, { 24,  80, -24,  -80}, { 33, 106, -33, -106}, { 47, 183, -47, -183}
};
const int kEACModifierTable[16][8] = {
    { -3, -6,  -9, -15,  2,  5,  8, 14}, { -3, -7, -10, -13,  2,  6,  9, 12},
    { -2, -5,  -8, -13,  1,  4,  7, 12}, { -2, -4,  -6, -13,  1,  3,  5, 12},
    { -3, -6,  -8, -12,  2,  5,  7, 11}, { -3, -7,  -9, -11,  2,  6,  8, 10},
    { -4, -7,  -8, -11,  3,  6,  7, 10}, { -3, -5,  -8, -11,  2,  4,  7, 10},
    { -2, -6,  -8, -10,  1,  5,  7,  9}, { -2, -5,  -8, -10,  1,  4,  7,  9},
    { -2, -4,  -8, -10,  1,  3,  7,  9}, { -2, -5,  -7, -10,  1,  4,  6,  9},
    { -3, -4,  -7, -10,  2,  3,  6,  9}, { -1, -2,  -3, -10,  0,  1,  2,  9},
    { -4, -6,  -8,  -9,  3,  5,  7,  8}, { -3, -5,  -7,  -9,  2,  4,  6,  8}
};

inline uint8_t clamp255(int v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

inline int extend4to8(int v) { return (v << 4) | v; }
inline int extend5to8(int v) { return (v << 3) | (v >> 2); }
inline int extend6to8(int v) { return (v << 2) | (v >> 4); }
inline int extend7to8(int v) { return (v << 1) | (v >> 6); }

const int kETC2DistTable[8] = { 3, 6, 11, 16, 23, 32, 47, 64 };

void DecodeETC2Block(const uint8_t *src, uint8_t rgba[4][4][4]) {
    uint32_t hi = (static_cast<uint32_t>(src[0]) << 24) |
                  (static_cast<uint32_t>(src[1]) << 16) |
                  (static_cast<uint32_t>(src[2]) << 8)  |
                  static_cast<uint32_t>(src[3]);
    uint32_t lo = (static_cast<uint32_t>(src[4]) << 24) |
                  (static_cast<uint32_t>(src[5]) << 16) |
                  (static_cast<uint32_t>(src[6]) << 8)  |
                  static_cast<uint32_t>(src[7]);

    bool diffBit = (hi >> 1) & 1;
    bool flipBit = hi & 1;

    if (!diffBit) {
        // Individual mode
        int r1 = extend4to8((hi >> 28) & 0xF);
        int r2 = extend4to8((hi >> 24) & 0xF);
        int g1 = extend4to8((hi >> 20) & 0xF);
        int g2 = extend4to8((hi >> 16) & 0xF);
        int b1 = extend4to8((hi >> 12) & 0xF);
        int b2 = extend4to8((hi >>  8) & 0xF);
        int tbl1 = (hi >> 5) & 0x7;
        int tbl2 = (hi >> 2) & 0x7;

        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int pixelIdx = x * 4 + y;
            int msb = (lo >> (31 - pixelIdx)) & 1;
            int lsb = (lo >> (15 - pixelIdx)) & 1;
            int idx = (msb << 1) | lsb;
            bool sb2 = flipBit ? (y >= 2) : (x >= 2);
            int mod = kETC2ModifierTable[sb2 ? tbl2 : tbl1][idx];
            rgba[y][x][0] = clamp255((sb2 ? r2 : r1) + mod);
            rgba[y][x][1] = clamp255((sb2 ? g2 : g1) + mod);
            rgba[y][x][2] = clamp255((sb2 ? b2 : b1) + mod);
            rgba[y][x][3] = 255;
        }
        return;
    }

    // Differential mode: check for overflow → T, H, or Planar
    int R = (hi >> 27) & 0x1F;
    int dR = static_cast<int>((hi >> 24) & 0x7); if (dR >= 4) dR -= 8;
    int G = (hi >> 19) & 0x1F;
    int dG = static_cast<int>((hi >> 16) & 0x7); if (dG >= 4) dG -= 8;
    int B = (hi >> 11) & 0x1F;
    int dB = static_cast<int>((hi >>  8) & 0x7); if (dB >= 4) dB -= 8;

    int R2c = R + dR, G2c = G + dG, B2c = B + dB;

    if (R2c < 0 || R2c > 31) {
        // --- T mode (etcpack: THUMB59T) ---
        // R1 = bits[58:57,56:55], G1 = bits[54:51], B1 = bits[50:47]
        // R2 = bits[46:43], G2 = bits[42:39], B2 = bits[38:35], d = bits[34:32]
        int r1 = extend4to8((((src[0] >> 1) & 0x3) << 2) | ((src[0] & 0x1) << 1) | ((src[1] >> 7) & 0x1));
        int g1 = extend4to8((src[1] >> 3) & 0xF);
        int b1 = extend4to8(((src[1] & 0x7) << 1) | ((src[2] >> 7) & 0x1));
        int r2 = extend4to8((src[2] >> 3) & 0xF);
        int g2 = extend4to8(((src[2] & 0x7) << 1) | ((src[3] >> 7) & 0x1));
        int b2 = extend4to8((src[3] >> 3) & 0xF);
        int distIdx = src[3] & 0x7;
        int dist = kETC2DistTable[distIdx];
        int paint[4][3] = {
            { r1, g1, b1 },
            { clamp255(r2 + dist), clamp255(g2 + dist), clamp255(b2 + dist) },
            { r2, g2, b2 },
            { clamp255(r2 - dist), clamp255(g2 - dist), clamp255(b2 - dist) }
        };
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int pixelIdx = x * 4 + y;
            int msb = (lo >> (31 - pixelIdx)) & 1;
            int lsb = (lo >> (15 - pixelIdx)) & 1;
            int idx = (msb << 1) | lsb;
            rgba[y][x][0] = clamp255(paint[idx][0]);
            rgba[y][x][1] = clamp255(paint[idx][1]);
            rgba[y][x][2] = clamp255(paint[idx][2]);
            rgba[y][x][3] = 255;
        }
        return;
    }

    if (G2c < 0 || G2c > 31) {
        // --- H mode (etcpack: THUMB58H) ---
        // Color0 = bits[57:46], Color1 = bits[45:34], d = bits[34:33]
        int r1_4 = ((src[0] & 0x3) << 2) | ((src[1] >> 6) & 0x3);
        int g1_4 = (src[1] >> 2) & 0xF;
        int b1_4 = ((src[1] & 0x3) << 2) | ((src[2] >> 6) & 0x3);
        int r2_4 = (src[2] >> 2) & 0xF;
        int g2_4 = ((src[2] & 0x3) << 2) | ((src[3] >> 6) & 0x3);
        int b2_4 = (src[3] >> 2) & 0xF;
        int r1 = extend4to8(r1_4), g1 = extend4to8(g1_4), b1 = extend4to8(b1_4);
        int r2 = extend4to8(r2_4), g2 = extend4to8(g2_4), b2 = extend4to8(b2_4);
        int distIdx = (src[3] >> 1) & 0x3;
        int packed0 = (r1_4 << 8) | (g1_4 << 4) | b1_4;
        int packed1 = (r2_4 << 8) | (g2_4 << 4) | b2_4;
        if (packed0 >= packed1) distIdx = (distIdx << 1) | 1;
        else                    distIdx = distIdx << 1;
        int dist = kETC2DistTable[distIdx];
        int paint[4][3] = {
            { clamp255(r1 + dist), clamp255(g1 + dist), clamp255(b1 + dist) },
            { clamp255(r1 - dist), clamp255(g1 - dist), clamp255(b1 - dist) },
            { clamp255(r2 + dist), clamp255(g2 + dist), clamp255(b2 + dist) },
            { clamp255(r2 - dist), clamp255(g2 - dist), clamp255(b2 - dist) }
        };
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            int pixelIdx = x * 4 + y;
            int msb = (lo >> (31 - pixelIdx)) & 1;
            int lsb = (lo >> (15 - pixelIdx)) & 1;
            int idx = (msb << 1) | lsb;
            rgba[y][x][0] = clamp255(paint[idx][0]);
            rgba[y][x][1] = clamp255(paint[idx][1]);
            rgba[y][x][2] = clamp255(paint[idx][2]);
            rgba[y][x][3] = 255;
        }
        return;
    }

    if (B2c < 0 || B2c > 31) {
        // --- Planar mode (etcpack: Planar57) ---
        // RO=bits[62:57], GO=bits[54:48], BO=bits[44:39]
        // RH=bits[38:33], GH=bits[32:26], BH=bits[25:20]
        // RV=bits[19:14], GV=bits[13:7],  BV=bits[6:1]
        int RO = extend6to8((src[0] >> 1) & 0x3F);
        int GO = extend7to8(((src[0] & 0x1) << 6) | ((src[1] >> 2) & 0x3F));
        int BO = extend6to8(((src[2] & 0x1F) << 1) | ((src[3] >> 7) & 0x1));
        int RH = extend6to8((src[3] >> 1) & 0x3F);
        int GH = extend7to8(((src[3] & 0x1) << 6) | ((src[4] >> 2) & 0x3F));
        int BH = extend6to8(((src[4] & 0x3) << 4) | ((src[5] >> 4) & 0xF));
        int RV = extend6to8(((src[5] & 0xF) << 2) | ((src[6] >> 6) & 0x3));
        int GV = extend7to8(((src[6] & 0x3F) << 1) | ((src[7] >> 7) & 0x1));
        int BV = extend6to8((src[7] >> 1) & 0x3F);
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
            rgba[y][x][0] = clamp255((x * (RH - RO) + y * (RV - RO) + 4 * RO + 2) >> 2);
            rgba[y][x][1] = clamp255((x * (GH - GO) + y * (GV - GO) + 4 * GO + 2) >> 2);
            rgba[y][x][2] = clamp255((x * (BH - BO) + y * (BV - BO) + 4 * BO + 2) >> 2);
            rgba[y][x][3] = 255;
        }
        return;
    }

    // --- Standard differential mode ---
    int r1 = extend5to8(R), g1 = extend5to8(G), b1 = extend5to8(B);
    int r2 = extend5to8(R2c), g2 = extend5to8(G2c), b2 = extend5to8(B2c);
    int tbl1 = (hi >> 5) & 0x7;
    int tbl2 = (hi >> 2) & 0x7;

    for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        int pixelIdx = x * 4 + y;
        int msb = (lo >> (31 - pixelIdx)) & 1;
        int lsb = (lo >> (15 - pixelIdx)) & 1;
        int idx = (msb << 1) | lsb;
        bool sb2 = flipBit ? (y >= 2) : (x >= 2);
        int mod = kETC2ModifierTable[sb2 ? tbl2 : tbl1][idx];
        rgba[y][x][0] = clamp255((sb2 ? r2 : r1) + mod);
        rgba[y][x][1] = clamp255((sb2 ? g2 : g1) + mod);
        rgba[y][x][2] = clamp255((sb2 ? b2 : b1) + mod);
        rgba[y][x][3] = 255;
    }
}

void DecodeEACBlock(const uint8_t *src, uint8_t alpha[4][4]) {
    int base = src[0];
    int multiplier = (src[1] >> 4) & 0xF;
    int tableIdx = src[1] & 0xF;
    if (multiplier == 0) multiplier = 1;

    uint64_t bits = 0;
    for (int i = 2; i < 8; ++i) bits = (bits << 8) | src[i];

    for (int i = 0; i < 16; ++i) {
        int shift = 45 - i * 3;
        int pixIdx = (bits >> shift) & 0x7;
        int val = base + kEACModifierTable[tableIdx][pixIdx] * multiplier;
        int x = i / 4, y = i % 4;
        alpha[y][x] = clamp255(val);
    }
}

bool DecodeETC2RGBA(const uint8_t *compData, uint32_t dataSize,
                           uint32_t w, uint32_t h,
                           std::vector<uint8_t> &outRGBA) {
    uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4;
    uint32_t expectedSize = bw * bh * 16;
    if (dataSize < expectedSize) return false;

    outRGBA.resize(static_cast<size_t>(w) * h * 4);
    const uint8_t *block = compData;

    for (uint32_t by = 0; by < bh; ++by) {
        for (uint32_t bx = 0; bx < bw; ++bx, block += 16) {
            uint8_t alpha[4][4];
            uint8_t rgba[4][4][4];
            DecodeEACBlock(block, alpha);
            DecodeETC2Block(block + 8, rgba);

            for (int y = 0; y < 4; ++y) {
                uint32_t srcY = by * 4 + y;
                if (srcY >= h) break;
                uint32_t dstY = srcY;
                for (int x = 0; x < 4; ++x) {
                    uint32_t px = bx * 4 + x;
                    if (px >= w) break;
                    size_t off = (static_cast<size_t>(dstY) * w + px) * 4;
                    outRGBA[off + 0] = rgba[y][x][0];
                    outRGBA[off + 1] = rgba[y][x][1];
                    outRGBA[off + 2] = rgba[y][x][2];
                    outRGBA[off + 3] = alpha[y][x];
                }
            }
        }
    }
    return true;
}

bool DecodeETC2RGB(const uint8_t *compData, uint32_t dataSize,
                          uint32_t w, uint32_t h,
                          std::vector<uint8_t> &outRGBA) {
    uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4;
    uint32_t expectedSize = bw * bh * 8;
    if (dataSize < expectedSize) return false;

    outRGBA.resize(static_cast<size_t>(w) * h * 4);
    const uint8_t *block = compData;

    for (uint32_t by = 0; by < bh; ++by) {
        for (uint32_t bx = 0; bx < bw; ++bx, block += 8) {
            uint8_t rgba[4][4][4];
            DecodeETC2Block(block, rgba);
            for (int y = 0; y < 4; ++y) {
                uint32_t srcY = by * 4 + y;
                if (srcY >= h) break;
                uint32_t dstY = srcY;
                for (int x = 0; x < 4; ++x) {
                    uint32_t px = bx * 4 + x;
                    if (px >= w) break;
                    size_t off = (static_cast<size_t>(dstY) * w + px) * 4;
                    outRGBA[off + 0] = rgba[y][x][0];
                    outRGBA[off + 1] = rgba[y][x][1];
                    outRGBA[off + 2] = rgba[y][x][2];
                    outRGBA[off + 3] = 255;
                }
            }
        }
    }
    return true;
}

const std::vector<GLint> &GetSupportedCompressedFormats() {
    static std::vector<GLint> cached;
    static bool inited = false;
    if (!inited) {
        GLint n = 0;
        glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS, &n);
        if (n > 0) {
            cached.resize(n);
            glGetIntegerv(GL_COMPRESSED_TEXTURE_FORMATS, cached.data());
        }
        inited = true;
    }
    return cached;
}

bool IsCompressedFormatSupported(GLenum internalFormat) {
    for (GLint f : GetSupportedCompressedFormats()) {
        if (static_cast<GLenum>(f) == internalFormat) return true;
    }
    return false;
}

bool IsETC2Format(GLenum fmt) {
    return fmt == 0x9274 || fmt == 0x9278 || // RGB8, RGBA8 (EAC)
           fmt == 0x9275 || fmt == 0x9279 || // SRGB8, SRGB8_A8 (EAC)
           fmt == 0x9276 || fmt == 0x9277;   // punchthrough alpha
}

bool IsETC2WithAlpha(GLenum fmt) {
    return fmt == 0x9278 || fmt == 0x9279;
}

} // end anonymous namespace

extern "C" GLuint LoadKtxTexture(const uint8_t *data, size_t dataSize) {
    if (dataSize < sizeof(KtxHeader)) return 0;
    const KtxHeader *hdr = reinterpret_cast<const KtxHeader *>(data);

    static const uint8_t KTX_MAGIC[12] = {
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31, 0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
    };
    if (std::memcmp(hdr->identifier, KTX_MAGIC, 12) != 0) return 0;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    if (!tex) return 0;
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // 部分 mip 链（如仅 2 级）时设置 MAX_LEVEL，避免 Cubism 的 LINEAR_MIPMAP_LINEAR 采样判为不完全纹理而返回黑色。
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL,
                    static_cast<GLint>(hdr->numberOfMipmapLevels > 0 ? hdr->numberOfMipmapLevels - 1 : 0));

    const bool compressed = (hdr->glType == 0 && hdr->glFormat == 0);
    const uint8_t *ptr = data + sizeof(KtxHeader) + hdr->bytesOfKeyValueData;
    uint32_t w = hdr->pixelWidth, h = hdr->pixelHeight;
    uint32_t levels = hdr->numberOfMipmapLevels;
    if (levels == 0) levels = 1;

    GLES_LOGI("KTX %ux%u internalFmt=0x%04X fmt=0x%04X type=0x%04X compressed=%d levels=%u",
              w, h, hdr->glInternalFormat, hdr->glFormat, hdr->glType, compressed, levels);
    spdlog::info("krkrgles: KTX {}x{} internalFmt=0x{} fmt=0x{} type=0x{} compressed={} levels={}",
                 w, h, hdr->glInternalFormat, hdr->glFormat, hdr->glType, compressed, levels);

    enum DecodeMethod { DECODE_NONE, DECODE_ETC2, DECODE_BPTC };
    DecodeMethod decodeMeth = DECODE_NONE;

    if (compressed && IsBPTCFormat(hdr->glInternalFormat) &&
        !IsCompressedFormatSupported(hdr->glInternalFormat)) {
        GLES_LOGI("BPTC format 0x%04X not supported by GPU -> BC7 software decode",
                  hdr->glInternalFormat);
        decodeMeth = DECODE_BPTC;
    } else if (compressed && IsBPTCFormat(hdr->glInternalFormat)) {
        GLES_LOGI("BPTC format 0x%04X supported by GPU -> hardware path",
                  hdr->glInternalFormat);
    } else if (compressed && IsETC2Format(hdr->glInternalFormat) &&
               !IsCompressedFormatSupported(hdr->glInternalFormat)) {
        GLES_LOGI("ETC2 format 0x%04X not supported by GPU -> software decode (withAlpha=%d)",
                  hdr->glInternalFormat, IsETC2WithAlpha(hdr->glInternalFormat));
        decodeMeth = DECODE_ETC2;
    } else if (compressed && IsETC2Format(hdr->glInternalFormat)) {
        GLES_LOGI("ETC2 format 0x%04X supported by GPU -> hardware path",
                  hdr->glInternalFormat);
    } else if (compressed && !IsCompressedFormatSupported(hdr->glInternalFormat)) {
        GLES_LOGW("compressed format 0x%04X not supported, texture skipped", hdr->glInternalFormat);
        spdlog::warn("krkrgles: compressed format 0x{} not supported", hdr->glInternalFormat);
        glDeleteTextures(1, &tex);
        return 0;
    }

    if (decodeMeth != DECODE_NONE) {
        uint32_t mw = w, mh = h;
        for (uint32_t level = 0; level < levels; ++level) {
            if (ptr + 4 > data + dataSize) break;
            uint32_t imageSize;
            std::memcpy(&imageSize, ptr, 4);
            ptr += 4;
            if (ptr + imageSize > data + dataSize) break;

            std::vector<uint8_t> decoded;
            bool ok = false;
            if (decodeMeth == DECODE_BPTC)
                ok = DecodeBPTC_RGBA(ptr, imageSize, mw, mh, decoded);
            else if (IsETC2WithAlpha(hdr->glInternalFormat))
                ok = DecodeETC2RGBA(ptr, imageSize, mw, mh, decoded);
            else
                ok = DecodeETC2RGB(ptr, imageSize, mw, mh, decoded);

            if (ok) {
                glTexImage2D(GL_TEXTURE_2D, static_cast<GLint>(level), GL_RGBA,
                             static_cast<GLsizei>(mw), static_cast<GLsizei>(mh),
                             0, GL_RGBA, GL_UNSIGNED_BYTE, decoded.data());
                GLES_LOGI("  level %u: %ux%u decoded OK (dataSize=%u decodedSize=%zu)",
                          level, mw, mh, imageSize, decoded.size());
            } else {
                GLES_LOGW("  level %u: %ux%u decode FAILED (dataSize=%u)", level, mw, mh, imageSize);
            }
            ptr += (imageSize + 3) & ~3u;
            mw = (mw > 1) ? mw / 2 : 1;
            mh = (mh > 1) ? mh / 2 : 1;
        }
    } else {
        uint32_t mw = w, mh = h;
        for (uint32_t level = 0; level < levels; ++level) {
            if (ptr + 4 > data + dataSize) break;
            uint32_t imageSize;
            std::memcpy(&imageSize, ptr, 4);
            ptr += 4;
            if (ptr + imageSize > data + dataSize) break;

            if (compressed) {
                glCompressedTexImage2D(GL_TEXTURE_2D, static_cast<GLint>(level),
                                      hdr->glInternalFormat,
                                      static_cast<GLsizei>(mw), static_cast<GLsizei>(mh),
                                      0, static_cast<GLsizei>(imageSize), ptr);
            } else {
                glTexImage2D(GL_TEXTURE_2D, static_cast<GLint>(level),
                             static_cast<GLint>(hdr->glInternalFormat),
                             static_cast<GLsizei>(mw), static_cast<GLsizei>(mh),
                             0, hdr->glFormat, hdr->glType, ptr);
            }
            ptr += (imageSize + 3) & ~3u;
            mw = (mw > 1) ? mw / 2 : 1;
            mh = (mh > 1) ? mh / 2 : 1;
        }
    }

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        GLES_LOGW("KTX upload GL error 0x%04X, deleting texture", err);
        spdlog::warn("krkrgles: KTX upload GL error 0x{}", err);
        glDeleteTextures(1, &tex);
        return 0;
    }

    GLES_LOGI("KTX texture loaded OK: texId=%u", tex);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

// ---------------------------------------------------------------------------
// PNG texture loader — decode from memory, upload as RGBA8
// ---------------------------------------------------------------------------
namespace {
struct PngMemReader { const uint8_t *data; size_t size; size_t offset; };
static void pngReadMemory(png_structp png, png_bytep out, png_size_t count) {
    auto *r = static_cast<PngMemReader *>(png_get_io_ptr(png));
    if (r->offset + count > r->size) { png_error(png, "read past end"); return; }
    std::memcpy(out, r->data + r->offset, count);
    r->offset += count;
}
} // anon

extern "C" GLuint LoadPngTexture(const uint8_t *data, size_t dataSize) {
    if (dataSize < 8 || png_sig_cmp(data, 0, 8) != 0) return 0;

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return 0;
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); return 0; }

    std::vector<uint8_t> pixels;
    uint32_t w = 0, h = 0;

    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        return 0;
    }

    PngMemReader reader{data, dataSize, 0};
    png_set_read_fn(png, &reader, pngReadMemory);
    png_read_info(png, info);

    w = png_get_image_width(png, info);
    h = png_get_image_height(png, info);
    png_byte colorType = png_get_color_type(png, info);
    png_byte bitDepth  = png_get_bit_depth(png, info);

    if (bitDepth == 16) png_set_strip_16(png);
    if (colorType == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (colorType == PNG_COLOR_TYPE_GRAY && bitDepth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (colorType == PNG_COLOR_TYPE_RGB || colorType == PNG_COLOR_TYPE_GRAY ||
        colorType == PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    if (colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    png_read_update_info(png, info);

    size_t rowBytes = png_get_rowbytes(png, info);
    pixels.resize(rowBytes * h);
    std::vector<png_bytep> rows(h);
    for (uint32_t y = 0; y < h; ++y) rows[y] = pixels.data() + y * rowBytes;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);

    GLuint tex = 0;
    glGenTextures(1, &tex);
    if (!tex) return 0;
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA,
                 static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        GLES_LOGW("PNG upload GL error 0x%04X", err);
        glDeleteTextures(1, &tex);
        return 0;
    }

    GLES_LOGI("PNG texture loaded OK: %ux%u texId=%u", w, h, tex);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

bool Live2DDecodeKtxRGBA(const uint8_t *data, size_t dataSize, Live2DDecodedTexture *out)
{
    if (!data || !out || dataSize < sizeof(KtxHeader)) return false;
    out->mips.clear();
    out->width = out->height = 0;
    const KtxHeader *hdr = reinterpret_cast<const KtxHeader *>(data);
    static const uint8_t KTX_MAGIC[12] = {
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31, 0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
    };
    if (std::memcmp(hdr->identifier, KTX_MAGIC, 12) != 0) return false;
    const uint8_t *ptr = data + sizeof(KtxHeader) + hdr->bytesOfKeyValueData;
    uint32_t w = hdr->pixelWidth, h = hdr->pixelHeight;
    uint32_t levels = hdr->numberOfMipmapLevels ? hdr->numberOfMipmapLevels : 1;
    out->width = (int)w;
    out->height = (int)h;
    const bool compressed = (hdr->glType == 0 && hdr->glFormat == 0);
    const bool isBptc = compressed && hdr->glInternalFormat == 0x8E8C;
    const bool isEtc2 = compressed && (hdr->glInternalFormat == 0x9274 ||
                                       hdr->glInternalFormat == 0x9278 ||
                                       hdr->glInternalFormat == 0x9275 ||
                                       hdr->glInternalFormat == 0x9279 ||
                                       hdr->glInternalFormat == 0x9276 ||
                                       hdr->glInternalFormat == 0x9277);
    const bool isEtc2Alpha = isEtc2 && (hdr->glInternalFormat == 0x9278 ||
                                        hdr->glInternalFormat == 0x9279);
    const bool isRawRgba = !compressed && hdr->glFormat == 0x1908 &&
                           hdr->glType == 0x1401;
    if (!isBptc && !isEtc2 && !isRawRgba) return false;

    uint32_t mw = w, mh = h;
    for (uint32_t level = 0; level < levels; ++level)
    {
        if (ptr + 4 > data + dataSize) break;
        uint32_t imageSize = 0;
        std::memcpy(&imageSize, ptr, 4);
        ptr += 4;
        if (imageSize > (uint32_t)(data + dataSize - ptr)) return false;

        std::vector<uint8_t> decoded;
        bool ok = false;
        if (isBptc)
            ok = DecodeBPTC_RGBA(ptr, imageSize, mw, mh, decoded);
        else if (isEtc2)
            ok = isEtc2Alpha ? DecodeETC2RGBA(ptr, imageSize, mw, mh, decoded)
                             : DecodeETC2RGB(ptr, imageSize, mw, mh, decoded);
        else
        {
            const size_t need = (size_t)mw * (size_t)mh * 4;
            if (imageSize >= need)
            {
                decoded.assign(ptr, ptr + need);
                ok = true;
            }
        }
        if (!ok || decoded.empty()) return false;
        out->mips.push_back(std::move(decoded));
        ptr += (imageSize + 3u) & ~3u;
        mw = (mw > 1) ? mw / 2 : 1;
        mh = (mh > 1) ? mh / 2 : 1;
    }
    return !out->mips.empty();
}

bool Live2DDecodePngRGBA(const uint8_t *data, size_t dataSize, Live2DDecodedTexture *out)
{
    if (!data || !out || dataSize < 8 || png_sig_cmp(data, 0, 8) != 0) return false;
    out->mips.clear();
    out->width = out->height = 0;

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); return false; }

    std::vector<uint8_t> pixels;
    uint32_t w = 0, h = 0;
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }

    PngMemReader reader{data, dataSize, 0};
    png_set_read_fn(png, &reader, pngReadMemory);
    png_read_info(png, info);
    w = png_get_image_width(png, info);
    h = png_get_image_height(png, info);
    png_byte colorType = png_get_color_type(png, info);
    png_byte bitDepth  = png_get_bit_depth(png, info);

    if (bitDepth == 16) png_set_strip_16(png);
    if (colorType == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (colorType == PNG_COLOR_TYPE_GRAY && bitDepth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (colorType == PNG_COLOR_TYPE_RGB || colorType == PNG_COLOR_TYPE_GRAY ||
        colorType == PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    if (colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    png_read_update_info(png, info);

    size_t rowBytes = png_get_rowbytes(png, info);
    if (rowBytes < (size_t)w * 4) {
        png_destroy_read_struct(&png, &info, nullptr);
        return false;
    }
    pixels.resize(rowBytes * h);
    std::vector<png_bytep> rows(h);
    for (uint32_t y = 0; y < h; ++y) rows[y] = pixels.data() + y * rowBytes;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);

    // 紧密打包成 RGBA8
    std::vector<uint8_t> dst((size_t)w * h * 4);
    for (uint32_t y = 0; y < h; ++y)
        std::memcpy(dst.data() + (size_t)y * w * 4, pixels.data() + (size_t)y * rowBytes, (size_t)w * 4);
    out->width = (int)w;
    out->height = (int)h;
    out->mips.push_back(std::move(dst));
    return true;
}

// ---------------------------------------------------------------------------
// Registered Layer（Live2DDevice 捕获的 TJS Layer 对象）
// ---------------------------------------------------------------------------
namespace {
iTJSDispatch2 *g_registeredLayer = nullptr;
}

void KrkrGLES_SetRegisteredLayer(iTJSDispatch2 *layer)
{
    if (layer == g_registeredLayer) return;
    if (layer) layer->AddRef();
    if (g_registeredLayer) g_registeredLayer->Release();
    g_registeredLayer = layer;
    spdlog::info("krkrgles: registered layer {} -> {}", (void *)g_registeredLayer, (void *)layer);
}

iTJSDispatch2 *KrkrGLES_GetRegisteredLayer()
{
    return g_registeredLayer;
}


// ---------------------------------------------------------------------------
// Live2DGL：GL 上下文作用域
// ---------------------------------------------------------------------------
namespace Live2DGL {

namespace {
int g_depth = 0;

EGLDisplay g_eglDpy = EGL_NO_DISPLAY;
EGLContext g_eglCtx = EGL_NO_CONTEXT;
EGLConfig  g_eglCfg = nullptr;

bool EnsureOwnEGLContext()
{
    if (g_eglCtx != EGL_NO_CONTEXT && g_eglDpy != EGL_NO_DISPLAY)
        return true;

    g_eglDpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (g_eglDpy == EGL_NO_DISPLAY) {
        spdlog::error("Live2DGL: eglGetDisplay failed (0x{})", (unsigned)eglGetError());
        return false;
    }
    EGLint major = 0, minor = 0;
    if (!eglInitialize(g_eglDpy, &major, &minor)) {
        spdlog::error("Live2DGL: eglInitialize failed (0x{})", (unsigned)eglGetError());
        g_eglDpy = EGL_NO_DISPLAY;
        return false;
    }
    eglBindAPI(EGL_OPENGL_ES_API);

    auto tryCreate = [&](EGLint renderableType, EGLint ctxVersion) -> bool {
        const EGLint cfgAttribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, renderableType,
            EGL_RED_SIZE, 8,
            EGL_GREEN_SIZE, 8,
            EGL_BLUE_SIZE, 8,
            EGL_ALPHA_SIZE, 8,
            EGL_NONE
        };
        EGLint num = 0;
        if (!eglChooseConfig(g_eglDpy, cfgAttribs, &g_eglCfg, 1, &num) || num < 1) {
            g_eglCfg = nullptr;
            return false;
        }
        const EGLint ctxAttribs[] = {
            EGL_CONTEXT_CLIENT_VERSION, ctxVersion,
            EGL_NONE
        };
        g_eglCtx = eglCreateContext(g_eglDpy, g_eglCfg, EGL_NO_CONTEXT, ctxAttribs);
        return g_eglCtx != EGL_NO_CONTEXT;
    };

    if (!tryCreate(EGL_OPENGL_ES3_BIT, 3) && !tryCreate(EGL_OPENGL_ES2_BIT, 2)) {
        spdlog::error("Live2DGL: eglCreateContext failed (0x{})", (unsigned)eglGetError());
        g_eglCtx = EGL_NO_CONTEXT;
        g_eglDpy = EGL_NO_DISPLAY;
        return false;
    }
    spdlog::info("Live2DGL: created own EGL ES context ({}x{})", (int)major, (int)minor);
    return true;
}
} // namespace

bool EngineIsGLBackend()
{
    auto *be = krkrsdl3::TVPGetRenderBackend();
    if (!be) return false;
    const char *name = be->GetName();
    if (!name) return false;
    std::string n(name);
    return n == "opengl" || n == "gles3" || n == "gles2";
}

void MakeOwnContextCurrent()
{
    if (g_eglDpy != EGL_NO_DISPLAY && g_eglCtx != EGL_NO_CONTEXT)
        eglMakeCurrent(g_eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g_eglCtx);
}

bool Enter()
{
    if (g_depth > 0) {
        ++g_depth;
        return true;
    }

    if (!EnsureOwnEGLContext())
        return false;
    if (!eglMakeCurrent(g_eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g_eglCtx)) {
        spdlog::error("Live2DGL: eglMakeCurrent failed (0x{})", (unsigned)eglGetError());
        return false;
    }
    g_depth = 1;
    return true;
}

void Leave()
{
    if (g_depth <= 0) return;
    if (--g_depth > 0) return;

    if (g_eglDpy != EGL_NO_DISPLAY)
        eglMakeCurrent(g_eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    // 引擎是 GL 后端时恢复其上下文；Vulkan/软件后端为 no-op。
    TVPPluginRestoreEngineGLContext();
}

EGLDisplay GetEglDisplay() { return g_eglDpy; }
EGLContext GetEglContext() { return g_eglCtx; }
EGLConfig GetEglConfig() { return g_eglCfg; }

void Shutdown()
{
    g_depth = 0;
    if (g_eglDpy != EGL_NO_DISPLAY)
    {
        eglBindAPI(EGL_OPENGL_ES_API);
        eglMakeCurrent(g_eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (g_eglCtx != EGL_NO_CONTEXT)
        {
            eglDestroyContext(g_eglDpy, g_eglCtx);
            g_eglCtx = EGL_NO_CONTEXT;
        }
        eglTerminate(g_eglDpy);
        g_eglDpy = EGL_NO_DISPLAY;
    }
    g_eglCfg = nullptr;
}

} // namespace Live2DGL

// ---------------------------------------------------------------------------
// 外部 FBO 纹理（Vulkan 后端导出 dma-buf，本插件 EGL/GLES 导入为纹理）
// ---------------------------------------------------------------------------
namespace {
GLuint g_extFBOGLTex = 0;
EGLImage g_extFBOEGLImage = EGL_NO_IMAGE_KHR;
void* g_extFBOBackendTex = nullptr;
int g_extFBOWidth = 0, g_extFBOHeight = 0;
GLuint g_live2dLastFBO = 0;
int g_live2dLastW = 0, g_live2dLastH = 0;
tTVPLayerGPUSource g_live2dLayerSource;
} // namespace

unsigned int Live2DCreateExternalFBOTexture(int width, int height)
{
    Live2DDestroyExternalFBOTexture();
    if (width <= 0 || height <= 0)
        return 0;
    krkrsdl3::iTVPRenderBackend* backend = krkrsdl3::TVPGetRenderBackend();
    if (!backend)
        return 0;
    krkrsdl3::TVPExternalTextureDesc desc;
    {
        krkrsdl3::tTVPCompositorLock lock;
        desc = backend->CreateExternalTexture(width, height);
    }
    if (!desc.texture)
    {
        if (desc.fd >= 0)
            close(desc.fd);
        return 0;
    }
    auto releaseBackend = [&]() {
        if (desc.texture)
        {
            krkrsdl3::tTVPCompositorLock lock;
            backend->DestroyTexture(desc.texture);
            desc.texture = nullptr;
        }
    };
    EGLDisplay dpy = Live2DGL::GetEglDisplay();
    EGLAttrib attrs[32];
    int n = 0;
    attrs[n++] = EGL_WIDTH;
    attrs[n++] = width;
    attrs[n++] = EGL_HEIGHT;
    attrs[n++] = height;
    attrs[n++] = EGL_LINUX_DRM_FOURCC_EXT;
    attrs[n++] = (EGLAttrib)desc.fourcc;
    attrs[n++] = EGL_DMA_BUF_PLANE0_FD_EXT;
    attrs[n++] = desc.fd;
    attrs[n++] = EGL_DMA_BUF_PLANE0_OFFSET_EXT;
    attrs[n++] = (EGLAttrib)desc.offset;
    attrs[n++] = EGL_DMA_BUF_PLANE0_PITCH_EXT;
    attrs[n++] = (EGLAttrib)desc.stride;
    attrs[n++] = EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT;
    attrs[n++] = (EGLAttrib)(uint32_t)(desc.modifier & 0xffffffffu);
    attrs[n++] = EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT;
    attrs[n++] = (EGLAttrib)(uint32_t)(desc.modifier >> 32);
    attrs[n++] = EGL_NONE;
    if (dpy == EGL_NO_DISPLAY)
    {
        close(desc.fd);
        releaseBackend();
        return 0;
    }
    EGLImage img = eglCreateImage(dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attrs);
    close(desc.fd);
    if (img == EGL_NO_IMAGE_KHR)
    {
        releaseBackend();
        return 0;
    }
    GLuint tex = 0;
    glGenTextures(1, &tex);
    if (!tex)
    {
        eglDestroyImage(dpy, img);
        releaseBackend();
        return 0;
    }
    static PFNGLEGLIMAGETARGETTEXTURE2DOESPROC pTargetTex =
        (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");
    if (!pTargetTex)
    {
        glDeleteTextures(1, &tex);
        eglDestroyImage(dpy, img);
        releaseBackend();
        return 0;
    }
    glBindTexture(GL_TEXTURE_2D, tex);
    pTargetTex(GL_TEXTURE_2D, (GLeglImageOES)img);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    if (glGetError() != GL_NO_ERROR)
    {
        glDeleteTextures(1, &tex);
        eglDestroyImage(dpy, img);
        releaseBackend();
        return 0;
    }
    g_extFBOGLTex = tex;
    g_extFBOEGLImage = img;
    g_extFBOBackendTex = desc.texture;
    g_extFBOWidth = width;
    g_extFBOHeight = height;
    return tex;
}

// ---------------------------------------------------------------------------
// FBO → TJS Layer（后台线程异步读回）
// 主线程完成 Cubism 绘制后创建 fence + glFlush，共享 EGL 上下文的后台线程
// glClientWaitSync 后 glReadPixels 到 CPU 缓冲；下一帧绘制前主线程取回结果
// 写入 TJS Layer 并上传。这样 8MB 读回（本机约 11ms CPU 开销）与引擎的
// 合成/脚本逻辑并行，主线程不再被 glReadPixels 阻塞。
// 共享上下文创建失败或后台读回出错时自动退回同步 glReadPixels。
// ---------------------------------------------------------------------------
namespace {

struct ReadbackThreadState {
    std::thread thread;
    std::mutex mtx;
    std::condition_variable cv;

    bool initTried = false;
    bool workerInitDone = false;
    bool workerReady = false;
    bool workerFailed = false;
    bool stop = false;

    // 主线程 -> 后台线程的任务
    bool jobPending = false;
    GLuint jobTex = 0;
    int jobW = 0;
    int jobH = 0;
    GLsync jobFence = nullptr;

    // 后台线程 -> 主线程
    bool jobDone = false;
    bool jobOk = false;

    bool jobActive = false; // 已提交且主线程尚未消费
    GLsync pendingFence = nullptr;
    int pendingW = 0;
    int pendingH = 0;

    std::vector<uint8_t> buffer; // 后台线程写入，主线程在 jobDone 后读取

    EGLContext workerCtx = EGL_NO_CONTEXT;
};

ReadbackThreadState g_rb;

struct ReadbackWorkerGuard {
    ~ReadbackWorkerGuard()
    {
        if (g_rb.thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(g_rb.mtx);
                g_rb.stop = true;
            }
            g_rb.cv.notify_all();
            g_rb.thread.join();
        }
    }
};
ReadbackWorkerGuard g_rbGuard;

static void WorkerLoop()
{
    eglBindAPI(EGL_OPENGL_ES_API);
    const bool current =
        eglMakeCurrent(Live2DGL::GetEglDisplay(), EGL_NO_SURFACE, EGL_NO_SURFACE, g_rb.workerCtx);
    GLuint workerFbo = 0;
    if (current) glGenFramebuffers(1, &workerFbo);
    {
        std::lock_guard<std::mutex> lk(g_rb.mtx);
        g_rb.workerReady = current && workerFbo != 0;
        g_rb.workerFailed = !g_rb.workerReady;
        g_rb.workerInitDone = true;
    }
    g_rb.cv.notify_all();
    if (!g_rb.workerReady) {
        spdlog::warn("Live2D readback: worker context init failed (0x{})", (unsigned)eglGetError());
        return;
    }

    while (true) {
        GLuint tex = 0;
        int w = 0, h = 0;
        GLsync fence = nullptr;
        {
            std::unique_lock<std::mutex> lk(g_rb.mtx);
            g_rb.cv.wait(lk, [] { return g_rb.stop || g_rb.jobPending; });
            if (g_rb.stop) break;
            tex = g_rb.jobTex;
            w = g_rb.jobW;
            h = g_rb.jobH;
            fence = g_rb.jobFence;
            g_rb.jobPending = false;
        }
        bool ok = tex != 0 && w > 0 && h > 0 && workerFbo != 0;
        if (ok && fence) {
            const GLenum st = glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, 2000000000ull);
            if (st == GL_TIMEOUT_EXPIRED || st == GL_WAIT_FAILED) ok = false;
        }
        if (ok) {
            g_rb.buffer.resize(static_cast<size_t>(w) * h * 4);
            glBindFramebuffer(GL_FRAMEBUFFER, workerFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                   GL_TEXTURE_2D, tex, 0);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                ok = false;
            } else {
                glPixelStorei(GL_PACK_ALIGNMENT, 4);
                glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, g_rb.buffer.data());
                if (glGetError() != GL_NO_ERROR) ok = false;
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }
        {
            std::lock_guard<std::mutex> lk(g_rb.mtx);
            g_rb.jobOk = ok;
            g_rb.jobDone = true;
        }
        g_rb.cv.notify_all();
    }
    if (workerFbo) glDeleteFramebuffers(1, &workerFbo);
}

// 主线程调用（需插件 GL 上下文 current）：创建共享后台 EGL 上下文并启动线程。
static bool EnsureReadbackWorker()
{
    if (g_rb.initTried) return g_rb.workerReady && !g_rb.workerFailed;
    g_rb.initTried = true;
    if (Live2DGL::GetEglDisplay() == EGL_NO_DISPLAY ||
        Live2DGL::GetEglContext() == EGL_NO_CONTEXT ||
        !Live2DGL::GetEglConfig()) {
        g_rb.workerFailed = true;
        return false;
    }
    const EGLint attrs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    g_rb.workerCtx = eglCreateContext(Live2DGL::GetEglDisplay(), Live2DGL::GetEglConfig(),
                                      Live2DGL::GetEglContext(), attrs);
    if (g_rb.workerCtx == EGL_NO_CONTEXT) {
        spdlog::warn("Live2D readback: failed to create shared EGL context (0x{}), using sync readback",
                     (unsigned)eglGetError());
        g_rb.workerFailed = true;
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(g_rb.mtx);
        g_rb.thread = std::thread(WorkerLoop);
        g_rb.cv.wait(lk, [] { return g_rb.workerInitDone; });
    }
    if (!g_rb.workerReady) {
        g_rb.workerFailed = true;
        return false;
    }
    spdlog::info("Live2D readback: async shared-context worker started");
    return true;
}

static bool WritePixelsToLayerBuffer(tTJSNI_BaseLayer *layer, const uint8_t *srcBottomUp,
                                     int srcW, int srcH, int copyW, int copyH)
{
    uint8_t *dst = static_cast<uint8_t *>(layer->GetMainImagePixelBufferForWrite());
    if (!dst) return false;
    const tjs_int pitch = layer->GetMainImagePixelBufferPitch();
    // 引擎图层缓冲为 RGBA 字节序（0=R,1=G,2=B,3=A），与 glReadPixels(GL_RGBA) 一致，
    // 只需垂直翻转行序（GL 自下而上 → 图层自上而下）。
    for (int y = 0; y < copyH; ++y) {
        const uint8_t *srcRow = srcBottomUp + static_cast<size_t>(srcH - 1 - y) * srcW * 4;
        uint8_t *dstRow = dst + static_cast<size_t>(y) * pitch;
        std::memcpy(dstRow, srcRow, static_cast<size_t>(copyW) * 4);
    }
    layer->SetImageModified(true);
    return true;
}

static void UpdateLayerTexture(tTJSNI_BaseLayer *layer, int copyW, int copyH)
{
    tTVPRect rc(0, 0, copyW, copyH);
    // 引擎使用 GL 后端时，Layer 的纹理上传走引擎自己的 GL 上下文（可能是桌面 GL/GLX）；
    // 这里临时切回引擎上下文执行 Update，再切回插件的 EGL ES 上下文供后续绘制。
    const bool engineIsGL = Live2DGL::EngineIsGLBackend();
    if (engineIsGL)
        TVPPluginRestoreEngineGLContext();
    layer->Update(rc);
    if (engineIsGL)
        Live2DGL::MakeOwnContextCurrent();
}

static void Live2DMaterializeCb(void* opaque, tTJSNI_BaseLayer* layer)
{
    (void)opaque;
    if (!layer || !g_live2dLastFBO || g_live2dLastW <= 0 || g_live2dLastH <= 0)
        return;
    Live2DGL::Scope scope;
    if (!scope.ok())
        return;
    std::vector<uint8_t> rgba((size_t)g_live2dLastW * (size_t)g_live2dLastH * 4);
    GLint prevFbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prevFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, g_live2dLastFBO);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, g_live2dLastW, g_live2dLastH, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glBindFramebuffer(GL_FRAMEBUFFER, prevFbo);
    if (!WritePixelsToLayerBuffer(layer, rgba.data(), g_live2dLastW, g_live2dLastH,
                                  g_live2dLastW, g_live2dLastH))
        return;
    tTVPRect rc(0, 0, g_live2dLastW, g_live2dLastH);
    layer->Update(rc);
}

static bool Live2DTryPresentGPU(unsigned int fbo, unsigned int tex, int w, int h, void *layerObj)
{
    if (!layerObj || !g_extFBOBackendTex || g_extFBOGLTex != tex || g_extFBOWidth != w ||
        g_extFBOHeight != h)
        return false;
    auto *obj = static_cast<iTJSDispatch2 *>(layerObj);
    tTJSNI_BaseLayer *layer = nullptr;
    if (TJS_FAILED(obj->NativeInstanceSupport(TJS_NIS_GETINSTANCE, tTJSNC_Layer::ClassID,
                                              (iTJSNativeInstance **)&layer)) || !layer ||
        layer->IsShutdown())
        return false;
    tjs_int lw = (tjs_int)layer->GetImageWidth();
    tjs_int lh = (tjs_int)layer->GetImageHeight();
    if (lw == 0 || lh == 0)
    {
        layer->SetImageSize(w, h);
        lw = w;
        lh = h;
    }
    if (lw != w || lh != h)
        return false;
    bool syncQueued = false;
    {
        PFNEGLCREATESYNCKHRPROC pCreateSync =
            (PFNEGLCREATESYNCKHRPROC)eglGetProcAddress("eglCreateSyncKHR");
        PFNEGLDUPNATIVEFENCEFDANDROIDPROC pDupFd =
            (PFNEGLDUPNATIVEFENCEFDANDROIDPROC)eglGetProcAddress("eglDupNativeFenceFDANDROID");
        PFNEGLDESTROYSYNCKHRPROC pDestroySync =
            (PFNEGLDESTROYSYNCKHRPROC)eglGetProcAddress("eglDestroySyncKHR");
        if (pCreateSync && pDupFd && pDestroySync)
        {
            EGLDisplay dpy = Live2DGL::GetEglDisplay();
            EGLSyncKHR sync = pCreateSync(dpy, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
            if (sync != EGL_NO_SYNC_KHR)
            {
                int fenceFd = pDupFd(dpy, sync);
                pDestroySync(dpy, sync);
                if (fenceFd >= 0)
                {
                    krkrsdl3::iTVPRenderBackend* be = krkrsdl3::TVPGetRenderBackend();
                    if (be)
                    {
                        krkrsdl3::tTVPCompositorLock lock;
                        syncQueued = be->QueueExternalTextureSyncFd(fenceFd);
                    }
                    if (!syncQueued)
                        close(fenceFd);
                }
            }
        }
    }
    if (!syncQueued)
        glFinish();
    g_live2dLastFBO = fbo;
    g_live2dLastW = w;
    g_live2dLastH = h;
    // KAG 的 GLES 仿射层通常把 Live2D 写入隐藏的工作图层，再由其可见父层
    // 合成到屏幕；若父层尺寸与帧缓冲一致，直接让父层采样外部 GPU 纹理。
    tTJSNI_BaseLayer* bindLayer = layer->FindVisibleAliasLayer();
    if (!bindLayer)
        bindLayer = layer;
    g_live2dLayerSource.SetMaterialize(&Live2DMaterializeCb, nullptr);
    g_live2dLayerSource.Attach(bindLayer);
    g_live2dLayerSource.SetFlipY(true);
    g_live2dLayerSource.SetTexture(g_extFBOBackendTex, w, h);
    // 保持与原回读路径一致的图层刷新通知：不写 CPU 像素，但仍需触发
    // 图层的脏区域/重绘通知，驱动场景的 onPaint/drawAffine 与窗口刷新
    layer->SetImageModified(true);
    tTVPRect rc(0, 0, w, h);
    layer->Update(rc);
    return true;
}

} // namespace

void Live2DDestroyExternalFBOTexture()
{
    if (g_live2dLayerSource.GetLayer())
        g_live2dLayerSource.Materialize(g_live2dLayerSource.GetLayer());
    g_live2dLayerSource.Detach();
    g_live2dLastFBO = 0;
    g_live2dLastW = g_live2dLastH = 0;
    if (g_extFBOGLTex || g_extFBOEGLImage != EGL_NO_IMAGE_KHR)
    {
        Live2DGL::Scope scope;
        if (scope.ok())
        {
            if (g_extFBOGLTex)
                glDeleteTextures(1, &g_extFBOGLTex);
            if (g_extFBOEGLImage != EGL_NO_IMAGE_KHR)
                eglDestroyImage(Live2DGL::GetEglDisplay(), g_extFBOEGLImage);
        }
        g_extFBOGLTex = 0;
        g_extFBOEGLImage = EGL_NO_IMAGE_KHR;
    }
    if (g_extFBOBackendTex)
    {
        krkrsdl3::iTVPRenderBackend* backend = krkrsdl3::TVPGetRenderBackend();
        if (backend)
        {
            krkrsdl3::tTVPCompositorLock lk;
            backend->DestroyTexture(g_extFBOBackendTex);
        }
        g_extFBOBackendTex = nullptr;
    }
    g_extFBOWidth = g_extFBOHeight = 0;
}

void Live2DWaitExternalTextureIdle()
{
    if (!g_extFBOBackendTex)
        return;
    krkrsdl3::iTVPRenderBackend* backend = krkrsdl3::TVPGetRenderBackend();
    if (backend)
    {
        krkrsdl3::tTVPCompositorLock lock;
        backend->WaitExternalTextureIdle();
    }
}

// 主线程：非阻塞尝试取回上一帧后台读回结果并写入 TJS Layer。
// 返回 0=无任务，1=仍在读回（忙），2=成功写入图层，3=读回失败/无图层。
int Live2DTryPumpPreviousReadback(void *layerObj)
{
    if (!g_rb.jobActive) return 0;

    bool ok = false;
    GLsync fence = nullptr;
    int w = 0, h = 0;
    {
        std::lock_guard<std::mutex> lk(g_rb.mtx);
        if (!g_rb.jobDone && !g_rb.stop)
            return 1; // 后台读回仍未完成：调用方跳过本帧模型渲染，避免覆盖待读回纹理
        ok = g_rb.jobOk;
        fence = g_rb.pendingFence;
        g_rb.pendingFence = nullptr;
        w = g_rb.pendingW;
        h = g_rb.pendingH;
        g_rb.jobActive = false;
        g_rb.jobDone = false;
        g_rb.jobOk = false;
        if (!ok) g_rb.workerFailed = true;
    }
    if (fence) glDeleteSync(fence);
    if (!ok) return 3;
    if (!layerObj) return 2;

    auto *obj = static_cast<iTJSDispatch2 *>(layerObj);
    tTJSNI_BaseLayer *layer = nullptr;
    if (TJS_FAILED(obj->NativeInstanceSupport(TJS_NIS_GETINSTANCE,
                                              tTJSNC_Layer::ClassID,
                                              (iTJSNativeInstance **)&layer)) ||
        !layer || layer->IsShutdown()) {
        return 3;
    }
    if (layer->GetImageWidth() == 0 || layer->GetImageHeight() == 0)
        layer->SetImageSize(w, h);
    const int dstW = static_cast<int>(layer->GetImageWidth());
    const int dstH = static_cast<int>(layer->GetImageHeight());
    if (dstW <= 0 || dstH <= 0) return 3;
    const int copyW = std::min(w, dstW);
    const int copyH = std::min(h, dstH);

    if (!WritePixelsToLayerBuffer(layer, g_rb.buffer.data(), w, h, copyW, copyH))
        return 3;
    UpdateLayerTexture(layer, copyW, copyH);
    return 2;
}

// 主线程（阻塞版，供需要强制消费任务的安全路径调用）
bool Live2DPumpPreviousReadback(void *layerObj)
{
    if (!g_rb.jobActive) return false;
    {
        std::unique_lock<std::mutex> lk(g_rb.mtx);
        g_rb.cv.wait(lk, [] { return g_rb.jobDone || g_rb.stop; });
    }
    return Live2DTryPumpPreviousReadback(layerObj) == 2;
}

// 主线程：当前帧绘制完成后调用。异步路径只创建 fence 并交给后台线程，立即返回。
bool Live2DReadbackAfterDraw(unsigned int fbo, unsigned int tex, int w, int h, void *layerObj)
{
    if (!layerObj || w <= 0 || h <= 0) return false;

    // GPU 直通：FBO 使用后端导出的共享纹理时，直接绑定到图层 GPU 源，无需回读。
    if (Live2DTryPresentGPU(fbo, tex, w, h, layerObj))
        return true;
    // 不能直通（不支持的图层尺寸/后端）时解除旧的 GPU 绑定，走原有读回路径
    g_live2dLayerSource.Detach();

    if (EnsureReadbackWorker() && !g_rb.workerFailed) {
        if (g_rb.jobActive) {
            // 上一帧还没消费（正常不会发生）；先取回，避免覆盖纹理。
            Live2DPumpPreviousReadback(layerObj);
        }
        GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        {
            std::lock_guard<std::mutex> lk(g_rb.mtx);
            g_rb.jobTex = tex;
            g_rb.jobW = w;
            g_rb.jobH = h;
            g_rb.jobFence = fence;
            g_rb.pendingFence = fence;
            g_rb.pendingW = w;
            g_rb.pendingH = h;
            g_rb.jobPending = true;
            g_rb.jobDone = false;
            g_rb.jobActive = true;
        }
        g_rb.cv.notify_all();
        return true;
    }

    // ---- 同步回退路径 ----
    auto *obj = static_cast<iTJSDispatch2 *>(layerObj);
    tTJSNI_BaseLayer *layer = nullptr;
    if (TJS_FAILED(obj->NativeInstanceSupport(TJS_NIS_GETINSTANCE,
                                              tTJSNC_Layer::ClassID,
                                              (iTJSNativeInstance **)&layer)) ||
        !layer || layer->IsShutdown()) {
        return false;
    }
    if (layer->GetImageWidth() == 0 || layer->GetImageHeight() == 0)
        layer->SetImageSize(w, h);
    const int dstW = static_cast<int>(layer->GetImageWidth());
    const int dstH = static_cast<int>(layer->GetImageHeight());
    if (dstW <= 0 || dstH <= 0) return false;
    const int copyW = std::min(w, dstW);
    const int copyH = std::min(h, dstH);

    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
    GLint prevFbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prevFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(fbo));
    GLint prevPack = 4;
    glGetIntegerv(GL_PACK_ALIGNMENT, &prevPack);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glPixelStorei(GL_PACK_ALIGNMENT, prevPack);
    glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(prevFbo));
    if (!WritePixelsToLayerBuffer(layer, rgba.data(), w, h, copyW, copyH))
        return false;
    UpdateLayerTexture(layer, copyW, copyH);
    return true;
}

// 主线程：重建/销毁 FBO 或模型前调用，等待后台读回结束并丢弃结果，避免读取已删除纹理。
void Live2DFlushPendingReadback()
{
    if (!g_rb.jobActive) return;
    {
        std::unique_lock<std::mutex> lk(g_rb.mtx);
        g_rb.cv.wait(lk, [] { return g_rb.jobDone || g_rb.stop; });
        g_rb.jobActive = false;
        g_rb.jobDone = false;
        g_rb.jobOk = false;
    }
    if (g_rb.pendingFence) {
        if (eglGetCurrentContext() == Live2DGL::GetEglContext())
            glDeleteSync(g_rb.pendingFence);
        g_rb.pendingFence = nullptr;
    }
}

void Live2DShutdown()
{
    // 1) 停后台读回线程（避免它在主上下文销毁后还碰共享 EGL 上下文）
    {
        std::lock_guard<std::mutex> lk(g_rb.mtx);
        g_rb.stop = true;
    }
    g_rb.cv.notify_all();
    if (g_rb.thread.joinable())
        g_rb.thread.join();

    // 2) 丢弃 pending fence / 任务状态
    if (g_rb.pendingFence)
    {
        if (Live2DGL::Enter())
        {
            glDeleteSync(g_rb.pendingFence);
            Live2DGL::Leave();
        }
        g_rb.pendingFence = nullptr;
    }
    g_rb.jobActive = false;
    g_rb.jobPending = false;
    g_rb.jobDone = false;
    g_rb.jobFence = nullptr;
    g_rb.pendingFence = nullptr;

    // 3) 先销毁共享后台上下文，再销毁主上下文/display
    EGLDisplay dpy = Live2DGL::GetEglDisplay();
    if (dpy != EGL_NO_DISPLAY && g_rb.workerCtx != EGL_NO_CONTEXT)
    {
        eglBindAPI(EGL_OPENGL_ES_API);
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(dpy, g_rb.workerCtx);
        g_rb.workerCtx = EGL_NO_CONTEXT;
    }
    g_rb.workerReady = false;
    g_rb.workerInitDone = true;
    g_rb.initTried = true;
    g_rb.workerFailed = true;
    Live2DGL::Shutdown();
}

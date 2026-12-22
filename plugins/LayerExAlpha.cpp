// Compatibility implementation of the Windows-only layerExAlpha.dll plugin.
// Implements the pixel operations used by KAG effect systems (MaskRect,
// AlphaAdd/AlphaAdd2, AlphaColorRect, AlphaColorBlend/2 and approximations
// for the mask-image helpers).

#include <ncbind/ncbind.hpp>
#include "LayerExBase.hpp"
#include "tjsNativeLayer.h"
#include <algorithm>

#define NCB_MODULE_NAME TJS_N("layerExAlpha.dll")

namespace {

struct LayerBufferInfo {
    unsigned char* buffer;
    int pitch;
    int width;
    int height;
};

inline unsigned char clampByte(int v)
{
    return (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

bool getLayerBuffer(const tTJSVariant& layer, LayerBufferInfo& info)
{
    info.buffer = nullptr;
    info.pitch = 0;
    info.width = 0;
    info.height = 0;
    iTJSDispatch2* obj = layer.AsObjectNoAddRef();
    if (!obj)
        return false;
    tTJSNI_Layer* ni = nullptr;
    if (TJS_FAILED(obj->NativeInstanceSupport(TJS_NIS_GETINSTANCE, tTJSNC_Layer::ClassID,
                                              (iTJSNativeInstance**)&ni)) || !ni)
        return false;
    info.width = (int)ni->GetImageWidth();
    info.height = (int)ni->GetImageHeight();
    info.buffer = (unsigned char*)ni->GetMainImagePixelBuffer();
    info.pitch = ni->GetMainImagePixelBufferPitch();
    return info.buffer != nullptr;
}

} // namespace

class layerExAlpha : public layerExBase_GL
{
public:
    layerExAlpha(DispatchT obj) : layerExBase_GL(obj) {}

    // 原版 layerExBase_GL::reset() 只在软件渲染后端取得像素缓冲；
    // 这里直接通过 Layer 原生实例取得 CPU 侧 MainImage 指针，
    // 使得 Vulkan/GL 后端下这些像素操作同样生效
    // （GetMainImagePixelBufferForWrite 会递增纹理内容版本，GPU 合成器据此重传）。
    virtual void reset() override
    {
        _width = (GeometryT)_this->GetImageWidth();
        _height = (GeometryT)_this->GetImageHeight();
        _buffer = (BufferT)_this->GetMainImagePixelBufferForWrite();
        _pitch = (PitchT)_this->GetMainImagePixelBufferPitch();
        _clipLeft = (GeometryT)_this->GetClipLeft();
        _clipTop = (GeometryT)_this->GetClipTop();
        _clipWidth = (GeometryT)_this->GetClipWidth();
        _clipHeight = (GeometryT)_this->GetClipHeight();
    }

    // MaskRect(dstLeft, dstTop, maskLayer, maskLeft, maskTop, width, height, type)
    // type: 0=copy (change), 1=add, 2=sub, 3=mul
    void MaskRect(int dl, int dt, tTJSVariant maskLayer, int sl, int st, int w, int h, int type)
    {
        if (!_buffer || w <= 0 || h <= 0)
            return;
        LayerBufferInfo mask;
        if (!getLayerBuffer(maskLayer, mask))
            return;

        // destination bounds
        int dx0 = std::max(0, dl);
        int dy0 = std::max(0, dt);
        int dx1 = std::min((int)_width, dl + w);
        int dy1 = std::min((int)_height, dt + h);
        // mask bounds
        int mx0 = sl + (dx0 - dl);
        int my0 = st + (dy0 - dt);
        int mx1 = sl + (dx1 - dl);
        int my1 = st + (dy1 - dt);
        if (mx0 < 0) { dx0 += -mx0; mx0 = 0; }
        if (my0 < 0) { dy0 += -my0; my0 = 0; }
        if (mx1 > mask.width) { dx1 -= (mx1 - mask.width); mx1 = mask.width; }
        if (my1 > mask.height) { dy1 -= (my1 - mask.height); my1 = mask.height; }
        if (dx0 >= dx1 || dy0 >= dy1)
            return;

        for (int y = 0; y < dy1 - dy0; y++) {
            unsigned char* dst = _buffer + (dy0 + y) * _pitch + (dx0 * 4) + 3;
            const unsigned char* src = mask.buffer + (my0 + y) * mask.pitch + (mx0 * 4) + 3;
            for (int x = 0; x < dx1 - dx0; x++) {
                int d = *dst;
                int s = *src;
                int r;
                switch (type) {
                    case 0: r = s; break;
                    case 1: r = std::min(255, d + s); break;
                    case 2: r = std::max(0, d - s); break;
                    case 3: r = (d * s) / 255; break;
                    default: r = d; break;
                }
                *dst = (unsigned char)r;
                dst += 4;
                src += 4;
            }
        }
        redraw();
    }

    // ExMaskRect(dl, dt, maskLayer, sl, st, w, h, type) - same as MaskRect
    void ExMaskRect(int dl, int dt, tTJSVariant maskLayer, int sl, int st, int w, int h, int type)
    {
        MaskRect(dl, dt, maskLayer, sl, st, w, h, type);
    }
    void ExMaskRect2(int dl, int dt, tTJSVariant maskLayer, int sl, int st, int w, int h, int type)
    {
        MaskRect(dl, dt, maskLayer, sl, st, w, h, type);
    }

    // AlphaAdd(val, clear): add val to alpha channel; clear=true leaves fully transparent pixels untouched
    void AlphaAdd(int val, bool clear)
    {
        if (!_buffer)
            return;
        for (int y = 0; y < (int)_height; y++) {
            unsigned char* p = _buffer + y * _pitch + 3;
            for (int x = 0; x < (int)_width; x++, p += 4) {
                int a = *p;
                if (clear && a == 0)
                    continue;
                *p = clampByte(a + val);
            }
        }
        redraw();
    }

    // AlphaAdd2(val, level): add val; values below level become 0
    void AlphaAdd2(int val, int level)
    {
        if (!_buffer)
            return;
        for (int y = 0; y < (int)_height; y++) {
            unsigned char* p = _buffer + y * _pitch + 3;
            for (int x = 0; x < (int)_width; x++, p += 4) {
                int a = *p + val;
                if (a < 0)
                    a = 0;
                else if (a > 255)
                    a = 255;
                if (a < level)
                    a = 0;
                *p = (unsigned char)a;
            }
        }
        redraw();
    }

    // AlphaColorRect(r, g, b): force RGB to the given values (-1 keeps the channel)
    void AlphaColorRect(int r, int g, int b)
    {
        if (!_buffer)
            return;
        for (int y = 0; y < (int)_height; y++) {
            unsigned char* p = _buffer + y * _pitch;
            for (int x = 0; x < (int)_width; x++, p += 4) {
                if (b != -1) p[0] = (unsigned char)b;
                if (g != -1) p[1] = (unsigned char)g;
                if (r != -1) p[2] = (unsigned char)r;
            }
        }
        redraw();
    }

    // AlphaColorBlend(r, g, b):
    //   out = src * (alpha/255) + color * (1 - alpha/255)
    void AlphaColorBlend(int r, int g, int b)
    {
        if (!_buffer)
            return;
        const unsigned char cr = (unsigned char)r;
        const unsigned char cg = (unsigned char)g;
        const unsigned char cb = (unsigned char)b;
        for (int y = 0; y < (int)_height; y++) {
            unsigned char* p = _buffer + y * _pitch;
            for (int x = 0; x < (int)_width; x++, p += 4) {
                int a = p[3];
                p[0] = clampByte(p[0] * a / 255 + cb * (255 - a) / 255);
                p[1] = clampByte(p[1] * a / 255 + cg * (255 - a) / 255);
                p[2] = clampByte(p[2] * a / 255 + cr * (255 - a) / 255);
            }
        }
        redraw();
    }

    // AlphaColorBlend2(r, g, b, r2, g2, b2):
    //   out = color1 * (alpha/255) + color2 * (1 - alpha/255)
    void AlphaColorBlend2(int r, int g, int b, int r2, int g2, int b2)
    {
        if (!_buffer)
            return;
        for (int y = 0; y < (int)_height; y++) {
            unsigned char* p = _buffer + y * _pitch;
            for (int x = 0; x < (int)_width; x++, p += 4) {
                int a = p[3];
                p[0] = clampByte(b * a / 255 + b2 * (255 - a) / 255);
                p[1] = clampByte(g * a / 255 + g2 * (255 - a) / 255);
                p[2] = clampByte(r * a / 255 + r2 * (255 - a) / 255);
            }
        }
        redraw();
    }

    // BlackForAlpha: pixels with alpha 0 become opaque black, others become transparent? Keep as no-op fallback
    void BlackForAlpha() { if (_buffer) redraw(); }

    void AlphaDivide(int v)
    {
        if (!_buffer || v == 0)
            return;
        for (int y = 0; y < (int)_height; y++) {
            unsigned char* p = _buffer + y * _pitch + 3;
            for (int x = 0; x < (int)_width; x++, p += 4) {
                *p = clampByte(255 - ((255 - *p) * v) / 255);
            }
        }
        redraw();
    }

    // Mask-image/level helpers: apply the mask layer's alpha multiplicatively.
    void LevelMaskRect(tTJSVariant mask, int levelA)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void LevelMaskRect2(tTJSVariant mask, int levelA, int levelB)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }

    void MaskImageEffectRect(tTJSVariant at, tTJSVariant mask, int a, int b, int r, int g, int bl)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect(tTJSVariant at, tTJSVariant mask, int la, int lb, int r, int g, int bl)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect2(tTJSVariant at, tTJSVariant mask, int la, int r, int g, int bl)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect3(tTJSVariant at, tTJSVariant mask, int lb, int r, int g, int bl)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect4(tTJSVariant at, tTJSVariant mask, int lb, int r, int g, int bl, int extra)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect5(tTJSVariant at, tTJSVariant mask, int la, int r, int g, int bl)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect7(tTJSVariant target, tTJSVariant at, tTJSVariant mask, int la)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }
    void MaskImageRideRect8(tTJSVariant target, tTJSVariant at, tTJSVariant mask)
    {
        MaskRect(0, 0, mask, 0, 0, (int)_width, (int)_height, 3);
    }

    void AlphaBorderInnerRect(tTJSVariant at, int mask)
    {
        MaskRect(0, 0, at, 0, 0, (int)_width, (int)_height, 3);
    }
    void AlphaBorderImageCoverRect(tTJSVariant t2, tTJSVariant target, tTJSVariant at, int mask, int level)
    {
        MaskRect(0, 0, at, 0, 0, (int)_width, (int)_height, 3);
    }

    // AddMosaic(src, blockSize): pixelated copy (approximation of the plugin's mosaic)
    void AddMosaic(tTJSVariant src, int blockSize)
    {
        if (!_buffer || blockSize <= 1)
            return;
        for (int by = 0; by < (int)_height; by += blockSize) {
            int yEnd = std::min((int)_height, by + blockSize);
            for (int bx = 0; bx < (int)_width; bx += blockSize) {
                int xEnd = std::min((int)_width, bx + blockSize);
                unsigned char* p0 = _buffer + by * _pitch + bx * 4;
                unsigned char c0 = p0[0], c1 = p0[1], c2 = p0[2], c3 = p0[3];
                for (int y = by; y < yEnd; y++) {
                    unsigned char* p = _buffer + y * _pitch + bx * 4;
                    for (int x = bx; x < xEnd; x++, p += 4) {
                        p[0] = c0; p[1] = c1; p[2] = c2; p[3] = c3;
                    }
                }
            }
        }
        redraw();
    }

    // Fallbacks for rarely used helpers
    void ColorAlphaAdd(int r, int g, int b, int blur) {}
    void ColorVectorEffectAdd(int r, int g, int b, int r2, int g2, int b2, int blur) {}
    void ExtraColorVectorEffectAdd(int r, int g, int b, int r2, int g2, int b2, int blur) {}
    void WhiteToBlueBlurAdd(int blur) {}
    void LightForAlpha(tTJSVariant target) {}
    void LuminanceForAlpha(tTJSVariant target) {}
};

NCB_GET_INSTANCE_HOOK(layerExAlpha)
{
    NCB_INSTANCE_GETTER(objthis)
    {
        ClassT* obj = GetNativeInstance(objthis);
        if (!obj)
        {
            obj = new ClassT(objthis);
            SetNativeInstance(objthis, obj);
        }
        obj->reset();
        return obj;
    }
    ~NCB_GET_INSTANCE_HOOK_CLASS() {}
};

NCB_ATTACH_CLASS_WITH_HOOK(layerExAlpha, Layer)
{
    NCB_METHOD(MaskRect);
    NCB_METHOD(ExMaskRect);
    NCB_METHOD(ExMaskRect2);
    NCB_METHOD(AlphaAdd);
    NCB_METHOD(AlphaAdd2);
    NCB_METHOD(AlphaColorRect);
    NCB_METHOD(AlphaColorBlend);
    NCB_METHOD(AlphaColorBlend2);
    NCB_METHOD(BlackForAlpha);
    NCB_METHOD(AlphaDivide);
    NCB_METHOD(LevelMaskRect);
    NCB_METHOD(LevelMaskRect2);
    NCB_METHOD(MaskImageEffectRect);
    NCB_METHOD(MaskImageRideRect);
    NCB_METHOD(MaskImageRideRect2);
    NCB_METHOD(MaskImageRideRect3);
    NCB_METHOD(MaskImageRideRect4);
    NCB_METHOD(MaskImageRideRect5);
    NCB_METHOD(MaskImageRideRect7);
    NCB_METHOD(MaskImageRideRect8);
    NCB_METHOD(AlphaBorderInnerRect);
    NCB_METHOD(AlphaBorderImageCoverRect);
    NCB_METHOD(AddMosaic);
    NCB_METHOD(ColorAlphaAdd);
    NCB_METHOD(ColorVectorEffectAdd);
    NCB_METHOD(ExtraColorVectorEffectAdd);
    NCB_METHOD(WhiteToBlueBlurAdd);
    NCB_METHOD(LightForAlpha);
    NCB_METHOD(LuminanceForAlpha);
}

// Compatibility implementation of layeredwindow.dll.
// layeredwindow(HWND, buffer, pitch, width, height)
//   Windows: UpdateLayeredWindow with a 32bpp BGRA top-down buffer.
//   Here: upload the same buffer into the target TJS Window's compositor
//   sprite and make that window the active (displayed) window.

#include "ncbind/ncbind.hpp"
#include "tjsNativeWindow.h"
#include "TVPWindow.h"
#include <vector>
#include <cstring>

#define NCB_MODULE_NAME TJS_N("layeredwindow.dll")

static tjs_error layeredwindowFunc(tTJSVariant* result,
                                   tjs_int numparams,
                                   tTJSVariant** param,
                                   iTJSDispatch2* objthis)
{
    if (numparams < 5)
        return TJS_E_BADPARAMCOUNT;
    tjs_int64 hwnd = (tjs_int64)*param[0];
    tjs_int64 buffer = (tjs_int64)*param[1];
    int pitch = (int)*param[2];
    int width = (int)*param[3];
    int height = (int)*param[4];
    if (!hwnd || !buffer || pitch <= 0 || width <= 0 || height <= 0)
        return TJS_S_OK;
    // Window.HWND returns tTJSNI_Window* cast to an integer
    tTJSNI_Window* ni = (tTJSNI_Window*)(tjs_intptr_t)hwnd;
    if (!ni)
        return TJS_S_OK;
    TVPWindow* win = ni->GetWindow();
    if (!win)
        return TJS_S_OK;
    // Windows UpdateLayeredWindow 接收 bottom-up 的 DIB（游戏里先 flipUD 过）；
    // 我们的贴图上传需要 top-down，逐行反序复制。
    const unsigned char* src = (const unsigned char*)(tjs_intptr_t)buffer;
    std::vector<unsigned char> flipped((size_t)width * 4 * height);
    int rowBytes = width * 4;
    for (int y = 0; y < height; y++)
    {
        const unsigned char* srow = src + (size_t)y * pitch;
        unsigned char* drow = flipped.data() + (size_t)(height - 1 - y) * rowBytes;
        for (int x = 0; x < width; x++)
        {
            unsigned a = srow[3];
            if (a == 0)
            {
                drow[0] = drow[1] = drow[2] = drow[3] = 0;
            }
            else if (a == 255)
            {
                drow[0] = srow[0];
                drow[1] = srow[1];
                drow[2] = srow[2];
                drow[3] = 255;
            }
            else
            {
                // 图层像素为直通 alpha，窗口贴图按预乘 alpha 混合
                drow[0] = (unsigned char)((srow[0] * a + 127) / 255);
                drow[1] = (unsigned char)((srow[1] * a + 127) / 255);
                drow[2] = (unsigned char)((srow[2] * a + 127) / 255);
                drow[3] = (unsigned char)a;
            }
            srow += 4;
            drow += 4;
        }
    }
    win->UpdateLayeredPixels(flipped.data(), rowBytes, width, height);
    return TJS_S_OK;
}

NCB_REGISTER_FUNCTION(layeredwindow, layeredwindowFunc);

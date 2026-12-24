//---------------------------------------------------------------------------
/*
        TVP2 ( T Visual Presenter 2 )  A script authoring tool
        Copyright (C) 2000 W.Dee <dee@kikyou.info> and contributors

     See details of license at "license.txt"
*/
//---------------------------------------------------------------------------
// Text read/write stream
//---------------------------------------------------------------------------
#include "tjsCommHead.h"
#include "TextStream.h"

#include "tjsError.h"
#include "UtilStreams.h"
#include "TVPMsg.h"
#include "TVPDebug.h"

#include <zlib.h>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstring>

extern bool g_vnDiagEnabled;

/*
        Text stream is used by TJS's Array.save, Dictionary.saveStruct etc.
        to input/output text files.
*/

extern "C" int sjis_mbtowc(unsigned short* wc, const unsigned char* s);
extern "C" int gbk_mbtowc(unsigned short* wc, const unsigned char* s);

static int utf8_mbtowc(unsigned short* pwc, const unsigned char* s)
{
    unsigned char c = s[0];

    if (c < 0x80)
    {
        *pwc = c;
        return 1;
    }
    else if (c < 0xc2)
    {
        return -1;
    }
    else if (c < 0xe0)
    {
        if (!((s[1] ^ 0x80) < 0x40))
            return -1;
        *pwc = ((unsigned short)(c & 0x1f) << 6) | (unsigned short)(s[1] ^ 0x80);
        return 2;
    }
    else if (c < 0xf0)
    {
        if (!((s[1] ^ 0x80) < 0x40 && (s[2] ^ 0x80) < 0x40 && (c >= 0xe1 || s[1] >= 0xa0)))
            return -1;
        *pwc = ((unsigned short)(c & 0x0f) << 12) | ((unsigned short)(s[1] ^ 0x80) << 6) |
               (unsigned short)(s[2] ^ 0x80);
        return 3;
    }
    else
        return -1;
}

int (*mbtowc_for_text_stream)(unsigned short* wc, const unsigned char* s) = nullptr;

static size_t _TextStream_mbstowcs(int (*func_mbtowc)(unsigned short*, const unsigned char*),
                                   tjs_wchar* pwcs,
                                   const tjs_char* s,
                                   size_t n)
{
    if (!s)
        return -1;
    if (pwcs && n == 0)
        return 0;

    size_t count = 0;
    int cl;
    if (!pwcs)
    {
        while (*s)
        {
            unsigned short wc;
            cl = func_mbtowc(&wc, (const unsigned char*)s);
            if (cl <= 0)
                return -1;
            s += cl;
            ++count;
        }
    }
    else
    {
        while (*s && n > 0)
        {
            cl = func_mbtowc((unsigned short*)pwcs, (const unsigned char*)s);
            if (cl <= 0)
                return -1;
            n--;
            s += cl;
            pwcs++;
            ++count;
        }
    }
    return count;
}

// 宽容转换：遇到当前编码无法解码的孤立坏字节时，不再整篇失败，而是用替换字符
// U+FFFD 顶替并前进一个字节继续。out_errors 返回被替换的坏字节数量，供调用方在
// 多个候选编码里挑“最合身”（坏字节最少）的那个。永不返回 -1。
static const tjs_wchar TextStream_ReplacementChar = 0xFFFD;
static size_t _TextStream_mbstowcs_lenient(int (*func_mbtowc)(unsigned short*,
                                                              const unsigned char*),
                                           tjs_wchar* pwcs,
                                           const tjs_char* s,
                                           size_t n,
                                           size_t* out_errors)
{
    size_t count = 0;
    size_t errors = 0;
    int cl;
    if (!s)
    {
        if (out_errors)
            *out_errors = (size_t)-1;
        return (size_t)-1;
    }
    if (!pwcs)
    {
        while (*s)
        {
            unsigned short wc;
            cl = func_mbtowc(&wc, (const unsigned char*)s);
            if (cl <= 0)
            {
                ++errors;
                s += 1;
            }
            else
            {
                s += cl;
            }
            ++count;
        }
    }
    else
    {
        while (*s && n > 0)
        {
            cl = func_mbtowc((unsigned short*)pwcs, (const unsigned char*)s);
            if (cl <= 0)
            {
                *(unsigned short*)pwcs = TextStream_ReplacementChar;
                ++errors;
                s += 1;
            }
            else
            {
                s += cl;
            }
            n--;
            pwcs++;
            ++count;
        }
    }
    if (out_errors)
        *out_errors = errors;
    return count;
}

// 所有编码都无法整篇干净解码时，选一个坏字节最少的编码来做宽容解码。
// 选择过程只依赖输入串本身，因此“量长度”和“真正写入”两趟必然得到一致结果。
static int (*_TextStream_pick_lenient_encoding(const tjs_char* s))(unsigned short*,
                                                                   const unsigned char*)
{
    int (*candidates[3])(unsigned short*, const unsigned char*) = { utf8_mbtowc, sjis_mbtowc,
                                                                    gbk_mbtowc };
    int (*best)(unsigned short*, const unsigned char*) = gbk_mbtowc;
    size_t best_errors = (size_t)-1;
    for (int i = 0; i < 3; i++)
    {
        size_t errs = 0;
        _TextStream_mbstowcs_lenient(candidates[i], nullptr, s, 0, &errs);
        if (errs < best_errors)
        {
            best_errors = errs;
            best = candidates[i];
        }
    }
    return best;
}

size_t TextStream_mbstowcs(tjs_wchar* pwcs, const tjs_char* s, size_t n)
{
    if (mbtowc_for_text_stream)
    {
        // 脚本通过 Storages.setTextEncoding 指定编码时，始终服从脚本的明确设置。
        return _TextStream_mbstowcs(mbtowc_for_text_stream, pwcs, s, n);
    }

    // 无 BOM 文本不能把第一次探测结果缓存到全局。
    // 同一个游戏可能同时包含 Shift-JIS、UTF-8 和 UTF-16 脚本；如果前一个
    // 文件恰好只有 ASCII 或是日文，后续汉化脚本就会被错误地按同一编码读取。
    // UTF-8 优先可以正确处理汉化脚本，失败后再兼容原版日文和 GBK 脚本。
    size_t ret = _TextStream_mbstowcs(utf8_mbtowc, pwcs, s, n);
    if (ret != (size_t)-1)
        return ret;
    ret = _TextStream_mbstowcs(sjis_mbtowc, pwcs, s, n);
    if (ret != (size_t)-1)
        return ret;
    ret = _TextStream_mbstowcs(gbk_mbtowc, pwcs, s, n);
    if (ret != (size_t)-1)
        return ret;

    // 没有任何编码能整篇干净解码。手工汉化脚本常见这种情况：整篇是规整的 GBK，
    // 但夹着一两个残缺字节（例如 [w] 标签旁遗留了半个全角标点的首字节）。原来的
    // 做法是整篇判失败，最终抛出 “Cannot convert given narrow string to wide
    // string”，玩家看到的就是 jump 时报错卡死。这里改为选最合身的编码做宽容解码，
    // 只把那一两个坏字节替换掉，其余正文照常显示。
    int (*best)(unsigned short*, const unsigned char*) = _TextStream_pick_lenient_encoding(s);
    return _TextStream_mbstowcs_lenient(best, pwcs, s, n, nullptr);
}

static ttstr enc_utf8 = TJS_N("utf8"), enc_utf8_2 = TJS_N("utf-8"), enc_utf16 = TJS_N("utf16"),
             enc_utf16_2 = TJS_N("utf-16"), enc_gbk = TJS_N("gbk"), enc_jis = TJS_N("sjis"),
             enc_jis_2 = TJS_N("shiftjis"), enc_jis_3 = TJS_N("shift_jis"),
             enc_jis_4 = TJS_N("shift-jis");

static ttstr DefaultReadEncoding = TJS_N("UTF-8");
//---------------------------------------------------------------------------
// Interface to tTJSTextStream
//---------------------------------------------------------------------------
/*
        note: encryption of mode 0 or 1 ( simple crypt ) does never intend data pretection
                  security.
*/
class tTVPTextReadStream : public iTJSTextReadStream
{
    tTJSBinaryStream* Stream;
    bool DirectLoad;
    tjs_char* Buffer;
    size_t BufferLen;
    tjs_char* BufferPtr;
    tjs_int CryptMode;

public:
    tTVPTextReadStream(tTJSBinaryStream* _stream, const ttstr& modestr)
    {
        // following syntax of modestr is currently supported.
        // oN: read from binary offset N (in bytes)

#ifndef TVP_NO_CHECK_WIDE_CHAR_SIZE
        if (sizeof(tjs_wchar) != 2)
            TVPThrowExceptionMessage(TVPTheHostIsNotA16BitUnicodeSystem);
#endif

        Stream = NULL;
        Buffer = NULL;
        DirectLoad = false;
        CryptMode = -1;

        // check o mode
        Stream = _stream;

        tjs_uint64 ofs = 0;
        const tjs_char* o_ofs;
        o_ofs = TJS_strchr(modestr.c_str(), TJS_N('o'));
        if (o_ofs != NULL)
        {
            // seek to offset
            o_ofs++;
            tjs_char buf[256];
            int i;
            for (i = 0; i < 255; i++)
            {
                if (o_ofs[i] >= TJS_N('0') && o_ofs[i] <= TJS_N('9'))
                    buf[i] = o_ofs[i];
                else
                    break;
            }
            buf[i] = 0;
            ofs = ttstr(buf).AsInteger();
            Stream->SetPosition(ofs);
        }

        // check first of the file - whether the file is unicode
        try
        {
            tjs_uint8 mark[3] = {0, 0};
            Stream->Read(mark, 3);
            if (mark[0] == 0xff && mark[1] == 0xfe)
            {
                // unicode
                Stream->SetPosition(ofs + 2);
                DirectLoad = true;
            }
            else if (mark[0] == 0xfe && mark[1] == 0xfe)
            {
                // ciphered text or compressed
                tjs_uint8 mode = mark[2];
                if (mode != 0 && mode != 1 && mode != 2)
                    TVPThrowExceptionMessage(TVPUnsupportedCipherMode, "");
                // currently only mode0 and mode1, and compressed (mode2) are supported
                CryptMode = mode;
                DirectLoad = CryptMode != 2;

                Stream->Read(mark, 2); // original bom code comes here (is not compressed)
                if (mark[0] != 0xff || mark[1] != 0xfe)
                    TVPThrowExceptionMessage(TVPUnsupportedCipherMode, "");

                if (CryptMode == 2)
                {
                    // compressed text stream
                    tjs_uint64 compressed = Stream->ReadI64LE();
                    tjs_uint64 uncompressed = Stream->ReadI64LE();
                    if (compressed != (unsigned long)compressed ||
                        uncompressed != (unsigned long)uncompressed)
                        TVPThrowExceptionMessage(TVPUnsupportedCipherMode, "");
                    // too large stream
                    unsigned long destlen;
                    tjs_uint8* nbuf = new tjs_uint8[(unsigned long)compressed + 1];
                    tjs_uint8* unbuf = new tjs_uint8[(destlen = (unsigned long)uncompressed) + 1];
                    try
                    {
                        Stream->ReadBuffer(nbuf, (unsigned long)compressed);
                        int result = uncompress(/* uncompress from zlib */
                                                (unsigned char*)unbuf, &destlen,
                                                (unsigned char*)nbuf, (unsigned long)compressed);
                        if (result != Z_OK || destlen != (unsigned long)uncompressed)
                            TVPThrowExceptionMessage(TVPUnsupportedCipherMode, "");

                        // convert
                        BufferLen = TVPWideCharToUtf8String((tjs_wchar*)nbuf, NULL);
                        if (BufferLen == (size_t)-1)
                            TVPThrowExceptionMessage(TJSWideToNarrowConversionError);
                        Buffer = new tjs_char[BufferLen + 1];
                        TVPWideCharToUtf8String((tjs_wchar*)nbuf, Buffer);
                    }
                    catch (...)
                    {
                        delete[] nbuf;
                        delete[] unbuf;
                        throw;
                    }
                    delete[] nbuf;
                    delete[] unbuf;
                    Buffer[BufferLen] = 0;
                    BufferPtr = Buffer;
                }
            }
            else
            {
                // check UTF-8 BOM
                if (mark[0] == 0xef && mark[1] == 0xbb && mark[2] == 0xbf)
                {
                    // UTF-8 BOM
                    BufferLen = (tjs_uint)(Stream->GetSize() - 3) - ofs;
                    Buffer = new tjs_char[BufferLen + 1];
                    try
                    {
                        Stream->ReadBuffer(Buffer, BufferLen);
                    }
                    catch (...)
                    {
                        throw;
                    }
                    Buffer[BufferLen] = 0;
                    BufferPtr = Buffer;
                }
                else
                {
                    // ansi/mbcs
                    // read whole and hold it
                    Stream->SetPosition(ofs);
                    tjs_uint size = (tjs_uint)(Stream->GetSize()) - ofs;
                    tjs_uint8* nbuf = new tjs_uint8[size + 1];
                    tjs_wchar* interBuff = nullptr;
                    try
                    {
                        Stream->ReadBuffer(nbuf, size);
                        nbuf[size] = 0; // terminater
                        // 闲的慌啊？以后会优化的 TODO
                        // to utf-16
                        size_t interSize = TextStream_mbstowcs(NULL, (tjs_char*)nbuf, 0);
                        if (interSize == (size_t)-1)
                            TVPThrowExceptionMessage(TJSNarrowToWideConversionError);
                        interBuff = new tjs_wchar[interSize + 1];
                        TextStream_mbstowcs(interBuff, (tjs_char*)nbuf, interSize);
                        interBuff[interSize] = 0;
                        // to utf-8
                        BufferLen = TVPWideCharToUtf8String(interBuff, NULL);
                        if (BufferLen == (size_t)-1)
                            TVPThrowExceptionMessage(TJSWideToNarrowConversionError);
                        Buffer = new tjs_char[BufferLen + 1];
                        TVPWideCharToUtf8String(interBuff, Buffer);
                    }
                    catch (...)
                    {
                        delete[] nbuf;
                        if (interBuff)
                            delete[] interBuff;
                        throw;
                    }
                    delete[] nbuf;
                    if (interBuff)
                        delete[] interBuff;
                    Buffer[BufferLen] = 0;
                    BufferPtr = Buffer;
                }
            }
        }
        catch (...)
        {
            delete Stream;
            Stream = NULL;
            throw;
        }
    }
    tTVPTextReadStream(const ttstr& name, const ttstr& modestr)
    {
        // following syntax of modestr is currently supported.
        // oN: read from binary offset N (in bytes)

#ifndef TVP_NO_CHECK_WIDE_CHAR_SIZE
        if (sizeof(tjs_wchar) != 2)
            TVPThrowExceptionMessage(TVPTheHostIsNotA16BitUnicodeSystem);
#endif

        Stream = NULL;
        Buffer = NULL;
        DirectLoad = false;
        CryptMode = -1;

        // check o mode
        if (g_vnDiagEnabled)
        {
            std::fprintf(stdout, "[TEXTREAD] open %s mode=%s\n",
                         name.c_str() ? name.c_str() : "?",
                         modestr.c_str() ? modestr.c_str() : "?");
            std::fflush(stdout);
        }
        Stream = TVPCreateStream(name, TJS_BS_READ);

        tjs_uint64 ofs = 0;
        const tjs_char* o_ofs;
        o_ofs = TJS_strchr(modestr.c_str(), TJS_N('o'));
        if (o_ofs != NULL)
        {
            // seek to offset
            o_ofs++;
            tjs_char buf[256];
            int i;
            for (i = 0; i < 255; i++)
            {
                if (o_ofs[i] >= TJS_N('0') && o_ofs[i] <= TJS_N('9'))
                    buf[i] = o_ofs[i];
                else
                    break;
            }
            buf[i] = 0;
            ofs = ttstr(buf).AsInteger();
            Stream->SetPosition(ofs);
        }

        // check first of the file - whether the file is unicode
        try
        {
            tjs_uint8 mark[3] = {0, 0};
            Stream->Read(mark, 3);
            if (mark[0] == 0xff && mark[1] == 0xfe)
            {
                // unicode
                Stream->SetPosition(ofs + 2);
                DirectLoad = true;
            }
            else if (mark[0] == 0xfe && mark[1] == 0xfe)
            {
                // ciphered text or compressed
                tjs_uint8 mode = mark[2];
                if (mode != 0 && mode != 1 && mode != 2)
                    TVPThrowExceptionMessage(TVPUnsupportedCipherMode, name);
                // currently only mode0 and mode1, and compressed (mode2) are supported
                CryptMode = mode;
                DirectLoad = CryptMode != 2;

                Stream->Read(mark, 2); // original bom code comes here (is not compressed)
                if (mark[0] != 0xff || mark[1] != 0xfe)
                    TVPThrowExceptionMessage(TVPUnsupportedCipherMode, name);

                if (CryptMode == 2)
                {
                    // compressed text stream
                    tjs_uint64 compressed = Stream->ReadI64LE();
                    tjs_uint64 uncompressed = Stream->ReadI64LE();
                    if (g_vnDiagEnabled)
                    {
                        std::fprintf(stdout,
                                     "[TEXTREAD] z %s comp=%llu uncomp=%llu pos=%llu "
                                     "size=%llu\n",
                                     name.c_str(), (unsigned long long)compressed,
                                     (unsigned long long)uncompressed,
                                     (unsigned long long)Stream->GetPosition(),
                                     (unsigned long long)Stream->GetSize());
                        std::fflush(stdout);
                    }
                    if (compressed != (unsigned long)compressed ||
                        uncompressed != (unsigned long)uncompressed)
                        TVPThrowExceptionMessage(TVPUnsupportedCipherMode, "");
                    // too large stream
                    unsigned long destlen;
                    tjs_uint8* nbuf = new tjs_uint8[(unsigned long)compressed + 1];
                    tjs_uint16* unbuf =
                        new tjs_uint16[(destlen = (unsigned long)uncompressed) / 2 + 1];
                    try
                    {
                        Stream->ReadBuffer(nbuf, (unsigned long)compressed);
                        int result = uncompress(/* uncompress from zlib */
                                                (unsigned char*)unbuf, &destlen,
                                                (unsigned char*)nbuf, (unsigned long)compressed);
                        if (g_vnDiagEnabled)
                        {
                            std::fprintf(stdout, "[TEXTREAD] z %s result=%d destlen=%lu\n",
                                         name.c_str(), result, destlen);
                            std::fflush(stdout);
                        }
                        if (result != Z_OK || destlen != (unsigned long)uncompressed)
                            TVPThrowExceptionMessage(TVPUnsupportedCipherMode, "");
                        unbuf[destlen / 2] = 0;
                        // convert
                        BufferLen = TVPWideCharToUtf8String((tjs_wchar*)unbuf, NULL);
                        if (BufferLen == (size_t)-1)
                            TVPThrowExceptionMessage(TJSWideToNarrowConversionError);
                        Buffer = new tjs_char[BufferLen + 1];
                        TVPWideCharToUtf8String((tjs_wchar*)unbuf, Buffer);
                    }
                    catch (...)
                    {
                        delete[] nbuf;
                        delete[] unbuf;
                        throw;
                    }
                    delete[] nbuf;
                    delete[] unbuf;
                    Buffer[BufferLen] = 0;
                    BufferPtr = Buffer;
                }
            }
            else
            {
                // check UTF-8 BOM
                if (mark[0] == 0xef && mark[1] == 0xbb && mark[2] == 0xbf)
                {
                    // UTF-8 BOM
                    BufferLen = (tjs_uint)(Stream->GetSize() - 3) - ofs;
                    Buffer = new tjs_char[BufferLen + 1];
                    try
                    {
                        Stream->ReadBuffer(Buffer, BufferLen);
                    }
                    catch (...)
                    {
                        throw;
                    }
                    Buffer[BufferLen] = 0;
                    BufferPtr = Buffer;
                }
                else
                {
                    // ansi/mbcs
                    // read whole and hold it
                    Stream->SetPosition(ofs);
                    tjs_uint size = (tjs_uint)(Stream->GetSize()) - ofs;
                    tjs_uint8* nbuf = new tjs_uint8[size + 1];
                    tjs_wchar* interBuff = nullptr;
                    try
                    {
                        Stream->ReadBuffer(nbuf, size);
                        nbuf[size] = 0;
                        // terminater
                        // 闲的慌啊？以后会优化的 TODO
                        // to utf-16
                        size_t interSize = TextStream_mbstowcs(NULL, (tjs_char*)nbuf, 0);
                        if (interSize == (size_t)-1)
                            TVPThrowExceptionMessage(TJSNarrowToWideConversionError);
                        interBuff = new tjs_wchar[interSize + 1];
                        TextStream_mbstowcs(interBuff, (tjs_char*)nbuf, interSize);
                        interBuff[interSize] = 0;
                        // to utf-8
                        BufferLen = TVPWideCharToUtf8String(interBuff, NULL);
                        if (BufferLen == (size_t)-1)
                            TVPThrowExceptionMessage(TJSWideToNarrowConversionError);
                        Buffer = new tjs_char[BufferLen + 1];
                        TVPWideCharToUtf8String(interBuff, Buffer);
                    }
                    catch (...)
                    {
                        delete[] nbuf;
                        if (interBuff)
                            delete[] interBuff;
                        throw;
                    }
                    delete[] nbuf;
                    if (interBuff)
                        delete[] interBuff;
                    Buffer[BufferLen] = 0;
                    BufferPtr = Buffer;
                }
            }
        }
        catch (...)
        {
            delete Stream;
            Stream = NULL;
            throw;
        }
    }

    ~tTVPTextReadStream()
    {
        if (Stream)
            delete Stream;
        if (Buffer)
            delete[] Buffer;
    }

    tjs_uint Read(tTJSString& targ, tjs_uint size)
    {
        if (DirectLoad)
        {
            if (size == 0)
                size = static_cast<tjs_uint>(Stream->GetSize() - Stream->GetPosition());
            if (!size)
            {
                targ.Clear();
                return 0;
            }
            tjs_wchar* buf = new tjs_wchar[size * 2 + 1];
            tjs_uint read = Stream->Read(buf, size * 2); // 2 = BMP unicode size
            read /= 2;
#if TJS_HOST_IS_BIG_ENDIAN
            // re-order input
            for (tjs_uint i = 0; i < read; i++)
            {
                tjs_wchar ch = buf[i];
                buf[i] = ((ch >> 8) & 0xff) + ((ch & 0xff) << 8);
            }
#endif
            if (CryptMode == 0)
            {
                // simple crypt
                for (tjs_uint i = 0; i < read; i++)
                {
                    tjs_wchar ch = buf[i];
                    if (ch >= 0x20)
                        buf[i] = ch ^ (((ch & 0xfe) << 8) ^ 1);
                }
            }
            else if (CryptMode == 1)
            {
                // simple crypt
                for (tjs_uint i = 0; i < read; i++)
                {
                    tjs_wchar ch = buf[i];
                    ch = ((ch & 0xaaaaaaaa) >> 1) | ((ch & 0x55555555) << 1);
                    buf[i] = ch;
                }
            }
            buf[read] = 0;

            // convert
            BufferLen = TVPWideCharToUtf8String(buf, NULL);
            if (BufferLen == (size_t)-1)
                TVPThrowExceptionMessage(TJSWideToNarrowConversionError);
            tjs_char* bufS = targ.AllocBuffer(BufferLen);
            TVPWideCharToUtf8String(buf, bufS);
            bufS[BufferLen] = 0;
            delete[] buf;
            targ.FixLen();
            return read;
        }
        else
        {
            if (size == 0)
                size = (tjs_uint)BufferLen;
            if (size)
            {
                tjs_char* buf = targ.AllocBuffer(size);
                TJS_strncpy(buf, BufferPtr, size);
                buf[size] = 0;
                BufferPtr += size;
                BufferLen -= size;
                targ.FixLen();
            }
            else
            {
                targ.Clear();
            }
            return size;
        }
    }

    void Destruct() { delete this; }
};
//---------------------------------------------------------------------------
class tTVPTextWriteStream : public iTJSTextWriteStream
{
    // TODO: 32bit wchar_t support

    static const tjs_uint COMPRESSION_BUFFER_SIZE = 1024 * 1024;

    tTJSBinaryStream* Stream;
    tjs_int CryptMode;
    // -1 for no-crypt
    // 0: (unused)	(old buggy crypt mode)
    // 1: simple crypt
    // 2: complessed
    int CompressionLevel; // compression level of zlib

    z_stream_s* ZStream;
    tjs_uint CompressionSizePosition;
    tjs_char* CompressionBuffer;
    bool CompressionFailed;

    // 非压缩/非加密模式下，把零碎写入先攒在内存里再整块落盘。
    // Dictionary.saveStruct / Array.save 会按缩进、键名、"=>"、逗号、值成千上万次
    // 调用 WriteBuffer；Switch 上 SD 卡每次小写入都走一次系统调用，累积会冻结数秒。
    static const size_t WRITE_FLUSH_THRESHOLD = 512 * 1024;
    std::vector<tjs_uint8> PendingWrite;
    std::vector<tjs_wchar> WideScratch;
    std::vector<tjs_char> Utf8Scratch;

    // 耗时打点（仅写入耗时 >=30ms 时在析构打印 [TEXTWR]）
    ttstr ProfName;
    std::chrono::steady_clock::time_point ProfStart;
    double ProfOpenMs = 0, ProfBodyMs = 0, ProfConvMs = 0, ProfFlushMs = 0, ProfCloseMs = 0;
    size_t ProfBytes = 0;
    tjs_uint ProfWrites = 0, ProfFlushes = 0;

    static double ProfElapsedMs(const std::chrono::steady_clock::time_point& t)
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t)
            .count();
    }

    void FlushPendingWrite()
    {
        if (PendingWrite.empty())
            return;
        auto t0 = std::chrono::steady_clock::now();
        ProfFlushes++;
        try
        {
            Stream->WriteBuffer(PendingWrite.data(), (tjs_uint)PendingWrite.size());
        }
        catch (...)
        {
            PendingWrite.clear();
            ProfFlushMs += ProfElapsedMs(t0);
            throw;
        }
        ProfFlushMs += ProfElapsedMs(t0);
        PendingWrite.clear();
    }

public:
    tTVPTextWriteStream(const ttstr& name, const ttstr& modestr)
    {
        // modestr supports following modes:
        // dN: deflate(compress) at mode N ( currently not implemented )
        // cN: write in cipher at mode N ( currently n is ignored )
        // zN: write with compress at mode N ( N is compression level )
        // oN: write from binary offset N (in bytes)
        ProfName = name;
        ProfStart = std::chrono::steady_clock::now();
        Stream = NULL;
        CryptMode = -1;
        CompressionLevel = Z_DEFAULT_COMPRESSION;
        ZStream = NULL;
        CompressionSizePosition = 0;
        CompressionBuffer = NULL;
        CompressionFailed = false;

        // check c/z mode
        const tjs_char* p;
        if ((p = TJS_strchr(modestr.c_str(), TJS_N('c'))) != NULL)
        {
            CryptMode = 1; // simple crypt
            if (p[1] >= TJS_N('0') && p[1] <= TJS_N('9'))
                CryptMode = p[1] - TJS_N('0');
        }

        if ((p = TJS_strchr(modestr.c_str(), TJS_N('z'))) != NULL)
        {
            CryptMode = 2; // compressed (cannot be with 'c')
            if (p[1] >= TJS_N('0') && p[1] <= TJS_N('9'))
                CompressionLevel = p[1] - TJS_N('0');
        }

        if (CryptMode != -1 && CryptMode != 1 && CryptMode != 2)
            TVPThrowExceptionMessage(TVPUnsupportedModeString, TJS_N("unsupported cipher mode"));

        // check o mode
        const tjs_char* o_ofs;
        o_ofs = TJS_strchr(modestr.c_str(), TJS_N('o'));
        if (o_ofs != NULL)
        {
            // seek to offset
            o_ofs++;
            tjs_char buf[256];
            int i;
            for (i = 0; i < 255; i++)
            {
                if (o_ofs[i] >= TJS_N('0') && o_ofs[i] <= TJS_N('9'))
                    buf[i] = o_ofs[i];
                else
                    break;
            }
            buf[i] = 0;
            tjs_uint64 ofs = ttstr(buf).AsInteger();
            Stream = TVPCreateStream(name, TJS_BS_UPDATE);
            Stream->SetPosition(ofs);
        }
        else
        {
            Stream = TVPCreateStream(name, TJS_BS_WRITE);
        }

        if (CryptMode == 1 || CryptMode == 2)
        {
            // simple crypt or compressed
            tjs_uint8 crypt_mode_sig[4];
            crypt_mode_sig[0] = crypt_mode_sig[1] = 0xfe;
            crypt_mode_sig[2] = (tjs_uint8)CryptMode;
            crypt_mode_sig[3] = 0;
            Stream->WriteBuffer(crypt_mode_sig, 3);
        }

        // now output text stream will write unicode texts
        static tjs_uint8 bommark[4] = {0xff, 0xfe, 0x00, 0x00 /*dummy 2bytes*/};
        Stream->WriteBuffer(bommark, 2);
        if (g_vnDiagEnabled)
        {
            std::fprintf(stdout, "[TEXTWRITE] %s mode=%s crypt=%d pos=%llu\n",
                         name.c_str() ? name.c_str() : "?",
                         modestr.c_str() ? modestr.c_str() : "?",
                         CryptMode, (unsigned long long)Stream->GetPosition());
            std::fflush(stdout);
        }

        if (CryptMode == 2)
        {
            // allocate and initialize zlib straem
            ZStream = new z_stream_s();
            ZStream->zalloc = Z_NULL;
            ZStream->zfree = Z_NULL;
            ZStream->opaque = Z_NULL;
            if (deflateInit(ZStream, CompressionLevel) != Z_OK)
            {
                CompressionFailed = true;
                TVPThrowExceptionMessage(TVPCompressionFailed);
            }

            CompressionBuffer = new tjs_char[COMPRESSION_BUFFER_SIZE];

            ZStream->next_in = NULL;
            ZStream->avail_in = 0;
            ZStream->next_out = reinterpret_cast<Bytef*>(CompressionBuffer);
            ZStream->avail_out = COMPRESSION_BUFFER_SIZE;

            // Compression Size (write dummy)
            CompressionSizePosition = static_cast<tjs_uint>(Stream->GetPosition());
            WriteI64LE((tjs_uint64)0);
            WriteI64LE((tjs_uint64)0);
        }
        ProfOpenMs = ProfElapsedMs(ProfStart);
    }

    ~tTVPTextWriteStream()
    {
        if (CryptMode == 2)
        {

            if (!CompressionFailed)
            {
                try
                {
                    // close zlib stream
                    int result = 0;
                    do
                    {
                        result = deflate(ZStream, Z_FINISH);
                        if (result != Z_OK && result != Z_STREAM_END)
                        {
                            TVPThrowExceptionMessage(TVPCompressionFailed);
                        }
                        Stream->WriteBuffer(CompressionBuffer,
                                            COMPRESSION_BUFFER_SIZE - ZStream->avail_out);
                        ZStream->next_out = reinterpret_cast<Bytef*>(CompressionBuffer);
                        ZStream->avail_out = COMPRESSION_BUFFER_SIZE;
                    } while (result != Z_STREAM_END);

                    // rollback and write compression size.
                    Stream->SetPosition(CompressionSizePosition);
                    WriteI64LE((tjs_uint64)ZStream->total_out);
                    WriteI64LE((tjs_uint64)ZStream->total_in);
                }
                catch (...)
                {
                    // delete zlib compress stream
                    if (ZStream)
                    {
                        deflateEnd(ZStream);
                        delete ZStream;
                    }
                    delete[] CompressionBuffer;
                    delete Stream;
                    return;
                }
            }
            // delete zlib compress stream
            if (ZStream)
            {
                deflateEnd(ZStream);
                delete ZStream;
            }
            delete[] CompressionBuffer;
        }

        if (Stream)
        {
            try
            {
                FlushPendingWrite();
            }
            catch (...)
            {
            }
            auto tClose = std::chrono::steady_clock::now();
            delete Stream;
            ProfCloseMs = ProfElapsedMs(tClose);
        }
        double profTotal = ProfElapsedMs(ProfStart);
        if (g_vnDiagEnabled && profTotal >= 30.0)
        {
            std::fprintf(stdout,
                         "[TEXTWR] %s bytes=%zu writes=%u flushes=%u total=%.1f open=%.1f "
                         "conv=%.1f body=%.1f flush=%.1f close=%.1f\n",
                         ProfName.c_str() ? ProfName.c_str() : "?", ProfBytes, ProfWrites,
                         ProfFlushes, profTotal, ProfOpenMs, ProfConvMs, ProfBodyMs, ProfFlushMs,
                         ProfCloseMs);
            std::fflush(stdout);
        }
    }

    void WriteI64LE(tjs_uint64 v)
    {
        // write 64bit little endian value to the file.
        tjs_uint8 buf[8];
        buf[0] = (tjs_uint8)(v >> (0 * 8));
        buf[1] = (tjs_uint8)(v >> (1 * 8));
        buf[2] = (tjs_uint8)(v >> (2 * 8));
        buf[3] = (tjs_uint8)(v >> (3 * 8));
        buf[4] = (tjs_uint8)(v >> (4 * 8));
        buf[5] = (tjs_uint8)(v >> (5 * 8));
        buf[6] = (tjs_uint8)(v >> (6 * 8));
        buf[7] = (tjs_uint8)(v >> (7 * 8));

        Stream->WriteBuffer(buf, 8);
    }

    // 纯 ASCII 直接展开为 UTF-16LE 追加到内存缓冲（文件格式恒为小端）。
    void AppendAsciiAsUtf16(const tjs_char* s, size_t n)
    {
        auto t0 = std::chrono::steady_clock::now();
        size_t old = PendingWrite.size();
        PendingWrite.resize(old + n * 2);
        tjs_uint8* out = PendingWrite.data() + old;
        for (size_t i = 0; i < n; i++)
        {
            out[i * 2] = (tjs_uint8)s[i];
            out[i * 2 + 1] = 0;
        }
        ProfConvMs += ProfElapsedMs(t0);
        ProfBytes += n * 2;
        ProfWrites++;
        if (PendingWrite.size() >= WRITE_FLUSH_THRESHOLD)
            FlushPendingWrite();
    }

    void Write(const tjs_char* targ)
    {
        if (!targ || !*targ)
            return;
        const tjs_int slen = (tjs_int)TJS_strlen(targ);
        if (slen <= 0)
            return;
        WriteChars(targ, slen);
    }

    void Write(const tjs_char* chars, tjs_int len)
    {
        if (!chars || len <= 0)
            return;
        // 定长切片（可能不以下一个字符为 0 结尾）：纯 ASCII 且无压缩/加密时直接展开；
        // 其余情况复制一份到带终止符的暂存区，避免 UTF-8 转换越界读入切片后的内容。
        if (CryptMode == -1)
        {
            bool ascii = true;
            for (tjs_int i = 0; i < len; i++)
            {
                if ((tjs_uint8)chars[i] >= 0x80)
                {
                    ascii = false;
                    break;
                }
            }
            if (ascii)
            {
                AppendAsciiAsUtf16(chars, (size_t)len);
                return;
            }
        }
        if (Utf8Scratch.size() < (size_t)len + 1)
            Utf8Scratch.resize((size_t)len + 1);
        memcpy(Utf8Scratch.data(), chars, (size_t)len * sizeof(tjs_char));
        Utf8Scratch[len] = 0;
        WriteChars(Utf8Scratch.data(), len);
    }

    void Write(const ttstr& targ)
    {
        const tjs_char* s = targ.c_str();
        if (!s || !*s)
            return;
        const tjs_int slen = targ.GetLen();
        if (slen <= 0)
            return;
        WriteChars(s, slen);
    }

    void WriteChars(const tjs_char* s, tjs_int slen)
    {
        // 快速路径：saveStruct 单次要写十万余次零碎片段，绝大多数是缩进/键名/逗号
        // 等纯 ASCII。直接逐字节展开追加，省掉每次的 new/delete 与两趟 UTF-8 扫描。
        // 仅限无加密无压缩模式：CryptMode==2 必须把数据交给 zlib 压缩流，不能进 PendingWrite。
        if (CryptMode == -1)
        {
            bool ascii = true;
            for (tjs_int i = 0; i < slen; i++)
            {
                if ((tjs_uint8)s[i] >= 0x80)
                {
                    ascii = false;
                    break;
                }
            }
            if (ascii)
            {
                AppendAsciiAsUtf16(s, (size_t)slen);
                return;
            }
        }

        // 含非 ASCII：复用成员缓冲，一趟转换（UTF-16 码元数不会超过 UTF-8 字节数）。
        auto t0 = std::chrono::steady_clock::now();
        if (WideScratch.size() < (size_t)slen + 1)
            WideScratch.resize((size_t)slen + 1);
        tjs_int len = (tjs_int)TVPUtf8ToWideCharString(s, WideScratch.data());
        if (len <= 0)
            return;
        tjs_wchar* buf = WideScratch.data();

#if TJS_HOST_IS_BIG_ENDIAN
        if (CryptMode == 1)
        {
            // simple crypt
            for (tjs_int i = 0; i < len; i++)
            {
                tjs_char ch = buf[i];
                ch = ((ch & 0xaaaaaaaa) >> 1) | ((ch & 0x55555555) << 1);
                buf[i] = ch;
            }
        }

        // re-order to little endian unicode text
        for (tjs_int i = 0; i < len; i++)
        {
            tjs_wchar ch = buf[i];
            buf[i] = ((ch >> 8) & 0xff) + ((ch & 0xff) << 8);
        }
#else
        if (CryptMode == 1)
        {
            // simple crypt
            for (tjs_int i = 0; i < len; i++)
            {
                tjs_wchar ch = buf[i];
                ch = ((ch & 0xaaaaaaaa) >> 1) | ((ch & 0x55555555) << 1);
                buf[i] = ch;
            }
        }
#endif
        ProfConvMs += ProfElapsedMs(t0);
        WriteRawData(buf, (size_t)len * sizeof(tjs_wchar));
    }

    void WriteRawData(void* ptr, size_t size)
    {
        if (CryptMode == 2)
        {
            // compressed with zlib stream.
            ZStream->next_in = (Bytef*)ptr;
            ZStream->avail_in = (uInt)size;

            while (ZStream->avail_in > 0)
            {
                int result = deflate(ZStream, Z_NO_FLUSH);
                if (result != Z_OK)
                {
                    CompressionFailed = true;
                    TVPThrowExceptionMessage(TVPCompressionFailed);
                }
                if (ZStream->avail_out == 0)
                {
                    Stream->WriteBuffer(CompressionBuffer, COMPRESSION_BUFFER_SIZE);
                    ZStream->next_out = reinterpret_cast<Bytef*>(CompressionBuffer);
                    ZStream->avail_out = COMPRESSION_BUFFER_SIZE;
                }
            }
        }
        else
        {
            // 合并零碎写入，达阈值再整块写盘
            auto t0 = std::chrono::steady_clock::now();
            const tjs_uint8* p = (const tjs_uint8*)ptr;
            PendingWrite.insert(PendingWrite.end(), p, p + size);
            ProfBodyMs += ProfElapsedMs(t0);
            ProfBytes += size;
            ProfWrites++;
            if (PendingWrite.size() >= WRITE_FLUSH_THRESHOLD)
                FlushPendingWrite();
        }
    }

    void Destruct() { delete this; }
};

//---------------------------------------------------------------------------
iTJSTextReadStream* TVPCreateTextStreamForRead(tTJSBinaryStream* stream, const ttstr& modestr)
{
    return new tTVPTextReadStream(stream, modestr);
}
//---------------------------------------------------------------------------
iTJSTextReadStream* TVPCreateTextStreamForRead(const ttstr& name, const ttstr& modestr)
{
    return new tTVPTextReadStream(name, modestr);
}
//---------------------------------------------------------------------------
iTJSTextWriteStream* TVPCreateTextStreamForWrite(const ttstr& name, const ttstr& modestr)
{
    return new tTVPTextWriteStream(name, modestr);
}
//---------------------------------------------------------------------------
void TVPSetDefaultReadEncoding(const ttstr& encoding)
{
    DefaultReadEncoding = encoding;
    ttstr codestr = encoding;
    codestr.ToLowerCase();
    if (codestr == enc_gbk)
    {
        mbtowc_for_text_stream = gbk_mbtowc;
    }
    else if (codestr == enc_utf8 || codestr == enc_utf8_2)
    {
        mbtowc_for_text_stream = utf8_mbtowc;
    }
    else if (codestr == enc_jis || codestr == enc_jis_2 || codestr == enc_jis_3 ||
             codestr == enc_jis_4)
    {
        mbtowc_for_text_stream = sjis_mbtowc;
    }
    else
    {
        TVPThrowExceptionMessage(TVPUnsupportedEncoding, encoding);
    }
}
//---------------------------------------------------------------------------
const tjs_char* TVPGetDefaultReadEncoding()
{
    return DefaultReadEncoding.c_str();
}
//---------------------------------------------------------------------------

//---------------------------------------------------------------------------
/*
        TJS2 Script Engine
        Copyright (C) 2000 W.Dee <dee@kikyou.info> and contributors

        See details of license at "license.txt"
*/
//---------------------------------------------------------------------------
// utility functions
//---------------------------------------------------------------------------
#include "tjsCommHead.h"

#include <chrono>
#include "tjs.h"
#include "tjsUtils.h"

namespace TJS
{
double TJSProfExprMs = 0;
long long TJSProfExprCalls = 0;
struct TJSExprProfScope
{
    std::chrono::steady_clock::time_point t;
    TJSExprProfScope() : t(std::chrono::steady_clock::now()) { TJSProfExprCalls++; }
    ~TJSExprProfScope()
    {
        TJSProfExprMs +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t)
                .count();
    }
};
//---------------------------------------------------------------------------
iTJSDispatch2* TJSObjectTraceTarget;
//---------------------------------------------------------------------------
static void TJSTrimStringLength(tTJSString& str, tjs_int len)
{
    if (str.GetLen() > len)
    {
        tjs_char* p = str.Independ();
        p[len] = 0; // trim length
        if (len >= 3)
        {
            p[len - 1] = TJS_N('.');
            p[len - 2] = TJS_N('.');
            p[len - 3] = TJS_N('.');
        }
        str.FixLen();
    }
}
//---------------------------------------------------------------------------
const tjs_char* TJSVariantTypeToTypeString(tTJSVariantType type)
{
    switch (type)
    {
        case tvtVoid:
            return (const tjs_char*)TJS_N("void");
        case tvtInteger:
            return (const tjs_char*)TJS_N("int");
        case tvtReal:
            return (const tjs_char*)TJS_N("real");
        case tvtString:
            return (const tjs_char*)TJS_N("string");
        case tvtOctet:
            return (const tjs_char*)TJS_N("octet");
        case tvtObject:
            return (const tjs_char*)TJS_N("object");
    }
    return (const tjs_char*)TJS_N("unknown");
}
//---------------------------------------------------------------------------
tTJSString TJSVariantToReadableString(const tTJSVariant& val, tjs_int maxlen)
{
    // convert given variant to human-readable string
    // ( eg. "(string)\"this is a\\nstring\"" )

    tTJSVariantType type = val.Type();

    switch (type)
    {
        case tvtVoid:
        {
            tTJSString str(TJS_N("(void)"));
            TJSTrimStringLength(str, maxlen);
            return str;
        }
        case tvtInteger:
        {
            tTJSString str(TJS_N("(int)"));
            str += (tTJSString)val;
            TJSTrimStringLength(str, maxlen);
            return str;
        }
        case tvtReal:
        {
            tTJSString str(TJS_N("(real)"));
            str += (tTJSString)val;
            TJSTrimStringLength(str, maxlen);
            return str;
        }
        case tvtString:
        {
            tTJSString str(TJS_N("(string)\""));
            str += ttstr(val).EscapeC();
            str += TJS_N("\"");
            TJSTrimStringLength(str, maxlen);
            return str;
        }
        case tvtOctet:
        {
            // TODO: octet conversion
            tTJSString str(TJS_N("(octet)<% "));
            tTJSVariantString* s = TJSOctetToListString(val.AsOctetNoAddRef());
            try
            {
                str += s;
            }
            catch (...)
            {
                if (s)
                    s->Release();
                throw;
            }
            if (s)
                s->Release();
            str += TJS_N(" %>");
            TJSTrimStringLength(str, maxlen);
            return str;
        }
        case tvtObject:
        {
            tTJSString str(TJS_N("(object)"));
            try
            {
                str += ttstr(val);
            }
            catch (...)
            {
            }
            TJSTrimStringLength(str, maxlen);
            return str;
        }
    }
    return TJS_N("");
}
//---------------------------------------------------------------------------
// 将字符串按 EscapeC 的规则转义并分块直写到文本流：普通片段整段写，
// 只对需要转义的字符单独写，完全避免构造中间的 tTJSString。
void TJSWriteEscapedC(iTJSTextWriteStream& stream, const tjs_char* p)
{
    if (!p || !*p)
        return;
    const tjs_char* runStart = p;
    bool hexflag = false;
    while (*p)
    {
        const tjs_char ch = *p;
        const tjs_char* esc = NULL;
        switch (ch)
        {
            case 0x07: esc = TJS_N("\\a"); break;
            case 0x08: esc = TJS_N("\\b"); break;
            case 0x0c: esc = TJS_N("\\f"); break;
            case 0x0a: esc = TJS_N("\\n"); break;
            case 0x0d: esc = TJS_N("\\r"); break;
            case 0x09: esc = TJS_N("\\t"); break;
            case 0x0b: esc = TJS_N("\\v"); break;
            case TJS_N('\\'): esc = TJS_N("\\\\"); break;
            case TJS_N('\''): esc = TJS_N("\\'"); break;
            case TJS_N('"'): esc = TJS_N("\\\""); break;
            default: break;
        }
        if (esc)
        {
            if (p > runStart)
                stream.Write(runStart, (tjs_int)(p - runStart));
            stream.Write(esc, 2);
            p++;
            runStart = p;
            hexflag = false;
            continue;
        }
        int chLen = (int)utf8_char_len((const char*)p);
        if (chLen == 0)
        {
            if (p > runStart)
                stream.Write(runStart, (tjs_int)(p - runStart));
            p++;
            runStart = p;
            continue;
        }
        if (hexflag && chLen == 1 &&
            ((ch >= TJS_N('a') && ch <= TJS_N('f')) || (ch >= TJS_N('A') && ch <= TJS_N('F')) ||
             (ch >= TJS_N('0') && ch <= TJS_N('9'))))
        {
            if (p > runStart)
                stream.Write(runStart, (tjs_int)(p - runStart));
            tjs_char buf[20];
            TJS_snprintf(buf, 20, TJS_N("\\x%02x"), (int)ch);
            stream.Write(buf, (tjs_int)TJS_strlen(buf));
            p++;
            runStart = p;
            hexflag = true;
            continue;
        }
        if (chLen == 1 && ch < 0x20)
        {
            if (p > runStart)
                stream.Write(runStart, (tjs_int)(p - runStart));
            tjs_char buf[20];
            TJS_snprintf(buf, 20, TJS_N("\\x%02x"), (int)ch);
            stream.Write(buf, (tjs_int)TJS_strlen(buf));
            p++;
            runStart = p;
            hexflag = true;
            continue;
        }
        p += chLen;
        hexflag = false;
    }
    if (p > runStart)
        stream.Write(runStart, (tjs_int)(p - runStart));
}
//---------------------------------------------------------------------------
tTJSString TJSVariantToExpressionString(const tTJSVariant& val)
{
    TJSExprProfScope profScope;
    // convert given variant to string which can be interpret as an expression.
    // this function does not convert objects ( returns empty string )

    tTJSVariantType type = val.Type();

    switch (type)
    {
        case tvtVoid:
        {
            return TJS_N("void");
        }
        case tvtInteger:
        {
            return ttstr(val);
        }
        case tvtReal:
        {
            tTJSString str;
            tTJSVariantString* s = TJSRealToHexString(val.AsReal());
            try
            {
                str = s;
            }
            catch (...)
            {
                if (s)
                    s->Release();
                throw;
            }
            if (s)
                s->Release();
            return str + TJS_N(" /") TJS_N("* ") + ttstr(val) + TJS_N(" *") TJS_N("/");
        }
        case tvtString:
        {
            tTJSString str(TJS_N("\""));
            str += ttstr(val).EscapeC();
            str += TJS_N("\"");
            return str;
        }
        case tvtOctet:
        {
            tTJSString str(TJS_N("<% "));
            tTJSVariantString* s = TJSOctetToListString(val.AsOctetNoAddRef());
            try
            {
                str += s;
            }
            catch (...)
            {
                if (s)
                    s->Release();
                throw;
            }
            if (s)
                s->Release();
            str += TJS_N(" %>");
            return str;
        }
        case tvtObject:
        {
            return TJS_N("");
        }
    }
    return TJS_N("");
}
//---------------------------------------------------------------------------

//---------------------------------------------------------------------------
// TJSAlignedAlloc : aligned memory allocator
//---------------------------------------------------------------------------
// template classes to determine an integer type which have the same size as void *.
struct tTJSPointerSizeEnum
{
    enum tTJSPointerSize
    {
        size = sizeof(void*)
    };
};
template<tjs_int size>
struct tTJSPointerSizedIntegerBase
{
    typedef long type;
};
template<>
struct tTJSPointerSizedIntegerBase<8>
{
    typedef tjs_uint64 type;
};
template<>
struct tTJSPointerSizedIntegerBase<4>
{
    typedef tjs_uint32 type;
};
struct tTJSPointerSizedInteger : public tTJSPointerSizedIntegerBase<tTJSPointerSizeEnum::size>
{
};
//---------------------------------------------------------------------------
void* TJSAlignedAlloc(tjs_uint bytes, tjs_uint align_bits)
{
    // aligned memory allocation is to be used to gain performance on some processors.
    tjs_int align = 1 << align_bits;
    void* ptr = (void*)(new tjs_uint8[bytes + align + sizeof(void*)]);
    void* org_ptr = ptr;
    tTJSPointerSizedInteger::type* iptr = reinterpret_cast<tTJSPointerSizedInteger::type*>(&ptr);
    *iptr += align + sizeof(void*);
    *iptr &= ~(tTJSPointerSizedInteger::type)(align - 1);
    (reinterpret_cast<void**>(ptr))[-1] = org_ptr;
    return ptr;
}
//---------------------------------------------------------------------------
void TJSAlignedDealloc(void* ptr)
{
    delete[] (tjs_uint8*)((reinterpret_cast<void**>(ptr))[-1]);
}
//---------------------------------------------------------------------------

//---------------------------------------------------------------------------
// floating-point class checker
//---------------------------------------------------------------------------
tjs_uint32 TJSGetFPClass(tjs_real r)
{
    tjs_uint64* ui64 = (tjs_uint64*)&r;

    if (TJS_IEEE_D_IS_NaN(*ui64))
    {
        if (TJS_IEEE_D_SIGN_MASK & *ui64)
            return TJS_FC_CLASS_NAN | TJS_FC_SIGN_MASK;
        else
            return TJS_FC_CLASS_NAN;
    }
    if (TJS_IEEE_D_IS_INF(*ui64))
    {
        if (TJS_IEEE_D_SIGN_MASK & *ui64)
            return TJS_FC_CLASS_INF | TJS_FC_SIGN_MASK;
        else
            return TJS_FC_CLASS_INF;
    }
    if (TJS_IEEE_D_SIGN_MASK & *ui64)
        return TJS_FC_CLASS_NORMAL | TJS_FC_SIGN_MASK;
    else
        return TJS_FC_CLASS_NORMAL;
}
//---------------------------------------------------------------------------

} // namespace TJS

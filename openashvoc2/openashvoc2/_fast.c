/* _fast.c — OpenASHVoc2 热点循环的 C 实现（CPython 扩展，可选）。
 *
 *   merge(toks, tok_id, first_child, child_tok, child_node, phrases, max_n, max_ws)
 *       短语回并的贪心最长匹配（CSR 布局的整数 trie），与 segment.Segmenter.cut 里的 Python 循环逐 token 等价
 *   group_attach(toks, lat_bitmap, attach, attachable)
 *       非 CJK 字母串成词 + 前导空格贴词，与 segment._group_letters / attach_space 等价
 *   map_ids(units, enc, ucache, slow)
 *       单元 -> id，与 tokenizer.OpenASHVoc2._encode_py 等价；不在 enc 里的单元先查 ucache，
 *       再调用 Python 的 slow(unit, out)
 *   cold_lookup(h, s, hashes, hidx, off, tailb)
 *       冷区词典查找的二分 + 按字节核对（tokenizer._cold），哈希 h 仍由 Python 的 h64 算
 *   decode(ids, pieces, tailb, off, S, H, a, b, N)
 *       与 tokenizer.OpenASHVoc2.decode 等价的状态机，输出按 UTF-8 字节累积后一次解码
 *   ghead_table(pieces) / ghead_dp(text, table, H, max_piece, char_cost, rank_pen)
 *       ghead 产物（meta.encode = "ghead"）的整段文本全局 DP，与 tokenizer._encode_global 的纯 Python 版逐个决策相同；
 *       返回片 id，兜底字符用 -(i+1) 表示，由 Python 侧调用 _char
 *
 * 没有这个扩展时包会自动退回纯 Python（结果完全相同）。编译：scripts/build_fast.py。
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <float.h>

/* ------------------------------------------------------------------ 小工具 */

/* int32 / int64 两种元素宽度的偏移数组取第 k 项 */
#define OFF_AT(view, k) ((view).itemsize == 4 ? (Py_ssize_t)((const int32_t *)(view).buf)[k] \
                                              : (Py_ssize_t)((const int64_t *)(view).buf)[k])

/* str.isspace() 的等价实现：每个字符都是空白且长度 > 0。空白字符只落在几个很窄的区间里，
 * 先用首字符做一次快速排除，排除不了再调 str.isspace()，保证语义完全一致。
 * Python 的空白：ASCII " \t-\r \x1c-\x1f"，以及 U+0085 U+00A0 U+1680 U+2000-U+200A U+2028 U+2029 U+202F U+205F U+3000 */
static int
is_space_str(PyObject *s)
{
    Py_ssize_t n = PyUnicode_GET_LENGTH(s);
    if (n == 0)
        return 0;
    int kind = PyUnicode_KIND(s);
    const void *data = PyUnicode_DATA(s);
    Py_UCS4 c0 = PyUnicode_READ(kind, data, 0);
    if (!(c0 == 0x20 || (c0 >= 0x09 && c0 <= 0x0d) || (c0 >= 0x1c && c0 <= 0x1f) || c0 == 0x85 || c0 == 0xa0
          || c0 == 0x1680 || (c0 >= 0x2000 && c0 <= 0x200a) || c0 == 0x2028 || c0 == 0x2029 || c0 == 0x202f
          || c0 == 0x205f || c0 == 0x3000))
        return 0;
    PyObject *r = PyObject_CallMethod(s, "isspace", NULL);
    if (r == NULL)
        return -1;
    int res = PyObject_IsTrue(r);
    Py_DECREF(r);
    return res;
}

static int
get_buf(PyObject *obj, Py_buffer *view)
{
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) < 0)
        return -1;
    if (!PyBuffer_IsContiguous(view, 'C')) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_TypeError, "expected a contiguous buffer");
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ 1. 短语回并 */

static Py_ssize_t
child_find(const int32_t *first, const int32_t *ctok, const int32_t *cnode, int32_t node, int32_t ti)
{
    Py_ssize_t lo = first[node], hi = first[node + 1];
    while (lo < hi) {
        Py_ssize_t mid = (lo + hi) >> 1;
        int32_t v = ctok[mid];
        if (v < ti)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < (Py_ssize_t)first[node + 1] && ctok[lo] == ti)
        return cnode[lo];
    return -1;
}

static PyObject *
fast_merge(PyObject *self, PyObject *args)
{
    PyObject *toks, *tok_id, *o_first, *o_ctok, *o_cnode, *phrases;
    int max_n, max_ws;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOii", &toks, &tok_id, &o_first, &o_ctok, &o_cnode, &phrases, &max_n, &max_ws))
        return NULL;
    if (!PyList_Check(toks) || !PyDict_Check(tok_id) || !PyList_Check(phrases)) {
        PyErr_SetString(PyExc_TypeError, "merge(toks: list, tok_id: dict, first_child, child_tok, child_node: array, phrases: list, max_n, max_ws)");
        return NULL;
    }
    Py_buffer b_first, b_ctok, b_cnode;
    if (get_buf(o_first, &b_first) < 0)
        return NULL;
    if (get_buf(o_ctok, &b_ctok) < 0) {
        PyBuffer_Release(&b_first);
        return NULL;
    }
    if (get_buf(o_cnode, &b_cnode) < 0) {
        PyBuffer_Release(&b_first);
        PyBuffer_Release(&b_ctok);
        return NULL;
    }
    if (b_first.itemsize != 4 || b_ctok.itemsize != 4 || b_cnode.itemsize != 4) {
        PyBuffer_Release(&b_first);
        PyBuffer_Release(&b_ctok);
        PyBuffer_Release(&b_cnode);
        PyErr_SetString(PyExc_TypeError, "merge: arrays must be int32");
        return NULL;
    }
    const int32_t *first = (const int32_t *)b_first.buf;
    const int32_t *ctok = (const int32_t *)b_ctok.buf;
    const int32_t *cnode = (const int32_t *)b_cnode.buf;
    Py_ssize_t n = PyList_GET_SIZE(toks);
    int32_t *ids = (int32_t *)PyMem_Malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    PyObject *buf = PyList_New(n > 0 ? n : 1);  /* 先按上界分配，最后切出实际长度 */
    PyObject *out = NULL;
    if (ids == NULL || buf == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t i = 0; i < n; i++) {         /* token -> 整数 id（不认识 = -1） */
        PyObject *v = PyDict_GetItemWithError(tok_id, PyList_GET_ITEM(toks, i));
        if (v == NULL) {
            if (PyErr_Occurred())
                goto done;
            ids[i] = -1;
        }
        else
            ids[i] = (int32_t)(int)PyLong_AsLong(v);
    }
    Py_ssize_t k = 0, i = 0;
    while (i < n) {
        int32_t ti = ids[i];
        Py_ssize_t node = (ti < 0) ? -1 : child_find(first, ctok, cnode, 0, ti);
        if (node < 0) {
            PyList_SET_ITEM(buf, k++, Py_NewRef(PyList_GET_ITEM(toks, i)));
            i++;
            continue;
        }
        PyObject *best = PyList_GET_ITEM(phrases, node);
        Py_ssize_t best_len = 1;
        int has = (best != Py_None);
        if (first[node + 1] > first[node]) {       /* 还有子节点才继续往后看 */
            int sp = is_space_str(PyList_GET_ITEM(toks, i));
            if (sp < 0)
                goto done;
            Py_ssize_t lim = i + (sp ? max_ws : max_n);
            Py_ssize_t j = i + 1;
            while (j < n && j < lim) {
                int32_t tj = ids[j];
                if (tj < 0)
                    break;
                node = child_find(first, ctok, cnode, (int32_t)node, tj);
                if (node < 0)
                    break;
                PyObject *m = PyList_GET_ITEM(phrases, node);
                if (m != Py_None) {
                    best = m;
                    has = 1;
                    best_len = j - i + 1;
                }
                if (first[node + 1] <= first[node])
                    break;
                j++;
            }
        }
        if (has) {
            PyList_SET_ITEM(buf, k++, Py_NewRef(best));
            i += best_len;
        }
        else {
            PyList_SET_ITEM(buf, k++, Py_NewRef(PyList_GET_ITEM(toks, i)));
            i++;
        }
    }
    out = PyList_GetSlice(buf, 0, k);
done:
    PyBuffer_Release(&b_first);
    PyBuffer_Release(&b_ctok);
    PyBuffer_Release(&b_cnode);
    Py_XDECREF(buf);
    PyMem_Free(ids);
    return out;
}

/* ------------------------------------------------------------------ 2. 成词 + 贴空格 */

/* str.isascii() and str.isalnum()：对 ASCII 串就是"每个字符都是字母数字且非空" */
static int
is_ascii_alnum(PyObject *s)
{
    if (!PyUnicode_IS_ASCII(s))
        return 0;
    Py_ssize_t n = PyUnicode_GET_LENGTH(s);
    if (n == 0)
        return 0;
    const Py_UCS1 *p = (const Py_UCS1 *)PyUnicode_DATA(s);
    for (Py_ssize_t i = 0; i < n; i++) {
        Py_UCS1 c = p[i];
        if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')))
            return 0;
    }
    return 1;
}

static int
in_bitmap(PyObject *s, const unsigned char *bm, Py_ssize_t bm_bytes)
{
    if (PyUnicode_GET_LENGTH(s) != 1)
        return 0;
    Py_UCS4 o = PyUnicode_READ(PyUnicode_KIND(s), PyUnicode_DATA(s), 0);
    if (o >= (Py_UCS4)(bm_bytes * 8))
        return 0;
    return (bm[o >> 3] >> (o & 7)) & 1;
}

static PyObject *
fast_group_attach(PyObject *self, PyObject *args)
{
    PyObject *toks, *o_bm, *attachable;
    int attach;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOpO", &toks, &o_bm, &attach, &attachable))
        return NULL;
    if (!PyList_Check(toks) || !PyCallable_Check(attachable)) {
        PyErr_SetString(PyExc_TypeError, "group_attach(toks: list, lat_bitmap: bytes, attach: bool, attachable: callable)");
        return NULL;
    }
    Py_buffer b_bm;
    if (get_buf(o_bm, &b_bm) < 0)
        return NULL;
    const unsigned char *bm = (const unsigned char *)b_bm.buf;
    Py_ssize_t bm_bytes = b_bm.len;
    Py_ssize_t n = PyList_GET_SIZE(toks);
    PyObject *buf = PyList_New(n + 1);
    PyObject *parts = PyList_New(0);
    PyObject *empty = PyUnicode_FromStringAndSize("", 0);       /* ''.join 的分隔符 */
    PyObject *space = PyUnicode_FromStringAndSize(" ", 1);      /* PyUnicode_New 不填内容，不能用它造字符串 */
    PyObject *out = NULL;
    if (buf == NULL || parts == NULL || empty == NULL || space == NULL) {
        if (!PyErr_Occurred())
            PyErr_NoMemory();
        goto done;
    }
    Py_ssize_t k = 0, i = 0;
    /* --- 非 CJK 字母串成词（_group_letters） --- */
    while (i < n) {
        PyObject *t = PyList_GET_ITEM(toks, i);
        if (in_bitmap(t, bm, bm_bytes)) {
            PyList_SetSlice(parts, 0, PY_SSIZE_T_MAX, NULL);          /* parts.clear() */
            if (k > 0 && is_ascii_alnum(PyList_GET_ITEM(buf, k - 1))) {
                PyList_Append(parts, PyList_GET_ITEM(buf, k - 1));   /* 上一单元是 ASCII 字母数字串：并进来 */
                PyList_SetItem(buf, --k, Py_NewRef(Py_None));
            }
            PyList_Append(parts, t);
            Py_ssize_t j = i + 1;
            while (j < n) {
                PyObject *x = PyList_GET_ITEM(toks, j);
                if (in_bitmap(x, bm, bm_bytes) || is_ascii_alnum(x)) {
                    if (PyList_Append(parts, x) < 0)
                        goto done;
                    j++;
                }
                else
                    break;
            }
            PyObject *joined = PyUnicode_Join(empty, parts);
            if (joined == NULL)
                goto done;
            PyList_SET_ITEM(buf, k++, joined);
            i = j;
        }
        else {
            PyList_SET_ITEM(buf, k++, Py_NewRef(t));
            i++;
        }
    }
    /* --- 前导空格贴词（attach_space） --- */
    PyObject *res = buf;
    Py_ssize_t m = k;
    if (attach) {
        res = PyList_New(m + 1);
        if (res == NULL)
            goto done;
        Py_ssize_t r = 0, j = 0;
        while (j < m) {
            Py_ssize_t p = j;
            while (p < m && PyList_GET_ITEM(buf, p) != space
                   && !(PyUnicode_GET_LENGTH(PyList_GET_ITEM(buf, p)) == 1
                        && PyUnicode_READ(PyUnicode_KIND(PyList_GET_ITEM(buf, p)), PyUnicode_DATA(PyList_GET_ITEM(buf, p)), 0) == 0x20))
                p++;
            if (p >= m) {
                for (; j < m; j++)
                    PyList_SET_ITEM(res, r++, Py_NewRef(PyList_GET_ITEM(buf, j)));
                break;
            }
            for (; j < p; j++)
                PyList_SET_ITEM(res, r++, Py_NewRef(PyList_GET_ITEM(buf, j)));
            int ok = 0;
            if (p + 1 < m) {
                PyObject *obj = PyObject_CallOneArg(attachable, PyList_GET_ITEM(buf, p + 1));
                if (obj == NULL) {
                    Py_CLEAR(res);
                    goto done;
                }
                ok = PyObject_IsTrue(obj);
                Py_DECREF(obj);
                if (ok < 0) {
                    Py_CLEAR(res);
                    goto done;
                }
            }
            if (ok) {
                PyObject *parts2 = PyTuple_Pack(2, space, PyList_GET_ITEM(buf, p + 1));
                if (parts2 == NULL) {
                    Py_CLEAR(res);
                    goto done;
                }
                PyObject *joined = PyUnicode_Join(empty, parts2);
                Py_DECREF(parts2);
                if (joined == NULL) {
                    Py_CLEAR(res);
                    goto done;
                }
                PyList_SET_ITEM(res, r++, joined);
                j = p + 2;
            }
            else {
                PyList_SET_ITEM(res, r++, Py_NewRef(space));
                j = p + 1;
            }
        }
        if (res) {
            PyObject *exact = PyList_GetSlice(res, 0, r);
            Py_CLEAR(res);
            res = exact;
        }
    }
    else {
        res = PyList_GetSlice(buf, 0, m);
    }
    out = res;
    res = NULL;
done:
    PyBuffer_Release(&b_bm);
    Py_XDECREF(buf);
    Py_XDECREF(parts);
    Py_XDECREF(empty);
    Py_XDECREF(space);
    Py_XDECREF(res);
    return out;
}

/* ------------------------------------------------------------------ 3. 单元 -> id */

static int
append_all(PyObject *out, PyObject *seq)
{
    PyObject *fast = PySequence_Fast(seq, "expected a sequence");
    if (fast == NULL)
        return -1;
    Py_ssize_t m = PySequence_Fast_GET_SIZE(fast);
    PyObject **items = PySequence_Fast_ITEMS(fast);
    for (Py_ssize_t i = 0; i < m; i++) {
        if (PyList_Append(out, items[i]) < 0) {
            Py_DECREF(fast);
            return -1;
        }
    }
    Py_DECREF(fast);
    return 0;
}

static PyObject *
fast_map_ids(PyObject *self, PyObject *args)
{
    PyObject *units, *enc, *ucache, *slow;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOO", &units, &enc, &ucache, &slow))
        return NULL;
    if (!PyList_Check(units) || !PyDict_Check(enc) || !PyDict_Check(ucache) || !PyCallable_Check(slow)) {
        PyErr_SetString(PyExc_TypeError, "map_ids(units: list, enc: dict, ucache: dict, slow: callable)");
        return NULL;
    }
    Py_ssize_t n = PyList_GET_SIZE(units);
    PyObject *out = PyList_New(0);
    if (out == NULL)
        return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *u = PyList_GET_ITEM(units, i);
        PyObject *v = PyDict_GetItemWithError(enc, u);            /* 借用引用 */
        if (v == NULL) {
            if (PyErr_Occurred())
                goto fail;
            v = PyDict_GetItemWithError(ucache, u);
            if (v == NULL) {
                if (PyErr_Occurred())
                    goto fail;
                PyObject *r = PyObject_CallFunctionObjArgs(slow, u, out, NULL);
                if (r == NULL)
                    goto fail;
                Py_DECREF(r);
                continue;
            }
        }
        if (PyLong_CheckExact(v)) {
            if (PyList_Append(out, v) < 0)
                goto fail;
        }
        else if (PyTuple_CheckExact(v) || PyList_CheckExact(v)) {
            if (append_all(out, v) < 0)
                goto fail;
        }
        else {
            PyErr_SetString(PyExc_TypeError, "map_ids: values must be int, tuple or list");
            goto fail;
        }
    }
    return out;
fail:
    Py_DECREF(out);
    return NULL;
}

/* ------------------------------------------------------------------ 4. 冷区查找的二分 + 核对 */

static PyObject *
fast_cold_lookup(PyObject *self, PyObject *args)
{
    PyObject *o_h, *s, *o_hashes, *o_hidx, *o_off, *o_tailb;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOO", &o_h, &s, &o_hashes, &o_hidx, &o_off, &o_tailb))
        return NULL;
    unsigned long long h = (unsigned long long)PyLong_AsUnsignedLongLong(o_h);
    if (PyErr_Occurred())
        return NULL;
    Py_buffer b_h, b_i, b_o, b_t;
    if (get_buf(o_hashes, &b_h) < 0)
        return NULL;
    if (get_buf(o_hidx, &b_i) < 0) {
        PyBuffer_Release(&b_h);
        return NULL;
    }
    if (get_buf(o_off, &b_o) < 0) {
        PyBuffer_Release(&b_h);
        PyBuffer_Release(&b_i);
        return NULL;
    }
    if (get_buf(o_tailb, &b_t) < 0) {
        PyBuffer_Release(&b_h);
        PyBuffer_Release(&b_i);
        PyBuffer_Release(&b_o);
        return NULL;
    }
    long long idx = -1;
    if (b_h.itemsize == 8 && (b_i.itemsize == 4 || b_i.itemsize == 8) && (b_o.itemsize == 4 || b_o.itemsize == 8)) {
        const uint64_t *hs = (const uint64_t *)b_h.buf;
        Py_ssize_t lo = 0, hi = (Py_ssize_t)(b_h.len / 8);
        while (lo < hi) {                              /* bisect_left */
            Py_ssize_t mid = (lo + hi) >> 1;
            if (hs[mid] < h)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo < (Py_ssize_t)(b_h.len / 8) && hs[lo] == h) {
            Py_ssize_t i = (b_i.itemsize == 4) ? (Py_ssize_t)((const uint32_t *)b_i.buf)[lo]
                                               : (Py_ssize_t)((const uint64_t *)b_i.buf)[lo];
            Py_ssize_t n_off = (Py_ssize_t)(b_o.len / b_o.itemsize);
            if (i + 1 < n_off) {
                Py_ssize_t a = (b_o.itemsize == 4) ? (Py_ssize_t)((const int32_t *)b_o.buf)[i]
                                                   : (Py_ssize_t)((const int64_t *)b_o.buf)[i];
                Py_ssize_t b = (b_o.itemsize == 4) ? (Py_ssize_t)((const int32_t *)b_o.buf)[i + 1]
                                                   : (Py_ssize_t)((const int64_t *)b_o.buf)[i + 1];
                Py_ssize_t sz = 0;
                const char *u8 = PyUnicode_AsUTF8AndSize(s, &sz);   /* 借用引用 */
                if (u8 == NULL)
                    goto fail;                                     /* 异常已设置：返回 NULL */
                if (b > a && b <= (Py_ssize_t)b_t.len && b - a == sz && memcmp((const char *)b_t.buf + a, u8, (size_t)sz) == 0)
                    idx = (long long)i;
            }
        }
    }
    else {
        PyErr_SetString(PyExc_TypeError, "cold_lookup: hashes must be uint64, hidx/off int32 or int64");
        goto fail;
    }
    PyBuffer_Release(&b_h);
    PyBuffer_Release(&b_i);
    PyBuffer_Release(&b_o);
    PyBuffer_Release(&b_t);
    return PyLong_FromLongLong(idx);
fail:
    PyBuffer_Release(&b_h);
    PyBuffer_Release(&b_i);
    PyBuffer_Release(&b_o);
    PyBuffer_Release(&b_t);
    return NULL;
}

/* ------------------------------------------------------------------ 5. 解码 */

static int
ba_put(PyObject *ba, Py_ssize_t *len, const char *src, Py_ssize_t n)
{
    if (*len + n > PY_SSIZE_T_MAX / 2)
        return -1;
    if (PyByteArray_Resize(ba, *len + n) < 0)
        return -1;
    memcpy(PyByteArray_AsString(ba) + *len, src, (size_t)n);
    *len += n;
    return 0;
}

/* 与 tokenizer.OpenASHVoc2.decode 等价的状态机：输出按 UTF-8 字节累积，最后一次解码。
 * decode(ids, pieces, tailb, off, S, H, a, b, N)；非法 / 悬空的数位 id 静默跳过。 */
static PyObject *
fast_decode(PyObject *self, PyObject *args)
{
    PyObject *ids, *pieces, *o_tailb, *o_off;
    Py_ssize_t S, H, a, b, N;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOOnnnnn", &ids, &pieces, &o_tailb, &o_off, &S, &H, &a, &b, &N))
        return NULL;
    PyObject *seq = PySequence_Fast(ids, "decode: ids must be a sequence");
    if (seq == NULL)
        return NULL;
    Py_buffer b_t, b_o;
    if (get_buf(o_tailb, &b_t) < 0) {
        Py_DECREF(seq);
        return NULL;
    }
    if (get_buf(o_off, &b_o) < 0) {
        PyBuffer_Release(&b_t);
        Py_DECREF(seq);
        return NULL;
    }
    if (!(b_o.itemsize == 4 || b_o.itemsize == 8) || !PyList_Check(pieces)) {
        PyErr_SetString(PyExc_TypeError, "decode: off must be int32/int64 array, pieces a list");
        goto fail;
    }
    const char *tb = (const char *)b_t.buf;
    Py_ssize_t n_off = (Py_ssize_t)(b_o.len / b_o.itemsize);
    Py_ssize_t n_pieces = PyList_GET_SIZE(pieces);
    Py_ssize_t n1 = S + H, ts_b = n1, te_b = ts_b + a, rs_b = te_b + a, rc_b = rs_b + b, re_b = rc_b + b;
    Py_ssize_t a2 = a * a, b2 = b * b;
    PyObject *ba = PyByteArray_FromStringAndSize(NULL, 0);
    Py_ssize_t len = 0;
    if (ba == NULL)
        goto fail;
    int st = 0;                      /* 0 无 / 1 已有 ts / 2 已有 rs / 3 已有 rs,rc */
    Py_ssize_t x = 0, y = 0;
    Py_ssize_t m = PySequence_Fast_GET_SIZE(seq);
    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t n = 0; n < m; n++) {
        PyObject *obj = items[n];
        Py_ssize_t i;
        if (PyLong_CheckExact(obj))
            i = PyLong_AsLongLong(obj);
        else {
            PyObject *as_long = PyNumber_Long(obj);          /* int(i)：numpy 的整数标量等 */
            if (as_long == NULL)
                goto fail;
            i = PyLong_AsLongLong(as_long);
            Py_DECREF(as_long);
        }
        if (i == -1 && PyErr_Occurred())
            goto fail;
        if (i < n1) {
            if (i >= 0 && i < n_pieces) {
                PyObject *p = PyList_GET_ITEM(pieces, (Py_ssize_t)i);
                Py_ssize_t sz = 0;
                const char *u8 = PyUnicode_AsUTF8AndSize(p, &sz);
                if (u8 == NULL || ba_put(ba, &len, u8, sz) < 0)
                    goto fail;
            }
            st = 0;
            continue;
        }
        if (i < te_b) {
            x = i - ts_b;
            st = 1;
        }
        else if (i < rs_b) {
            if (st == 1 && x < a) {
                Py_ssize_t k = x * a + (i - te_b);
                if (k < N && k + 1 < n_off) {
                    Py_ssize_t p0 = OFF_AT(b_o, k), p1 = OFF_AT(b_o, k + 1);
                    if (p1 > p0 && p1 <= (Py_ssize_t)b_t.len && ba_put(ba, &len, tb + p0, p1 - p0) < 0)
                        goto fail;
                }
            }
            st = 0;
        }
        else if (i < rc_b) {
            x = i - rs_b;
            st = 2;
        }
        else if (i < re_b) {
            if (st == 2) {
                y = i - rc_b;
                st = 3;
            }
            else
                st = 0;
        }
        else {
            if (st == 3 && x < b && y < b) {
                Py_ssize_t k = a2 + x * b2 + y * b + (i - re_b);
                if (k < N && k + 1 < n_off) {
                    Py_ssize_t p0 = OFF_AT(b_o, k), p1 = OFF_AT(b_o, k + 1);
                    if (p1 > p0 && p1 <= (Py_ssize_t)b_t.len && ba_put(ba, &len, tb + p0, p1 - p0) < 0)
                        goto fail;
                }
            }
            st = 0;
        }
    }
    PyObject *out = PyUnicode_FromEncodedObject(ba, "utf-8", "strict");
    Py_DECREF(ba);
    PyBuffer_Release(&b_t);
    PyBuffer_Release(&b_o);
    Py_DECREF(seq);
    return out;
fail:
    Py_XDECREF(ba);
    PyBuffer_Release(&b_t);
    PyBuffer_Release(&b_o);
    Py_DECREF(seq);
    return NULL;
}

/* ------------------------------------------------------------------ 6. ghead 全局 DP */

/* ghead 产物的编码表（见 tokenizer._encode_global）：片 = 头部里 1..max_piece 字符的词条。
 *   片哈希表：开放寻址（线性探测），键是"码点序列的 FNV-1a 32 位哈希"，命中后按码点逐个核对，所以不会有碰撞误判；
 *   两张布隆位图：word（是片）/ pre（是某个片的真前缀），让内层循环在没有片的地方提前停下。
 * 全部只读，建好之后可以在多个线程里同时用。 */
typedef struct {
    int32_t nb, nb_mask;
    int np;
    uint32_t wmask, pmask;
    uint8_t *word, *pre;      /* 位图 */
    int32_t *slot;            /* nb 个槽：片序号或 -1 */
    uint32_t *h;              /* 每个片的哈希 */
    int32_t *pid;             /* 每个片的 id */
    int32_t *off;             /* np + 1 */
    Py_UCS4 *cps;             /* 所有片的码点串接 */
} GTable;

#define GT_FNV_OFFS 2166136261u
#define GT_FNV_PRIME 16777619u

static void
gt_free(PyObject *capsule)                    /* PyCapsule_Destructor：参数是 capsule 对象本身 */
{
    GTable *t = (GTable *)PyCapsule_GetPointer(capsule, "openashvoc2._fast.gtable");
    if (!t) {
        PyErr_Clear();
        return;
    }
    PyMem_Free(t->word);
    PyMem_Free(t->pre);
    PyMem_Free(t->slot);
    PyMem_Free(t->h);
    PyMem_Free(t->pid);
    PyMem_Free(t->off);
    PyMem_Free(t->cps);
    PyMem_Free(t);
}

static inline void
gt_set(uint8_t *bits, uint32_t idx)
{
    bits[idx >> 3] |= (uint8_t)(1u << (idx & 7));
}

static inline int
gt_test(const uint8_t *bits, uint32_t idx)
{
    return (bits[idx >> 3] >> (idx & 7)) & 1;
}

/* ghead_table(pieces) -> capsule。pieces: {片: id}。 */
static PyObject *
fast_ghead_table(PyObject *self, PyObject *args)
{
    PyObject *pieces;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &pieces))
        return NULL;
    if (!PyDict_Check(pieces)) {
        PyErr_SetString(PyExc_TypeError, "ghead_table(pieces: dict)");
        return NULL;
    }
    Py_ssize_t np = PyDict_GET_SIZE(pieces);
    GTable *t = (GTable *)PyMem_Calloc(1, sizeof(GTable));
    if (!t)
        return PyErr_NoMemory();
    int32_t nb = 1024;
    while (nb < 2 * (np + 1))
        nb <<= 1;
    t->nb = nb;
    t->nb_mask = nb - 1;
    t->np = (int32_t)np;
    t->wmask = (1u << 24) - 1;
    t->pmask = (1u << 23) - 1;
    t->word = (uint8_t *)PyMem_Calloc(1 << 21, 1);
    t->pre = (uint8_t *)PyMem_Calloc(1 << 20, 1);
    t->slot = (int32_t *)PyMem_Malloc((size_t)nb * sizeof(int32_t));
    t->h = (uint32_t *)PyMem_Malloc((size_t)(np + 1) * sizeof(uint32_t));
    t->pid = (int32_t *)PyMem_Malloc((size_t)(np + 1) * sizeof(int32_t));
    t->off = (int32_t *)PyMem_Malloc((size_t)(np + 2) * sizeof(int32_t));
    if (!t->word || !t->pre || !t->slot || !t->h || !t->pid || !t->off) {
        gt_free(t);
        return PyErr_NoMemory();
    }
    for (int32_t i = 0; i < nb; i++)
        t->slot[i] = -1;
    Py_ssize_t total = 0, pos = 0, idx = 0;
    PyObject *key, *val;
    t->off[0] = 0;
    while (PyDict_Next(pieces, &pos, &key, &val)) {   /* 第一遍：总码点数 */
        if (!PyUnicode_Check(key) || !PyLong_Check(val)) {
            gt_free(t);
            PyErr_SetString(PyExc_TypeError, "ghead_table: pieces must map str -> int");
            return NULL;
        }
        total += PyUnicode_GET_LENGTH(key);
    }
    t->cps = (Py_UCS4 *)PyMem_Malloc((size_t)(total + 1) * sizeof(Py_UCS4));
    if (!t->cps) {
        gt_free(t);
        return PyErr_NoMemory();
    }
    pos = 0;
    while (PyDict_Next(pieces, &pos, &key, &val)) {
        Py_ssize_t len = PyUnicode_GET_LENGTH(key);
        int kind = PyUnicode_KIND(key);
        const void *data = PyUnicode_DATA(key);
        int32_t base = t->off[idx];
        uint32_t h = GT_FNV_OFFS;
        for (Py_ssize_t k = 0; k < len; k++) {
            Py_UCS4 c = PyUnicode_READ(kind, data, k);
            t->cps[base + (int32_t)k] = c;
            h = (h ^ c) * GT_FNV_PRIME;
            if (k + 1 < len)
                gt_set(t->pre, h & t->pmask);      /* 真前缀 */
        }
        long id = PyLong_AsLong(val);
        if (id < 0 || id > INT32_MAX) {
            gt_free(t);
            PyErr_SetString(PyExc_ValueError, "ghead_table: piece id out of range");
            return NULL;
        }
        t->h[idx] = h;
        t->pid[idx] = (int32_t)id;
        gt_set(t->word, h & t->wmask);
        int32_t s = (int32_t)(h & (uint32_t)t->nb_mask);
        while (t->slot[s] >= 0)
            s = (s + 1) & t->nb_mask;
        t->slot[s] = (int32_t)idx;
        idx++;
        t->off[idx] = t->off[idx - 1] + (int32_t)len;
    }
    return PyCapsule_New(t, "openashvoc2._fast.gtable", gt_free);
}

static inline int32_t
gt_lookup(const GTable *t, const Py_UCS4 *s, int32_t len, uint32_t h)
{
    int32_t i = (int32_t)(h & (uint32_t)t->nb_mask);
    while (t->slot[i] >= 0) {
        int32_t p = t->slot[i];
        if (t->h[p] == h && t->off[p + 1] - t->off[p] == len) {
            const Py_UCS4 *q = t->cps + t->off[p];
            int32_t k = 0;
            while (k < len && q[k] == s[k])
                k++;
            if (k == len)
                return t->pid[p];
        }
        i = (i + 1) & t->nb_mask;
    }
    return -1;
}

/* ghead_dp(text, table, H, max_piece, char_cost, rank_pen) -> list[int]
 * 与 tokenizer._encode_global 的纯 Python 版逐个决策相同（同样的代价式、同样的遍历顺序、同样的小于号）：
 * 每个片 1 个 token，代价 1 + rank_pen * id / H；不在头部的字符走兜底，代价 char_cost。
 * 返回值里 >= 0 是片 id，-(i+1) 表示"下标 i 的字符走兜底"（由 Python 侧调用 _char）。 */
static PyObject *
fast_ghead_dp(PyObject *self, PyObject *args)
{
    PyObject *text, *cap;
    double char_cost, rank_pen;
    long H, max_piece;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOlldd", &text, &cap, &H, &max_piece, &char_cost, &rank_pen))
        return NULL;
    if (!PyUnicode_Check(text)) {
        PyErr_SetString(PyExc_TypeError, "ghead_dp(text: str, table, H, max_piece, char_cost, rank_pen)");
        return NULL;
    }
    GTable *t = (GTable *)PyCapsule_GetPointer(cap, "openashvoc2._fast.gtable");
    if (!t)
        return NULL;
    Py_ssize_t n = PyUnicode_GET_LENGTH(text);
    PyObject *out = PyList_New(0);
    if (!out)
        return NULL;
    if (n == 0)
        return out;
    int kind = PyUnicode_KIND(text);
    const void *data = PyUnicode_DATA(text);
    double Hd = (double)H, rpd = rank_pen, cc = char_cost, INF = (double)DBL_MAX;
    int32_t ni = (int32_t)n, mp = (int32_t)max_piece;
    Py_UCS4 *s = (Py_UCS4 *)PyMem_Malloc((size_t)n * sizeof(Py_UCS4));
    double *best = (double *)PyMem_Malloc((size_t)(n + 1) * sizeof(double));
    int32_t *back = (int32_t *)PyMem_Malloc((size_t)(n + 1) * sizeof(int32_t));
    int32_t *bid = (int32_t *)PyMem_Malloc((size_t)(n + 1) * sizeof(int32_t));
    if (!s || !best || !back || !bid) {
        PyMem_Free(s);
        PyMem_Free(best);
        PyMem_Free(back);
        PyMem_Free(bid);
        Py_DECREF(out);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++)
        s[i] = PyUnicode_READ(kind, data, i);
    int32_t *rev = (int32_t *)PyMem_Malloc((size_t)(ni > 0 ? ni : 1) * sizeof(int32_t));
    int32_t m = 0;
    if (!rev) {
        PyMem_Free(s);
        PyMem_Free(best);
        PyMem_Free(back);
        PyMem_Free(bid);
        Py_DECREF(out);
        return PyErr_NoMemory();
    }
    Py_BEGIN_ALLOW_THREADS
    for (int32_t j = 0; j <= ni; j++) {
        best[j] = INF;
        bid[j] = -1;
    }
    best[0] = 0.0;
    for (int32_t i = 0; i < ni; i++) {
        double bi = best[i];
        if (bi == INF)
            continue;
        uint32_t h1 = GT_FNV_OFFS;
        h1 = (h1 ^ s[i]) * GT_FNV_PRIME;
        int32_t one = (gt_test(t->word, h1 & t->wmask)) ? gt_lookup(t, s + i, 1, h1) : -1;
        int32_t end = (ni - i <= mp) ? ni : i + mp;
        uint32_t h = GT_FNV_OFFS;
        for (int32_t j = i + 1; j <= end; j++) {
            h = (h ^ s[j - 1]) * GT_FNV_PRIME;
            if (gt_test(t->word, h & t->wmask)) {
                int32_t k = gt_lookup(t, s + i, j - i, h);
                if (k >= 0) {
                    double c = bi + 1.0 + (rpd * (double)k) / Hd;
                    if (c < best[j]) {
                        best[j] = c;
                        back[j] = i;
                        bid[j] = k;
                    }
                }
            }
            if (!gt_test(t->pre, h & t->pmask))
                break;                          /* 没有任何片以 text[i:j] 为前缀：再长也不可能有片 */
        }
        if (one < 0) {                          /* 不在头部的字符才走兜底 */
            double c = bi + cc;
            if (c < best[i + 1]) {
                best[i + 1] = c;
                back[i + 1] = i;
                bid[i + 1] = -1;
            }
        }
    }
    /* 回溯：倒着写进临时数组（下标 0 是最后一个 token） */
    for (int32_t j = ni; j > 0; j = back[j]) {
        int32_t i = back[j];
        rev[m++] = (bid[j] >= 0) ? bid[j] : -(i + 1);
    }
    Py_END_ALLOW_THREADS
    int ok = 1;
    for (int32_t k = m - 1; k >= 0; k--) {
        PyObject *v = PyLong_FromLong(rev[k]);
        if (!v || PyList_Append(out, v) != 0) {
            Py_XDECREF(v);
            ok = 0;
            break;
        }
        Py_DECREF(v);
    }
    PyMem_Free(rev);
    PyMem_Free(s);
    PyMem_Free(best);
    PyMem_Free(back);
    PyMem_Free(bid);
    if (!ok) {
        Py_DECREF(out);
        return NULL;
    }
    return out;
}

static PyMethodDef fast_methods[] = {
    {"merge", fast_merge, METH_VARARGS,
     "merge(toks, tok_id, first_child, child_tok, child_node, phrases, max_n, max_ws) -> list of units"},
    {"group_attach", fast_group_attach, METH_VARARGS,
     "group_attach(toks, lat_bitmap, attach, attachable) -> list of tokens"},
    {"map_ids", fast_map_ids, METH_VARARGS, "map_ids(units, enc, ucache, slow) -> ids"},
    {"cold_lookup", fast_cold_lookup, METH_VARARGS, "cold_lookup(h, s, hashes, hidx, off, tailb) -> tail index or -1"},
    {"decode", fast_decode, METH_VARARGS, "decode(ids, pieces, tailb, off, S, H, a, b, N) -> str"},
    {"ghead_table", fast_ghead_table, METH_VARARGS, "ghead_table(pieces) -> capsule"},
    {"ghead_dp", fast_ghead_dp, METH_VARARGS,
     "ghead_dp(text, table, H, max_piece, char_cost, rank_pen) -> list[int]: piece ids, or -(i+1) for a fallback character"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fastmodule = {
    PyModuleDef_HEAD_INIT,
    "openashvoc2._fast",
    "C fast paths for OpenASHVoc2 (phrase merge, grouping, id mapping, cold lookup).",
    -1,
    fast_methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC
PyInit__fast(void)
{
    return PyModule_Create(&fastmodule);
}

#![allow(clippy::needless_range_loop)]
//! OpenASHVoc2 的 Rust 单趟编码器（Python 模块 `openashvoc2._rs`）。
//!
//! 一趟做完：jieba-rs 分词 → 非 CJK 字母串成词 → 前导空格贴词 → 短语回并（贪心最长匹配）→ 单元 → id，
//! 中间不创建任何 Python 对象（token / 短语都是输入文本的字节区间），热循环释放 GIL，多线程可以并行编码。
//! 每一步都照 `openashvoc2/segment.py` 与 `_fast.c` 的逻辑逐条件重写；jieba-rs 的版本与 rjieba 0.2.2 锁定相同，
//! 所以结果与 Python / C 路径逐 id 相同（tests/test_rs.py 在留出集与对抗输入上比对）。
//!
//! 不在头部 / 热区的单元（冷区词、子词拆分、按字符兜底）仍然交给 Python 的 `_slow(unit, ids)`，每个单元只算一次，
//! 结果缓存在这里。Python 侧的 isalnum / isspace 与 Rust 的 unicode 库判定并不完全一致（天城文的元音符号、U+001C–001F 等），
//! 所以判定表（成词字母 / isalnum / isspace / CJK 类文字）都由 Python 按当前解释器的 Unicode 版本生成位图后传进来。
//!
//! 单元表是开放寻址的哈希表：短键（≤ 12 字节）直接放在表项里，一次查找只碰「槽位数组」和「表项」两个缓存行。

use std::collections::HashMap;
use std::hash::Hasher;
use std::sync::Mutex;
use std::time::Instant;

use jieba_rs::Jieba;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use rustc_hash::{FxBuildHasher, FxHasher};

type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;

const MAX_N: usize = 4; // 普通短语最多 4 个 token（segment.MAX_N）
const MAX_WS: usize = 8; // 纯空白串短语最多 8 个 token（segment.MAX_WS）
const NONE: u32 = u32::MAX;
const N_CP: u32 = 0x110000;
const INLINE: usize = 12; // 不超过这么多字节的键直接存在表项里

#[inline]
fn bit(map: &[u8], cp: u32) -> bool {
    (map[(cp >> 3) as usize] >> (cp & 7)) & 1 != 0
}

/// 位图只覆盖到一定码点；超出范围的码点视为不在表里
#[inline]
fn bit_in(map: &[u8], cp: u32) -> bool {
    (cp as usize) < map.len() * 8 && bit(map, cp)
}

#[inline]
fn hash_bytes(key: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    h.write(key);
    h.finish()
}

/// 把一个缓存行提前拉进来（只是提示，不改语义）。非 x86_64 上是空操作。
#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}

/// 我们自己持有引用计数的小整数对象（0..vocab_size），输出 list 时不用每次新建 PyLong。
/// 只在持有 GIL 时读写；包一层是因为裸指针默认不是 Send / Sync。
struct OwnedInts(Vec<*mut pyo3::ffi::PyObject>);
unsafe impl Send for OwnedInts {}
unsafe impl Sync for OwnedInts {}

// ---------------------------------------------------------------------- 单元表
#[derive(Clone, Copy)]
struct Entry {
    hash: u64,
    koff: u32, // 长键在 arena 里的起点（短键不用）
    klen: u32, // 键的字节数
    tok: u32,  // 回并 token id，NONE = 不是回并集合里的 token
    voff: u32, // id 列表在 vals 里的起点
    vlen: u32, // id 列表长度；0 = 不是已知单元
    inline: [u8; INLINE],
}

impl Entry {
    #[inline]
    fn key<'a>(&'a self, arena: &'a [u8]) -> &'a [u8] {
        let n = self.klen as usize;
        if n <= INLINE {
            &self.inline[..n]
        } else {
            &arena[self.koff as usize..self.koff as usize + n]
        }
    }
}

struct Tab {
    entries: Vec<Entry>,
    arena: Vec<u8>,
    vals: Vec<u32>,
    slot: Vec<u32>, // 表项下标 + 1；0 = 空
    mask: u32,
}

struct TabBuilder {
    entries: Vec<Entry>,
    arena: Vec<u8>,
    vals: Vec<u32>,
    index: FxMap<Box<[u8]>, u32>,
}

impl TabBuilder {
    fn new() -> Self {
        TabBuilder {
            entries: Vec::new(),
            arena: Vec::new(),
            vals: Vec::new(),
            index: FxMap::default(),
        }
    }

    fn entry(&mut self, key: &[u8]) -> u32 {
        if let Some(&e) = self.index.get(key) {
            return e;
        }
        let e = self.entries.len() as u32;
        let mut inline = [0u8; INLINE];
        let koff = if key.len() <= INLINE {
            inline[..key.len()].copy_from_slice(key);
            0
        } else {
            let o = self.arena.len() as u32;
            self.arena.extend_from_slice(key);
            o
        };
        self.entries.push(Entry {
            hash: hash_bytes(key),
            koff,
            klen: key.len() as u32,
            tok: NONE,
            voff: 0,
            vlen: 0,
            inline,
        });
        self.index.insert(key.into(), e);
        e
    }

    fn set_val(&mut self, e: u32, ids: &[u32]) {
        self.entries[e as usize].voff = self.vals.len() as u32;
        self.entries[e as usize].vlen = ids.len() as u32;
        self.vals.extend_from_slice(ids);
    }

    fn finalize(self) -> Tab {
        let n = self.entries.len();
        let mut bits = 1usize;
        while (1usize << bits) < n.saturating_mul(2) + 2 {
            bits += 1;
        }
        let size = 1usize << bits;
        let mut slot = vec![0u32; size];
        for (e, en) in self.entries.iter().enumerate() {
            let mut i = en.hash as usize & (size - 1);
            while slot[i] != 0 {
                i = (i + 1) & (size - 1);
            }
            slot[i] = e as u32 + 1;
        }
        Tab {
            entries: self.entries,
            arena: self.arena,
            vals: self.vals,
            slot,
            mask: (size - 1) as u32,
        }
    }
}

impl Tab {
    /// 返回表项下标（键完全相同才命中）
    #[inline]
    fn find(&self, key: &[u8]) -> Option<usize> {
        self.probe(hash_bytes(key), key)
    }

    #[inline]
    fn slot_of(&self, hv: u64) -> usize {
        hv as usize & self.mask as usize
    }

    /// 同 find，但哈希已经算好
    #[inline]
    fn probe(&self, hv: u64, key: &[u8]) -> Option<usize> {
        let mut i = hv as usize & self.mask as usize;
        loop {
            let s = self.slot[i];
            if s == 0 {
                return None;
            }
            let e = (s - 1) as usize;
            let en = &self.entries[e];
            if en.hash == hv && en.key(&self.arena) == key {
                return Some(e);
            }
            i = (i + 1) & self.mask as usize;
        }
    }
}

// ------------------------------------------------------------------ 编码器
#[pyclass(module = "openashvoc2._rs")]
struct Encoder {
    jieba: Jieba,
    hmm: bool,
    attach: bool,
    lat: Vec<u8>,
    alnum: Vec<u8>,
    space: Vec<u8>,
    cjk: Vec<u8>,
    tab: Tab,
    first: Vec<i32>, // CSR：节点 node 的子节点在 ctok / cnode 的 [first[node], first[node+1])，按 token id 升序
    ctok: Vec<i32>,
    cnode: Vec<i32>,
    terminal: Vec<bool>, // 走到该节点时是否是一个完整短语
    miss: Mutex<FxMap<Box<[u8]>, Box<[u32]>>>, // 交给 Python _slow 算过的单元
    ints: OwnedInts,                              // 0..vocab_size 的 PyLong 对象
}

#[inline]
fn single_cp(t: &str) -> Option<char> {
    let mut it = t.chars();
    let c = it.next()?;
    if it.next().is_none() {
        Some(c)
    } else {
        None
    }
}

#[inline]
fn ascii_alnum(t: &str) -> bool {
    let b = t.as_bytes();
    !b.is_empty() && b.iter().all(|&c| c.is_ascii_alphanumeric())
}

impl Encoder {
    fn is_space(&self, t: &str) -> bool {
        !t.is_empty() && t.chars().all(|c| bit(&self.space, c as u32))
    }

    /// segment.attachable：词的首字符是字母/数字，且不是 CJK 类文字
    fn attachable(&self, t: &str) -> bool {
        let c = match t.chars().next() {
            Some(c) => c,
            None => return false,
        };
        if c.is_ascii_alphanumeric() {
            return true;
        }
        let o = c as u32;
        bit(&self.alnum, o) && o >= 0x80 && !bit(&self.cjk, o)
    }

    /// 在 CSR trie 里找节点 node 下 token id 为 ti 的子节点
    #[inline]
    fn child(&self, node: u32, ti: u32) -> Option<u32> {
        let lo = self.first[node as usize] as usize;
        let hi = self.first[node as usize + 1] as usize;
        match self.ctok[lo..hi].binary_search(&(ti as i32)) {
            Ok(k) => Some(self.cnode[lo + k] as u32),
            Err(_) => None,
        }
    }

    /// 把一个单元编码进 ids：已知单元直接展开；否则查未命中缓存；都没有就记进 pend（ids 里占一个 NONE 占位）
    #[inline]
    fn emit(&self, u: &str, ent: Option<usize>, ids: &mut Vec<u32>, pend: &mut Vec<(u32, Box<[u8]>)>) {
        if let Some(e) = ent {
            let en = &self.tab.entries[e];
            if en.vlen != 0 {
                let o = en.voff as usize;
                ids.extend_from_slice(&self.tab.vals[o..o + en.vlen as usize]);
                return;
            }
        }
        let cached = self.miss.lock().ok().and_then(|m| m.get(u.as_bytes()).cloned());
        match cached {
            Some(v) => ids.extend_from_slice(&v),
            None => {
                pend.push((ids.len() as u32, u.as_bytes().into()));
                ids.push(NONE);
            }
        }
    }

    /// 热路径（不持有 GIL）。返回 (ids, 未命中单元)：未命中处在 ids 里占一个 NONE 占位，记录它在 ids 里的位置和单元内容。
    fn encode_inner(&self, text: &str) -> (Vec<u32>, Vec<(u32, Box<[u8]>)>) {
        let toks = self.jieba.cut(text, self.hmm);
        let units = self.group(toks, text);
        self.map(units, text)
    }

    /// 用 Python 的 _slow 把未命中单元算出来，写进未命中缓存，拼成最终的 id 列表（持有 GIL）
    fn resolve(&self, py: Python<'_>, ids: Vec<u32>, pend: &[(u32, Box<[u8]>)], slow: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
        let mut out: Vec<u32> = Vec::with_capacity(ids.len() + pend.len() * 4);
        let (mut k, mut p) = (0usize, 0usize);
        while k < ids.len() {
            if p < pend.len() && pend[p].0 as usize == k {
                let s = match std::str::from_utf8(&pend[p].1) {
                    Ok(s) => s,
                    Err(e) => return Err(PyValueError::new_err(e.to_string())),
                };
                let tmp = PyList::empty(py);
                slow.call1((s, &tmp))?;
                let v: Vec<u32> = tmp.iter().map(|x| x.extract::<u32>()).collect::<PyResult<Vec<u32>>>()?;
                if let Ok(mut m) = self.miss.lock() {
                    if m.len() < 1_000_000 {
                        m.insert(pend[p].1.clone(), v.clone().into_boxed_slice());
                    }
                }
                out.extend_from_slice(&v);
                p += 1;
                k += 1;
            } else {
                out.push(ids[k]);
                k += 1;
            }
        }
        Ok(out)
    }

    /// ids → Python list（整数对象提前建好，这里只是存指针）
    fn to_list<'py>(&self, py: Python<'py>, ids: &[u32]) -> PyResult<Bound<'py, PyList>> {
        use pyo3::ffi;
        let ptr = unsafe { ffi::PyList_New(ids.len() as ffi::Py_ssize_t) };
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        for (k, &x) in ids.iter().enumerate() {
            let obj = match self.ints.0.get(x as usize) {
                Some(&o) => o,
                None => unsafe { ffi::PyLong_FromLong(x as std::os::raw::c_long) }, // 超出 vocab_size 的 id（不应出现）：现建
            };
            if obj.is_null() {
                unsafe { ffi::Py_DecRef(ptr) };
                return Err(PyErr::fetch(py));
            }
            unsafe {
                ffi::Py_IncRef(obj);
                if ffi::PyList_SetItem(ptr, k as ffi::Py_ssize_t, obj) != 0 { // 成功时偷走引用
                    ffi::Py_DecRef(ptr);
                    return Err(PyErr::fetch(py));
                }
            }
        }
        Ok(unsafe { Bound::from_owned_ptr(py, ptr).cast_into_unchecked::<PyList>() })
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // pyclass 的析构在 GIL 下进行；这里释放小整数对象的引用
        for &p in &self.ints.0 {
            if !p.is_null() {
                unsafe { pyo3::ffi::Py_DecRef(p) };
            }
        }
    }
}

#[pymethods]
impl Encoder {
    /// hmm：jieba 的 HMM 开关；attach：前导空格贴词；merges：短语回并集合（token 序列的列表）；
    /// enc：单元 → id 或 id 元组（头部 + 热区，即 OpenASHVoc2._enc）；vocab：id 上限（输出 list 用的小整数对象建到这么多）；
    /// lat：成词的"非 CJK 字母"位图；alnum / space / cjk：str.isalnum / str.isspace / segment._cjk_like 的位图。
    #[new]
    #[pyo3(signature = (hmm, attach, merges, enc, vocab, lat, alnum, space, cjk))]
    fn new(
        hmm: bool,
        attach: bool,
        merges: Vec<Vec<String>>,
        enc: &Bound<'_, PyDict>,
        vocab: usize,
        lat: &[u8],
        alnum: &[u8],
        space: &[u8],
        cjk: &[u8],
    ) -> PyResult<Self> {
        if alnum.len() < (N_CP >> 3) as usize || space.len() < (N_CP >> 3) as usize || cjk.len() < (N_CP >> 3) as usize {
            return Err(PyValueError::new_err("位图长度不对（alnum / space / cjk 各需要 0x110000 位）"));
        }
        let mut tb = TabBuilder::new();
        // ---- 回并集合 → CSR 整数 trie
        let mut children: Vec<FxMap<u32, u32>> = vec![FxMap::default()];
        let mut terminal: Vec<bool> = vec![false];
        let mut next_tok = 0u32;
        for seq in &merges {
            if seq.len() < 2 {
                continue;
            }
            let all_ws = seq.iter().all(|t| !t.is_empty() && t.chars().all(|c| bit(space, c as u32)));
            if seq.len() > MAX_N && !all_ws {
                return Err(PyValueError::new_err(format!("merge 超过 {} 个 token: {:?}", MAX_N, seq)));
            }
            let mut node = 0u32;
            for t in seq {
                let e = tb.entry(t.as_bytes());
                if tb.entries[e as usize].tok == NONE {
                    tb.entries[e as usize].tok = next_tok;
                    next_tok += 1;
                }
                let ti = tb.entries[e as usize].tok;
                node = match children[node as usize].get(&ti).copied() {
                    Some(x) => x,
                    None => {
                        let x = children.len() as u32;
                        children[node as usize].insert(ti, x);
                        children.push(FxMap::default());
                        terminal.push(false);
                        x
                    }
                };
            }
            terminal[node as usize] = true;
        }
        let nn = children.len();
        let mut first = vec![0i32; nn + 1];
        let mut ctok = Vec::<i32>::with_capacity(nn * 2);
        let mut cnode = Vec::<i32>::with_capacity(nn * 2);
        let mut items: Vec<(u32, u32)> = Vec::new();
        for node in 0..nn {
            first[node] = ctok.len() as i32;
            items.clear();
            items.extend(children[node].iter().map(|(&k, &v)| (k, v)));
            items.sort_unstable();
            for &(k, v) in &items {
                ctok.push(k as i32);
                cnode.push(v as i32);
            }
        }
        first[nn] = ctok.len() as i32;
        drop(children);
        // ---- 单元 → id
        let mut buf: Vec<u32> = Vec::with_capacity(8);
        for (k, v) in enc.iter() {
            let key = k.cast::<PyString>()?.to_cow()?;
            buf.clear();
            if let Ok(x) = v.cast::<PyInt>() {
                buf.push(x.extract::<i64>()? as u32);
            } else {
                for item in v.cast::<PyTuple>()?.iter() {
                    buf.push(item.extract::<i64>()? as u32);
                }
            }
            let e = tb.entry(key.as_bytes());
            tb.set_val(e, &buf);
        }
        // ---- 小整数对象
        let py = enc.py();
        let mut ints = Vec::with_capacity(vocab);
        for x in 0..vocab {
            let p = unsafe { pyo3::ffi::PyLong_FromLong(x as std::os::raw::c_long) };
            if p.is_null() {
                return Err(PyErr::fetch(py));
            }
            ints.push(p);
        }
        Ok(Encoder {
            jieba: Jieba::new(),
            hmm,
            attach,
            lat: lat.to_vec(),
            alnum: alnum.to_vec(),
            space: space.to_vec(),
            cjk: cjk.to_vec(),
            tab: tb.finalize(),
            first,
            ctok,
            cnode,
            terminal,
            miss: Mutex::new(FxMap::default()),
            ints: OwnedInts(ints),
        })
    }

    /// 文本 → token id 列表（与 OpenASHVoc2.encode 的其它路径逐 id 相同）。slow：Python 侧的 `_slow(unit, ids)`，
    /// 只在单元不在头部 / 热区时被调用（每个单元一次）。文本里有孤立代理字符时抛 UnicodeEncodeError，由 Python 侧走回退路径。
    fn encode<'py>(&self, py: Python<'py>, text: &str, slow: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
        let (ids, pend) = py.detach(move || self.encode_inner(text));
        let ids = if pend.is_empty() { ids } else { self.resolve(py, ids, &pend, slow)? };
        self.to_list(py, &ids)
    }

    /// 同 encode，但 id 以小端 uint32 打包成 bytes（np.frombuffer(x, np.uint32) 直接可用）。落盘流水线用。
    fn encode_u32<'py>(&self, py: Python<'py>, text: &str, slow: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        let (ids, pend) = py.detach(move || self.encode_inner(text));
        let ids = if pend.is_empty() { ids } else { self.resolve(py, ids, &pend, slow)? };
        let bytes: Vec<u8> = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) }.to_vec();
        Ok(PyBytes::new(py, &bytes))
    }

    /// 诊断：各阶段耗时（秒）：(分词, 成词 + 贴空格, 回并 + 映射, 输出 list)
    fn bench_phases<'py>(&self, py: Python<'py>, text: &str, slow: &Bound<'py, PyAny>) -> PyResult<(f64, f64, f64, f64)> {
        let t0 = Instant::now();
        let toks = py.detach(move || self.jieba.cut(text, self.hmm));
        let t1 = Instant::now();
        let units = py.detach(move || self.group(toks, text));
        let t2 = Instant::now();
        let (ids, pend) = py.detach(move || self.map(units, text));
        let t3 = Instant::now();
        let ids = if pend.is_empty() { ids } else { self.resolve(py, ids, &pend, slow)? };
        let list = self.to_list(py, &ids)?;
        let t4 = Instant::now();
        drop(list);
        Ok(((t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), (t3 - t2).as_secs_f64(), (t4 - t3).as_secs_f64()))
    }

    /// 诊断：表里有多少个单元、多少个回并 token、多少个短语节点、缓存了多少个未命中单元
    fn stats(&self) -> PyResult<(usize, usize, usize, usize)> {
        let n_units = self.tab.entries.iter().filter(|e| e.vlen != 0).count();
        let n_tok = self.tab.entries.iter().filter(|e| e.tok != NONE).count();
        let n_term = self.terminal.iter().filter(|&&t| t).count();
        let n_miss = self.miss.lock().map(|m| m.len()).unwrap_or(0);
        Ok((n_units, n_tok, n_term, n_miss))
    }
}

impl Encoder {
    fn group(&self, toks: Vec<jieba_rs::Token<'_>>, text: &str) -> Vec<(u32, u32)> {
        let n = toks.len();
        let mut units: Vec<(u32, u32)> = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            let (s, e) = (toks[i].byte_start as u32, toks[i].byte_end as u32);
            let t = &text[s as usize..e as usize];
            let grouped = match single_cp(t) {
                Some(c) => bit_in(&self.lat, c as u32),
                None => false,
            };
            if grouped {
                let mut start = s;
                if let Some(&(ps, _)) = units.last() {
                    if ascii_alnum(&text[ps as usize..s as usize]) {
                        units.pop();
                        start = ps;
                    }
                }
                let mut j = i;
                while j < n {
                    let x = &text[toks[j].byte_start..toks[j].byte_end];
                    let ok = match single_cp(x) {
                        Some(c) => bit_in(&self.lat, c as u32),
                        None => false,
                    } || ascii_alnum(x);
                    if !ok {
                        break;
                    }
                    j += 1;
                }
                units.push((start, toks[j - 1].byte_end as u32));
                i = j;
            } else {
                units.push((s, e));
                i += 1;
            }
        }
        if !self.attach {
            return units;
        }
        let (m, mut j) = (units.len(), 0usize);
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(m);
        while j < m {
            let k = units[j..m]
                .iter()
                .position(|&(s, e)| e - s == 1 && text.as_bytes()[s as usize] == b' ');
            match k {
                None => {
                    out.extend_from_slice(&units[j..]);
                    break;
                }
                Some(rel) => {
                    let k = j + rel;
                    out.extend_from_slice(&units[j..k]);
                    if k + 1 < m && self.attachable(&text[units[k + 1].0 as usize..units[k + 1].1 as usize]) {
                        out.push((units[k].0, units[k + 1].1));
                        j = k + 2;
                    } else {
                        out.push(units[k]);
                        j = k + 1;
                    }
                }
            }
        }
        out
    }

    fn map(&self, units: Vec<(u32, u32)>, text: &str) -> (Vec<u32>, Vec<(u32, Box<[u8]>)>) {
        let n = units.len();
        let tab = &self.tab;
        let mut ids: Vec<u32> = Vec::with_capacity(n);
        let mut pend: Vec<(u32, Box<[u8]>)> = Vec::new();
        let has_trie = self.first.len() > 1 && self.first[1] > 0;
        // 预取：单元表是随机访存（槽位数组 8 MB + 表项 30 MB，远大于缓存）。先把每个单元的哈希和槽位算出来，
        // 提前若干个单元把槽位、表项所在的缓存行拉进来，主循环里就基本不用等内存。单元太少时不值得。
        let use_pf = n >= 24;
        let mut hv: Vec<u64> = Vec::new();
        if use_pf {
            hv.reserve_exact(n);
            for &(s, e) in &units {
                hv.push(hash_bytes(text[s as usize..e as usize].as_bytes()));
            }
            const D: usize = 8;
            let mut eidx = vec![0u32; n];
            for i in 0..n {
                if i + D < n {
                    prefetch(&tab.slot[tab.slot_of(hv[i + D])]);
                }
                eidx[i] = tab.slot[tab.slot_of(hv[i])];
            }
            for i in 0..n.saturating_sub(D) {
                let s = eidx[i + D];
                if s != 0 {
                    prefetch(&tab.entries[(s - 1) as usize]);
                }
            }
        }
        let mut i = 0usize;
        while i < n {
            let (s0, e0) = units[i];
            let t = &text[s0 as usize..e0 as usize];
            let ent0 = if use_pf { tab.probe(hv[i], t.as_bytes()) } else { tab.find(t.as_bytes()) };
            let mut best: Option<(usize, u32)> = None; // (吃掉几个单元, 终点)
            if has_trie {
                if let Some(e) = ent0 {
                    let ti = tab.entries[e].tok;
                    if ti != NONE {
                        if let Some(mut node) = self.child(0, ti) {
                            let lim = i + if self.is_space(t) { MAX_WS } else { MAX_N };
                            let mut j = i + 1;
                            while j < n && j < lim {
                                let tj = &text[units[j].0 as usize..units[j].1 as usize];
                                let ej = if use_pf { tab.probe(hv[j], tj.as_bytes()) } else { tab.find(tj.as_bytes()) };
                                let nid = match ej.and_then(|x| {
                                    let id = tab.entries[x].tok;
                                    if id == NONE {
                                        None
                                    } else {
                                        Some(id)
                                    }
                                }).and_then(|id| self.child(node, id)) {
                                    Some(x) => x,
                                    None => break,
                                };
                                if self.terminal[nid as usize] {
                                    best = Some((j - i + 1, units[j].1));
                                }
                                node = nid;
                                j += 1;
                            }
                        }
                    }
                }
            }
            match best {
                Some((len, end)) => {
                    let phrase = &text[s0 as usize..end as usize];
                    let ent = tab.find(phrase.as_bytes());
                    self.emit(phrase, ent, &mut ids, &mut pend);
                    i += len;
                }
                None => {
                    self.emit(t, ent0, &mut ids, &mut pend);
                    i += 1;
                }
            }
        }
        (ids, pend)
    }
}

#[pymodule]
fn _rs(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Encoder>()?;
    Ok(())
}

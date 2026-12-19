# -*- coding: utf-8 -*-
"""corpus.py — 语料抽样/读取工具（OpenASHVoc2 研究目录专用，不触碰仓库其它文件）。"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                     # .../openashvoc2
DATA = os.path.join(ROOT, 'data')
ARTIFACTS = os.path.join(ROOT, 'artifacts')
RESULTS = os.path.join(ROOT, 'results')

REPO = os.path.dirname(ROOT)                     # F:\OpenASH2605
LEGACY_VOCAB = os.path.join(REPO, 'vocabulary_nnn.json')
LEGACY_AGENT = os.path.join(REPO, 'open_ash_voc_agent.json')
LEGACY_NEW_VOC = os.path.join(REPO, 'new_openash_voc.json')
MINIMIND = os.path.join(REPO, 'minimind_data')
UFW_DIR = r'F:\OpenASH_data\ultrafineweb_zh'


def ensure_dirs():
    for d in (DATA, ARTIFACTS, RESULTS):
        os.makedirs(d, exist_ok=True)


def iter_jsonl(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_docs(path, key='text'):
    """读成文本列表。"""
    return [d[key] for d in iter_jsonl(path)]


def write_jsonl(path, texts, key='text'):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        for t in texts:
            f.write(json.dumps({key: t}, ensure_ascii=False))
            f.write('\n')
    os.replace(tmp, path)


def stats_path(name):
    return os.path.join(DATA, 'stats_%s.jsonl' % name)


def eval_path(name):
    return os.path.join(DATA, 'eval_%s.jsonl' % name)


def stats_sources():
    """统计语料来源（以 data/manifest.json 为准）。"""
    man = json.load(open(os.path.join(DATA, 'manifest.json'), encoding='utf-8'))
    return list(man['stats'].keys())


def eval_sets():
    man = json.load(open(os.path.join(DATA, 'manifest.json'), encoding='utf-8'))
    return list(man['eval'].keys())


def stat_shards(name):
    d = os.path.join(DATA, 'stats', name)
    return sorted(glob.glob(os.path.join(d, 'sh*.jsonl')))


# 统计语料的默认混合权重（按字符占比；词频 = Σ_s w_s · count_s / chars_s）
#   中文为主（约 83%）：网页 + minimind 指令 + SFT + 百科；英文约 11%，代码约 6%
DEFAULT_WEIGHTS = {'zh_ufw': 0.50, 'zh_mm': 0.12, 'zh_sft': 0.10, 'mm_tail': 0.06, 'zh_wiki': 0.05,
                   'en_ufw': 0.06, 'en_mm': 0.04, 'code_stack': 0.04, 'code_repo': 0.03, 'en_gut': 0.0}

# 其它混合权重预设（s04 的 --weights）
WEIGHT_PRESETS = {
    # 中英均衡（英文/代码占比高时用）
    'balanced': {'zh_ufw': 0.30, 'zh_mm': 0.07, 'zh_sft': 0.06, 'mm_tail': 0.04, 'zh_wiki': 0.03,
                 'en_ufw': 0.30, 'en_mm': 0.08, 'code_stack': 0.09, 'code_repo': 0.03},
    # 中英双语：目标是中文、英文、代码、其它拼音文字都超过 BPE（o200k）
    'bilingual': {'zh_ufw': 0.29, 'zh_mm': 0.08, 'zh_sft': 0.06, 'mm_tail': 0.04, 'zh_wiki': 0.03,
                  'en_ufw': 0.28, 'en_mm': 0.06, 'en_gut': 0.02, 'code_stack': 0.09, 'code_repo': 0.04, 'xlang': 0.005, 'ru': 0.005},
    # 全语言：中文、英文、代码之外，其它拼音文字（德/西/法/意/葡 + 俄）也占一席，头部里给它们留出位置。
    # 数值由 s04c_weight_sweep.py 按"相对 o200k 的最小余量最大"扫出（留出集均匀抽样 + xlang 按语言拆开一起看）；
    # xlang 里德语很少，所以德语维基（de）单独给权重。用这套权重时三张子词表都强制进头部（ascii / latin / cyr）。
    'multilingual': {'zh_ufw': 0.19, 'zh_mm': 0.05, 'zh_sft': 0.04, 'mm_tail': 0.025, 'zh_wiki': 0.017,
                     'en_ufw': 0.21, 'en_mm': 0.045, 'en_gut': 0.018, 'code_stack': 0.15, 'code_repo': 0.04,
                     'xlang': 0.15, 'de': 0.10, 'ru': 0.045},
}

# 多语言版（_xl 产物，宽模式成词）：在 multilingual 的基础上，把 Tokka-Bench 99 种语言里除中 / 英 / 俄以外的都放进统计语料
# （s00d_fetch_fw2.py 取样 → s01d_ml_sources.py 按文字归并成来源）。中文 / 英文 / 代码合计约占一半，
# 其余按语言个数分给各文字：拉丁字母 51 种语言共用来源 lat 和子词表 latin，其它每种文字一个来源、一张子词表。
_XL_SINGLE = {  # 来源名: (文字, 语言个数说明)
    'jpn': '日文（假名 + 汉字）', 'kor': '谚文', 'tha': '泰文', 'ell': '希腊文', 'heb': '希伯来文', 'ben': '孟加拉文', 'tam': '泰米尔文',
    'kat': '格鲁吉亚文', 'mal': '马拉雅拉姆文', 'tel': '泰卢固文', 'kan': '卡纳达文', 'mya': '缅甸文', 'guj': '古吉拉特文',
    'khm': '高棉文', 'sin': '僧伽罗文', 'hye': '亚美尼亚文', 'pan': '旁遮普文', 'ory': '奥里亚文', 'lao': '老挝文',
    'amh': '阿姆哈拉文', 'bod': '藏文', 'div': '迪维希文'}
WEIGHT_PRESETS['xl'] = dict({
    'zh_ufw': 0.17, 'zh_mm': 0.045, 'zh_sft': 0.035, 'mm_tail': 0.02, 'zh_wiki': 0.015,       # 中文 ≈ 0.285
    'en_ufw': 0.16, 'en_mm': 0.035, 'en_gut': 0.012,                                           # 英文 ≈ 0.207
    'code_stack': 0.12, 'code_repo': 0.03,                                                     # 代码 ≈ 0.15
    'xlang': 0.03, 'de': 0.015, 'ru': 0.03,                                                    # 原有的其它语言来源（拉丁 / 德 / 俄）
    'lat': 0.09, 'cyr2': 0.03, 'arab': 0.045, 'deva': 0.03,                                    # 拉丁字母 51 种、其它西里尔 11 种、阿拉伯文 8 种、天城文 4 种
    'jpn': 0.012, 'kor': 0.012, 'ben': 0.010,                                                  # 使用人数多的几种文字单独多给一点
}, **{k: 0.0075 for k in _XL_SINGLE})                                                           # 其余每种文字 ≈ 0.0075


def preset_weights(name):
    return dict(DEFAULT_WEIGHTS if name == 'default' else WEIGHT_PRESETS[name])


def read_text_any(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'utf-16', 'gb18030'):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode('gb18030', 'replace')


def repo_code_files():
    """仓库根目录（不递归）的代码/文档文件，按名字排序，保证可复现。"""
    pats = ('*.py', '*.sh', '*.ps1', '*.md', '*.cmd', '*.toml')
    files = []
    for p in pats:
        files.extend(glob.glob(os.path.join(REPO, p)))
    return sorted(set(files))

# %% [code] Cell 1
# Kaggle datasets are imported via attached data sources in the notebook.


# =====================================================================
#  Bangla Hallucination Detection — MULTI-RAG + Gemma-4-26B-A4B  (v2)
#  Labels: 0 = hallucinated, 1 = faithful.  Metric: F1 on the hallucinated class.
#
#  v2 CHANGE vs v1: Pass A retrieves from THREE RAG datasets at once
#    - rag-bangla-wiki      (general Bangla Wikipedia)
#    - idiom-rag-final       (idioms / proverbs / probad)
#    - textbook-rag-final    (textbook knowledge)
#  Each source keeps its OWN dense index + entity/alias index. For a query we pool
#  the top candidates from every source, then run ONE reranker pass over the merged
#  pool. Because the BGE cross-encoder score is comparable across sources, it picks
#  the best evidence regardless of which dataset it came from, and rerank_top stays
#  a valid gate signal. Everything downstream (Pass B judge, gate, calibration) is
#  UNCHANGED from v1 — only the retriever is multi-source.
#
#  Also folds in the speed profile: text-mode judging (one reasoning call/row),
#  logits_all=False, 512-token cap, stratified DEV_LIMIT. Set MODEL_PATH to an
#  attached GGUF to skip the 17GB download.
#
#  RUN ORDER (Kaggle T4 x2): run top to bottom. Do NOT set CUDA_VISIBLE_DEVICES —
#  Gemma needs both GPUs.
# =====================================================================


# %% [markdown] Cell 2
## Config

# %% [code] Cell 3
import gc, os, re, json, math, glob, time, pickle
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

# ---------- competition data ----------
DATA_SEARCH_ROOTS = [
    Path("/kaggle/input/datasets/kmazd1110/llm-hallucination-dataset"),
    Path("/kaggle/input/competitions/bengali-hallucination"),
    Path("/kaggle/input/datasets/robinhood08105/bagdhara"),
    Path("/kaggle/input"),
    Path("./data"),
]

# ---------- RAG sources (each = a dir with dense.npy + chunks_meta.pkl) ----------
# Add/remove sources here. Missing dirs are skipped with a warning.
RAG_SOURCES = [
    {"name": "wiki",     "dir": "/kaggle/input/datasets/inf3cted/rag-bangla-wiki"},
    {"name": "idiom",    "dir": "/kaggle/input/datasets/inf3cted/rag-idiom-final"},
    {"name": "textbook", "dir": "/kaggle/input/datasets/inf3cted/textbook-rag-final"},
]
EMBED_MODEL   = "BAAI/bge-m3"
RERANK_MODEL  = "BAAI/bge-reranker-v2-m3"
W_DENSE, W_SPARSE   = 0.7, 0.3
TOPK_CAND_PER_SOURCE = 12     # candidates pulled from EACH source before the merged rerank
TOPK_FINAL           = 5      # chunks kept after reranking the pooled candidates

# ---------- Gemma judge (26B-A4B MoE, 4-bit) ----------
# SPEED: attach the GGUF as a Kaggle dataset and set MODEL_PATH to skip the ~17GB download.
# e.g. MODEL_PATH = "/kaggle/input/gemma4-26b-a4b-q4/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
MODEL_PATH = None
REPO_ID    = "unsloth/gemma-4-26B-A4B-it-GGUF"
FILENAME   = "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"     # ~16.9 GB
ALLOW_HF_DOWNLOAD = True

INSTALL_DEPS = True
LOGITS_ALL   = False          # text mode reads no logprobs -> False = faster prefill, less RAM
N_CTX        = 4096
N_GPU_LAYERS = -1
N_BATCH      = 1024
N_THREADS    = max(2, os.cpu_count() or 2)
TENSOR_SPLIT = [0.5, 0.5]      # MANDATORY: the 4-bit MoE weights don't fit on one 16GB T4
FLASH_ATTN   = True

JUDGE_MODE   = "text"          # auto | logprob | text  (text = 1 reasoning call/row)
MAX_NEW_TOKENS_TEXT = 512
TOP_LOGPROBS = 20
TEMP_BASE    = 0.0
TOP_P        = 0.95
ENABLE_THINKING = False

# reasoning-first: the written LABEL= verdict decides; logprob only sets confidence
REASON_DECIDES_CLOSED_BOOK = True   # also governs rag rows (both are "closed-book-ish")
REASON_DECIDES_GROUNDED    = True
MEASURE_REASON_ON_GROUNDED = False
REASON_BLEND_WEIGHT        = 0.40

THRESHOLD_OBJECTIVE = "f1_hallucinated"   # or "macro_f1"

# ---------- RAG gate ----------
ENABLE_RAG        = True
REQUIRE_LINK_HIT  = False
GATE_TAU_GRID     = np.round(np.concatenate([[-1.0], np.linspace(0.0, 0.95, 20)]), 4)
MAX_RAG_CTX_CHARS = 1500
MAX_RAG_CHUNK_CHARS = 500

RUN_DEV_CALIBRATION = True
DEV_LIMIT  = 800              # stratified by branch; None = use full train split
TEST_LIMIT = None            # e.g. 50 for a smoke test

CHECKPOINT_EVERY = 200
TIME_BUDGET_SEC  = int(8.3 * 3600)
RUN_START = time.time()
def elapsed():     return time.time() - RUN_START
def budget_left(): return TIME_BUDGET_SEC - elapsed()

MAX_CONTEXT_CHARS  = 3000
MAX_PROMPT_CHARS   = 400
MAX_RESPONSE_CHARS = 400

# ---------- output files ----------
WORK_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
RAG_TEST_CSV    = Path(WORK_DIR) / "rag_context_test.csv"
RAG_DEV_CSV     = Path(WORK_DIR) / "rag_context_dev.csv"
DEV_SCORES_CSV  = Path(WORK_DIR) / "dev_dual_scores.csv"
RAW_PRED_PATH   = Path(WORK_DIR) / "rag_gemma4_raw_predictions.csv"
CKPT_PATH       = Path(WORK_DIR) / "rag_gemma4_test_ckpt.csv"
SUBMISSION_PATH = Path(WORK_DIR) / "submission.csv"

JUDGE_MODE_ACTIVE = None
GRAMMAR_AVAILABLE = False

print("Config ready. RAG sources:", [s["name"] for s in RAG_SOURCES], "| judge:", FILENAME)


# %% [markdown] Cell 4
## Install

# %% [code] Cell 5
def _install():
    if not INSTALL_DEPS:
        print("Skipping installs."); return
    import subprocess, sys

    def pip(*args):
        subprocess.run([sys.executable, "-m", "pip", "install", *args], check=False)

    # CRITICAL: --no-deps on FlagEmbedding. Its dep tree downgrades numpy below 2.1 and
    # breaks scipy/sklearn/transformers on Kaggle ("_blas_supports_fpe"). Everything it
    # imports is already on the base image, so --no-deps is safe and leaves numpy alone.
    pip("-q", "--no-deps", "FlagEmbedding")
    pip("-q", "--no-deps", "faiss-cpu", "rapidfuzz")
    pip("-q", "huggingface_hub", "hf_xet")

    print("Installing llama-cpp-python CUDA wheel (cu122) ...")
    pip("--force-reinstall", "--no-deps", "llama-cpp-python",
        "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu122")
    pip("-q", "diskcache", "jinja2", "typing_extensions")
    chk = subprocess.run([sys.executable, "-c", "import llama_cpp; print(llama_cpp.__version__)"],
                         capture_output=True, text=True)
    if chk.returncode != 0:
        print("Wheel import failed -> source build with CUDA ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", "llama-cpp-python"],
                       check=False, env={**os.environ, "CMAKE_ARGS": "-DGGML_CUDA=on"})
        chk = subprocess.run([sys.executable, "-c", "import llama_cpp; print(llama_cpp.__version__)"],
                             capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError("llama_cpp install failed: " + chk.stderr)
    print("llama_cpp ready:", chk.stdout.strip())

_install()


# %% [markdown] Cell 6
## Load data + route

# %% [code] Cell 7
def find_file(names):
    if isinstance(names, str):
        names = [names]
    for root in DATA_SEARCH_ROOTS:
        if not root.exists():
            continue
        for nm in names:
            direct = root / nm
            if direct.exists():
                return direct
            matches = list(root.rglob(nm))
            if matches:
                return matches[0]
    raise FileNotFoundError(f"Could not find any of {names}. Attach the competition data.")

TRAIN_PATH      = find_file(["dataset samples.json", "dataset_samples.json", "train.json"])
TEST_PATH       = find_file(["test set.csv", "test_set.csv", "test.csv"])
SAMPLE_SUB_PATH = find_file(["sample submission.csv", "sample_submission.csv"])

with open(TRAIN_PATH, encoding="utf-8") as f:
    train_df = pd.DataFrame(json.load(f))
test_df  = pd.read_csv(TEST_PATH)
sample_submission = pd.read_csv(SAMPLE_SUB_PATH)

NO_CONTEXT_VALUES = {"", "nan", "NaN", "[NULL]", "None", "null", None}

def clean_context(v):
    if pd.isna(v):
        return ""
    t = str(v).strip()
    return "" if t in NO_CONTEXT_VALUES else t

def prepare_frame(df):
    df = df.copy()
    for c in ["prompt_bn", "response_bn"]:
        df[c] = df[c].fillna("").astype(str) if c in df.columns else ""
    if "context" not in df.columns:
        df["context"] = ""
    df["context"] = df["context"].apply(clean_context)
    df["has_context"] = df["context"].str.len() > 0
    df["branch"] = np.where(df["has_context"], "grounded", "closed_book")
    df["rag_context"] = ""
    df["rerank_top"]  = np.nan
    df["link_hit"]    = False
    df["has_rag"]     = False
    df["rag_source"]  = ""
    return df

train_df = prepare_frame(train_df)
test_df  = prepare_frame(test_df)
if "id" not in test_df.columns:
    test_df = test_df.reset_index().rename(columns={"index": "id"})
if "id" not in train_df.columns:
    train_df = train_df.reset_index().rename(columns={"index": "id"})

print("TRAIN:", train_df.shape, "| TEST:", test_df.shape)
print("Branch split (test):", test_df["branch"].value_counts().to_dict())
print("Branch split (dev) :", train_df["branch"].value_counts().to_dict())

"""# ============================ PASS A — MULTI-RAG RETRIEVAL ============================"""

BENGALI_DIGITS = "০১২৩৪৫৬৭৮৯"
LATIN_DIGITS   = "0123456789"
BN2LATIN = {ord(b): l for b, l in zip(BENGALI_DIGITS, LATIN_DIGITS)}

def normalize_digits(text: str) -> str:
    text = str(text).translate(BN2LATIN)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return text

# ---- schema-tolerant chunk field access (idiom/textbook may use different keys) ----
def cf_text(c):
    for k in ("chunk_text", "text", "content", "passage", "body", "chunk"):
        v = c.get(k)
        if v: return str(v)
    # idiom/proverb style: no single text field -> compose "phrase — meaning"
    phrase  = next((str(c[k]) for k in ("idiom", "proverb", "probad", "phrase",
                                        "headword", "word", "term") if c.get(k)), "")
    meaning = next((str(c[k]) for k in ("meaning", "definition", "explanation",
                                        "sense", "gloss", "desc", "description",
                                        "figurative_bn", "literal", "figurative_en") if c.get(k)), "")
    composed = " — ".join(x for x in (phrase, meaning) if x)
    if composed:
        return composed
    # last resort so evidence is never empty: join all string fields
    return "  ".join(str(v) for v in c.values() if isinstance(v, str) and v.strip())

def cf_title(c):
    for k in ("title", "source_title", "doc_title", "source", "idiom", "proverb",
              "phrase", "headword", "word", "term"):
        v = c.get(k)
        if v: return str(v)
    return ""

def cf_section(c):
    for k in ("section", "heading", "sub_section", "subsection"):
        v = c.get(k)
        if v: return str(v)
    return ""

def cf_url(c):
    return str(c.get("url", ""))

def cf_sparse(c):
    v = c.get("sparse")
    return v if isinstance(v, dict) else {}

def cf_pageid(c, idx):
    for k in ("pageid", "page_id", "doc_id", "id"):
        if k in c and c[k] is not None:
            return c[k]
    t = cf_title(c)
    return t if t else idx

def _lexical_score(q_sparse, c_sparse):
    return sum(w * c_sparse.get(t, 0.0) for t, w in q_sparse.items())

# ---- file discovery inside a source dir (recursive, multi-format) ----
def _walk_files(d):
    out = []
    for root, _, files in os.walk(d):
        if ".virtual_documents" in root:
            continue
        for fn in files:
            out.append(os.path.join(root, fn))
    return out

def _find_dense(d):
    cands = [f for f in _walk_files(d) if f.lower().endswith(".npy")]
    if not cands:
        return None
    cands.sort(key=lambda x: (0 if any(t in os.path.basename(x).lower() for t in ("dense", "embed")) else 1, len(x)))
    return cands[0]

CHUNK_EXTS = (".pkl", ".pickle", ".parquet", ".json", ".jsonl", ".csv")
def _find_chunks(d):
    cands = []
    for f in _walk_files(d):
        b = os.path.basename(f).lower()
        if b.endswith(CHUNK_EXTS) and not any(t in b for t in ("article", "dense", "embed")):
            cands.append(f)
    if not cands:
        return None
    ext_rank = {".pkl": 0, ".pickle": 0, ".parquet": 1, ".jsonl": 2, ".json": 2, ".csv": 3}
    def rank(x):
        b = os.path.basename(x).lower()
        return (0 if ("chunk" in b or "meta" in b) else 1,
                ext_rank.get(os.path.splitext(b)[1], 4), len(x))
    cands.sort(key=rank)
    return cands[0]

def _find_articles(d):
    g = [f for f in _walk_files(d) if "article" in os.path.basename(f).lower() and f.lower().endswith((".pkl", ".pickle"))]
    return sorted(g)[0] if g else None

def _load_chunks(path):
    """Load chunk metadata (list of dicts) from pkl/parquet/json/jsonl/csv."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pkl", ".pickle"):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj.to_dict("records") if isinstance(obj, pd.DataFrame) else list(obj)
    if ext == ".parquet":
        return pd.read_parquet(path).to_dict("records")
    if ext == ".jsonl":
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return list(data) if isinstance(data, list) else data.get("chunks", data)
    if ext == ".csv":
        return pd.read_csv(path).to_dict("records")
    raise ValueError("unsupported chunk format: " + path)

# ---- combined .npy handler: a lone .npy may pack text (+ maybe vectors) via allow_pickle ----
VEC_KEYS  = ("dense", "embedding", "embeddings", "vec", "vecs", "vector", "vectors", "dense_vecs", "emb")
LIST_KEYS = ("chunks", "records", "data", "items", "rows", "texts", "meta")

def _as_dicts(recs):
    out = []
    for r in recs:
        if isinstance(r, dict): out.append(r)
        elif isinstance(r, str): out.append({"text": r})
        else: out.append({"text": str(r)})
    return out

def _split_combined(obj):
    """obj = dict or list (from an allow_pickle .npy). Return (dense_or_None, chunks_or_None)."""
    if isinstance(obj, dict):
        vecs = None
        for k in VEC_KEYS:
            if obj.get(k) is not None:
                vecs = np.asarray(obj[k]); break
        recs = None
        for k in LIST_KEYS:
            if obj.get(k) is not None:
                recs = list(obj[k]); break
        if recs is None:  # dict of parallel arrays -> zip non-vector columns into records
            other = {k: v for k, v in obj.items() if k not in VEC_KEYS and hasattr(v, "__len__")}
            if other:
                n = min(len(v) for v in other.values())
                recs = [{k: other[k][i] for k in other} for i in range(n)]
        return (vecs.astype("float32") if vecs is not None else None,
                _as_dicts(recs) if recs is not None else None)
    seq = list(obj)
    if not seq:
        return None, None
    if isinstance(seq[0], dict):
        vecs = None
        for k in VEC_KEYS:
            if k in seq[0]:
                try: vecs = np.asarray([r[k] for r in seq], dtype="float32")
                except Exception: vecs = None
                break
        return vecs, list(seq)
    if isinstance(seq[0], str):
        return None, [{"text": s} for s in seq]
    return None, None

def _load_combined_npy(path):
    """Return (dense_or_None, chunks_or_None). Pure float matrix -> (dense, None)."""
    arr = np.load(path, allow_pickle=True)
    if arr.dtype.kind == "f" and arr.ndim == 2:
        return arr.astype("float32"), None
    if arr.dtype.names:
        recs = [{n: row[n] for n in arr.dtype.names} for row in arr]
        return _split_combined(recs)
    if arr.dtype == object:
        obj = arr.item() if arr.ndim == 0 else arr
        return _split_combined(obj if isinstance(obj, dict) else list(obj))
    if arr.ndim == 2:
        return arr.astype("float32"), None
    return None, None

ENG_NAME_RE = re.compile(r"\(\s*ইংরেজি\s*[:：]\s*([^;)]+)")
NICK_RE = re.compile(r"['‘’" + chr(34) + "“]([^'‘’" + chr(34) + "“]{1,40})['‘’" + chr(34) + r"“]\s*ডাকনাম")

def _aliases_from_chunks(chunks):
    allo, seen = [], set()
    for idx, c in enumerate(chunks):
        pid = cf_pageid(c, idx); title = cf_title(c).strip()
        if not title or (pid, title) in seen:
            continue
        seen.add((pid, title)); key = title.lower()
        if len(key) >= 2:
            allo.append((key, pid))
    return allo

def _aliases_from_articles(articles):
    allo = []
    for art in articles:
        pid = art.get("pageid"); title = str(art.get("title", "")).strip()
        head = str(art.get("content", ""))[:700]; aliases = {title}
        m = ENG_NAME_RE.search(head)
        if m: aliases.add(m.group(1).strip())
        for nm in NICK_RE.findall(head): aliases.add(nm.strip())
        for a in aliases:
            an = a.strip().lower()
            if len(an) >= 2:
                allo.append((an, pid))
    return allo


class RagSource:
    """One RAG dataset: its own dense matrix, FAISS index, page map, alias index."""
    def __init__(self, name, dense, chunks, index, page2rows, all_aliases, rf):
        self.name = name
        self.dense = dense
        self.chunks = chunks
        self.index = index
        self.page2rows = page2rows
        self.all_aliases = all_aliases
        self.alias_keys = [a for a, _ in all_aliases]
        self.rf = rf  # (process, fuzz) or None

    def link_entities(self, t_norm_lower, max_candidates=3, fuzzy_cutoff=88):
        if not self.all_aliases:
            return []
        hits = [(a, pid) for a, pid in self.all_aliases if a in t_norm_lower]
        hits.sort(key=lambda x: len(x[0]), reverse=True)
        seen, cands = set(), []
        for a, pid in hits:
            if pid not in seen:
                seen.add(pid); cands.append(pid)
            if len(cands) >= max_candidates:
                break
        if cands or self.rf is None:
            return cands
        process, fuzz = self.rf
        tokens = [w for w in re.split(r"\s+", t_norm_lower) if len(w) >= 3]
        for w in sorted(tokens, key=len, reverse=True)[:5]:
            for a, score, idx in process.extract(w, self.alias_keys, scorer=fuzz.WRatio, limit=2):
                if score >= fuzzy_cutoff:
                    pid = self.all_aliases[idx][1]
                    if pid not in seen:
                        seen.add(pid); cands.append(pid)
            if len(cands) >= max_candidates:
                break
        return cands[:max_candidates]

    def candidate_rows(self, qn_lower, qd, q_sparse, topk_cand):
        """Return (row_indices, linked_bool). Works with or without a dense matrix:
        a text-only source (dense is None) retrieves via entity-linking only."""
        cand_pages = self.link_entities(qn_lower)
        linked = bool(cand_pages)
        cand_rows = []
        if cand_pages:
            rows = [r for pid in cand_pages for r in self.page2rows.get(pid, [])]
            if rows:
                if self.dense is not None:
                    sub = self.dense[rows]
                    dsc = sub @ qd
                    lsc = np.array([_lexical_score(q_sparse, cf_sparse(self.chunks[r])) for r in rows])
                    if len(lsc) and lsc.max() > 0:
                        lsc = lsc / (lsc.max() + 1e-8)
                    order = np.argsort(-(W_DENSE * dsc + W_SPARSE * lsc))[:topk_cand]
                    cand_rows = [rows[i] for i in order]
                else:
                    cand_rows = rows[:topk_cand]   # text-only: let the reranker sort them
        if not cand_rows and self.index is not None:
            _, I = self.index.search(qd.reshape(1, -1).astype("float32"), topk_cand)
            cand_rows = [int(i) for i in I[0] if int(i) >= 0]
        return cand_rows, linked


# globals populated by build_rag_stack()
SOURCES = []
embedder = _rr_tok = _rr_model = None
RAG_READY = False

def _load_source(spec):
    name, d = spec["name"], spec["dir"]
    if not os.path.isdir(d):
        alt = [c for c in glob.glob("/kaggle/input/*/*") + glob.glob("/kaggle/input/*")
               if name in os.path.basename(c).lower() and _find_dense(c)]
        if alt:
            d = alt[0]
        else:
            print(f"  [{name}] dir not found: {spec['dir']} -> skipped"); return None

    dense_path, chunks_path = _find_dense(d), _find_chunks(d)
    dense, chunks = None, None

    if chunks_path:                                   # normal: separate text file present
        chunks = _load_chunks(chunks_path)
        if dense_path:
            raw = np.load(dense_path, allow_pickle=True)
            if raw.dtype == object or raw.dtype.names:    # packed .npy alongside a text file
                dense, packed = _load_combined_npy(dense_path)
                if chunks is None:
                    chunks = packed
            else:
                dense = raw.astype("float32", copy=False)
    elif dense_path:                                  # only a .npy -> maybe text is packed in it
        dense, chunks = _load_combined_npy(dense_path)
        if chunks is None:                            # pure embedding matrix: no text -> unusable
            try: shp = np.load(dense_path, allow_pickle=True).shape
            except Exception: shp = "?"
            print(f"  [{name}] SKIPPED: {os.path.basename(dense_path)} is an embeddings-only "
                  f"matrix (shape={shp}); it has NO text to show the judge.")
            print(f"    -> Fix: add the idiom chunk-text (a list of dicts with the idiom + its "
                  f"meaning, row-aligned to the .npy). In your idiom-building notebook:")
            print(f"       import pickle; pickle.dump(idiom_records, open('idiom_chunks_meta.pkl','wb'))")
            print(f"       (or pack both together: np.save('idiom.npy', "
                  f"np.array({{'dense': vecs, 'chunks': idiom_records}}, dtype=object)) )")
            return None
    else:
        listing = [os.path.relpath(f, d) for f in _walk_files(d)][:30]
        print(f"  [{name}] SKIPPED: no .npy/chunks in {d}. files: {listing}"); return None

    import faiss
    index = None
    if dense is not None:
        if len(chunks) != dense.shape[0]:
            m = min(len(chunks), dense.shape[0])
            print(f"  [{name}] WARN: chunks({len(chunks)}) != dense rows({dense.shape[0]}) -> truncating to {m}")
            chunks = chunks[:m]; dense = dense[:m]
        dense = np.ascontiguousarray(dense.astype("float32", copy=False))
        dense /= (np.linalg.norm(dense, axis=1, keepdims=True) + 1e-8)
        index = faiss.IndexFlatIP(dense.shape[1])
        index.add(dense)

    page2rows = defaultdict(list)
    for i, c in enumerate(chunks):
        page2rows[cf_pageid(c, i)].append(i)

    all_aliases = _aliases_from_chunks(chunks)
    art = _find_articles(d)
    if art:
        try:
            with open(art, "rb") as f:
                all_aliases = _aliases_from_articles(pickle.load(f)) + all_aliases
        except Exception as e:
            print(f"  [{name}] articles alias build failed ({e}); using chunk titles only")

    from rapidfuzz import process, fuzz
    src = RagSource(name, dense, chunks, index, page2rows, all_aliases, (process, fuzz))
    mode = f"dense+text dim={dense.shape[1]}" if dense is not None else "text-only(link+rerank)"
    print(f"  [{name}] chunks={len(chunks):,} {mode} aliases={len(all_aliases):,} dir={d}")
    return src

def patch_and_enrich_idioms():
    """Locate bagdhara_export_done jsonl in dataset roots, copy original RAG files to
    writable directory, enrich pickle metadata with standard alternative meanings, and
    patch RAG_SOURCES path at runtime."""
    global RAG_SOURCES
    print("Checking for dynamic idiom RAG patching...")
    
    # 1. Search for bagdhara_export_done jsonl file in DATA_SEARCH_ROOTS or /kaggle/input
    jsonl_candidates = []
    search_dirs = [Path("/kaggle/input"), Path("."), Path("./archive")]
    for r in DATA_SEARCH_ROOTS:
        if r.exists():
            search_dirs.append(r)
            
    for sd in sorted(list(set(search_dirs))):
        try:
            for root, _, files in os.walk(sd):
                for fn in files:
                    if "bagdhara_export_done" in fn.lower() and fn.lower().endswith(".jsonl"):
                        jsonl_candidates.append(os.path.join(root, fn))
        except Exception:
            pass
            
    if not jsonl_candidates:
        print("  -> bagdhara_export_done JSONL not found in environment. Proceeding with unpatched RAG.")
        return
        
    jsonl_path = Path(jsonl_candidates[0])
    print(f"  -> Found raw idiom database: {jsonl_path}")
    
    # 2. Locate original RAG source directory
    orig_idiom_spec = next((s for s in RAG_SOURCES if s["name"] == "idiom"), None)
    if not orig_idiom_spec:
        print("  -> No 'idiom' source found in RAG_SOURCES. Skipping patching.")
        return
        
    orig_dir = orig_idiom_spec["dir"]
    if not os.path.isdir(orig_dir):
        # Locate it using search logic similar to _load_source
        alt = [c for c in glob.glob("/kaggle/input/*/*") + glob.glob("/kaggle/input/*")
               if "idiom" in os.path.basename(c).lower() and _find_dense(c)]
        if alt:
            orig_dir = alt[0]
        else:
            print(f"  -> Original 'idiom' directory not found: {orig_idiom_spec['dir']}. Skipping patching.")
            return
            
    # 3. Setup temporary patched RAG directory in writable directory
    patched_dir = Path("/kaggle/working/patched_idiom_rag") if os.path.exists("/kaggle/working") else Path("./patched_idiom_rag")
    patched_dir.mkdir(parents=True, exist_ok=True)
    
    # Locate original files
    orig_dense = _find_dense(orig_dir)
    orig_chunks = _find_chunks(orig_dir)
    if not orig_dense or not orig_chunks:
        print("  -> Could not locate original .npy or chunks pkl. Skipping patching.")
        return
        
    # Copy dense.npy to patched dir
    import shutil
    shutil.copy(orig_dense, patched_dir / "idiom_dense.npy")
    
    # 4. Load original chunks and load jsonl entries
    try:
        chunks = _load_chunks(orig_chunks)
        
        # Load and group jsonl
        from collections import defaultdict
        jsonl_groups = defaultdict(list)
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                idm = entry.get("idiom", "").strip()
                if idm:
                    jsonl_groups[idm].append(entry)
                    
        # Match and enrich
        enriched_count = 0
        for c in chunks:
            idm = c.get("idiom", "").strip()
            if idm in jsonl_groups:
                entries = jsonl_groups[idm]
                literals, fig_bns, fig_ens, examples = [], [], [], []
                
                for ent in entries:
                    lit = ent.get("literal_meaning", "").strip()
                    if lit and lit not in literals:
                        literals.append(lit)
                        
                    fb = ent.get("figurative_meaning_bn", "").strip()
                    if fb and fb not in fig_bns:
                        fig_bns.append(fb)
                        
                    fe = ent.get("figurative_meaning_en", "").strip()
                    if fe and fe not in fig_ens:
                        fig_ens.append(fe)
                        
                    exs = ent.get("example_sentences_in_bangla", [])
                    if isinstance(exs, list):
                        for ex in exs:
                            if ex:
                                ex_clean = str(ex).strip()
                                if ex_clean and ex_clean not in examples:
                                    examples.append(ex_clean)
                                    
                # Format consolidated text
                lines = [f"বাগধারা: {idm}"]
                if literals:
                    if len(literals) == 1:
                        lines.append(f"আক্ষরিক/শাব্দিক অর্থ: {literals[0]}")
                    else:
                        lines.append("আক্ষরিক/শাব্দিক অর্থসমূহ:")
                        for idx, l in enumerate(literals, 1):
                            lines.append(f"  {idx}. {l}")
                if fig_bns:
                    if len(fig_bns) == 1:
                        lines.append(f"ভাবার্থ: {fig_bns[0]}")
                    else:
                        lines.append("ভাবার্থসমূহ:")
                        for idx, f_val in enumerate(fig_bns, 1):
                            lines.append(f"  {idx}. {f_val}")
                if fig_ens:
                    if len(fig_ens) == 1:
                        lines.append(f"English: {fig_ens[0]}")
                    else:
                        lines.append("English Translations:")
                        for idx, fe_val in enumerate(fig_ens, 1):
                            lines.append(f"  {idx}. {fe_val}")
                if examples:
                    lines.append("উদাহরণসমূহ:")
                    for ex in examples[:4]:
                        lines.append(f"  - {ex}")
                        
                c["chunk_text"] = "\n".join(lines)
                c["literal"] = "; ".join(literals)
                c["figurative_bn"] = "; ".join(fig_bns)
                c["figurative_en"] = "; ".join(fig_ens)
                enriched_count += 1
                
        # Save enriched chunks pkl
        with open(patched_dir / "idiom_chunks_meta.pkl", "wb") as f_out:
            pickle.dump(chunks, f_out)
            
        # 5. Patch RAG_SOURCES spec
        orig_idiom_spec["dir"] = str(patched_dir)
        print(f"  -> Successfully enriched {enriched_count} / {len(chunks)} idioms.")
        print(f"  -> Patched 'idiom' source directory to: {patched_dir}")
        
    except Exception as e:
        print(f"  -> Error occurred during dynamic idiom patching: {e}. Falling back to unpatched RAG.")

def build_custom_textbook_rag(embedder_model):
    """Locate NCTB-SchoolText raw corpus, parse target grammar/bgs/math chapters,
    embed them dynamically using the preloaded BGE-M3 model, save to a cached folder
    to prevent re-embedding on future runs, and append to RAG_SOURCES."""
    global RAG_SOURCES
    print("Checking for custom textbook grammar/GK RAG database...")
    
    # 1. Search for a directory that contains a subfolder named 'classEight'
    nctb_dirs = []
    search_dirs = [Path("/kaggle/input"), Path("."), Path("./archive")]
    for r in DATA_SEARCH_ROOTS:
        if r.exists():
            search_dirs.append(r)
            
    for sd in sorted(list(set(search_dirs))):
        try:
            for root, dirs, _ in os.walk(sd):
                if "classEight" in dirs:
                    nctb_dirs.append(root)
        except Exception:
            pass
            
    if not nctb_dirs:
        print("  -> NCTB-SchoolText folder (containing classEight) not found in environment. Custom textbook RAG build skipped.")
        return
        
    nctb_path = Path(nctb_dirs[0])
    print(f"  -> Found raw NCTB textbook corpus root: {nctb_path}")
    
    # 2. Check if custom RAG has already been built and cached
    cache_dir = Path("/kaggle/working/custom_textbook_rag") if os.path.exists("/kaggle/working") else Path("./custom_textbook_rag")
    dense_cache = cache_dir / "custom_dense.npy"
    chunks_meta_cache = cache_dir / "custom_chunks_meta.pkl"
    
    if dense_cache.exists() and chunks_meta_cache.exists():
        print("  -> Found cached custom textbook RAG database! Reusing cached files.")
        RAG_SOURCES.append({"name": "custom_textbook", "dir": str(cache_dir)})
        return
        
    # 3. Read raw chunks from target subjects across all classes (Class 5 and up)
    target_grades = ["classFive", "classSix", "classSeven", "classEight", "classNineTen"]
    target_subjects = [
        "bangla_grammar", "bangla", "bgs", "history", "civics", "economics",
        "math", "higher_math", "science", "physics_secondary", "chemistry_secondary", "biology_secondary"
    ]
    raw_chunks = []
    
    print("  -> Parsing raw JSONL textbook files for Class 5+ grammar, math, science, and history...")
    for class_dir in sorted(nctb_path.iterdir()):
        if class_dir.is_dir() and class_dir.name in target_grades:
            for sub_dir in class_dir.iterdir():
                if sub_dir.is_dir() and sub_dir.name.startswith("processed_chapters_"):
                    sub_name = sub_dir.name.replace("processed_chapters_", "")
                    if sub_name in target_subjects:
                        for jsonl_file in sub_dir.glob("*.jsonl"):
                            try:
                                with open(jsonl_file, "r", encoding="utf-8") as f:
                                    for line in f:
                                        entry = json.loads(line)
                                        chunk_text = f"শ্রেণি: {entry.get('class')} | বিষয়: {entry.get('subject')} | অধ্যায়: {entry.get('chapter_title')}\n{entry.get('text')}"
                                        raw_chunks.append({
                                            "chunk_text": chunk_text,
                                            "title": f"NCTB: Class {entry.get('class')} - {entry.get('subject')}",
                                            "section": entry.get("chapter_title", ""),
                                            "url": "",
                                            "sparse": {}
                                        })
                            except Exception as e:
                                print(f"    Warning: Failed to parse {jsonl_file} ({e})")
                                
    if not raw_chunks:
        print("  -> No matching textbook chunks parsed. Skipping RAG database creation.")
        return
        
    print(f"  -> Parsed {len(raw_chunks)} matching textbook chunks.")
    
    # 4. Embed chunks dynamically using the loaded BGE-M3 model
    print("  -> Generating vector embeddings using BGE-M3 model...")
    texts = [c["chunk_text"] for c in raw_chunks]
    
    # Embed in batches to prevent GPU OOM
    batch_size = 64
    all_embeddings = []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset:offset+batch_size]
        res = embedder_model.encode(batch, batch_size=len(batch), max_length=512,
                                    return_dense=True, return_sparse=False)
        all_embeddings.append(res["dense_vecs"])
        
    dense_matrix = np.vstack(all_embeddings)
    dense_matrix = np.asarray(dense_matrix, dtype="float32")
    
    # 5. Save and Cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(dense_cache, dense_matrix)
    with open(chunks_meta_cache, "wb") as f_out:
        pickle.dump(raw_chunks, f_out)
        
    print(f"  -> Successfully compiled and saved custom textbook RAG database (shape={dense_matrix.shape})!")
    RAG_SOURCES.append({"name": "custom_textbook", "dir": str(cache_dir)})

def build_rag_stack():
    """Load ALL sources + shared embedder/reranker. Returns True if >=1 source loaded."""
    global SOURCES, embedder, _rr_tok, _rr_model, RAG_READY
    patch_and_enrich_idioms()
    
    from FlagEmbedding import BGEM3FlagModel
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    
    print("Loading embedder model (BAAI/bge-m3)...")
    embedder = BGEM3FlagModel(EMBED_MODEL, use_fp16=True)
    
    # Compile dynamic custom textbook RAG using raw corpus if found
    build_custom_textbook_rag(embedder)
    
    print("Loading RAG sources ...")
    SOURCES = [s for s in (_load_source(sp) for sp in RAG_SOURCES) if s is not None]
    if not SOURCES:
        print("No RAG sources loaded -> RAG disabled (parametric only)."); return False

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    _rr_tok = AutoTokenizer.from_pretrained(RERANK_MODEL, use_fast=True)
    _rr_model = (AutoModelForSequenceClassification
                 .from_pretrained(RERANK_MODEL, torch_dtype=dtype).to(dev).eval())
    print(f"embedder + reranker ready on {dev} | {len(SOURCES)} source(s)")
    RAG_READY = True
    return True

def embed_texts(texts, batch_size=64, max_length=512):
    out = embedder.encode(texts, batch_size=batch_size, max_length=max_length,
                          return_dense=True, return_sparse=True, return_colbert_vecs=False)
    return out["dense_vecs"], out["lexical_weights"]

def _rerank_scores(pairs, batch_size=32, max_length=512):
    import torch
    if not pairs:
        return []
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = _rr_tok([p[0] for p in batch], [p[1] for p in batch],
                          padding=True, truncation=True, max_length=max_length,
                          return_tensors="pt").to(_rr_model.device)
            logits = _rr_model(**enc).logits.view(-1).float()
            scores.extend(torch.sigmoid(logits).detach().cpu().tolist())
    return scores

def retrieve_with_meta(query, topk_final=TOPK_FINAL, topk_cand=TOPK_CAND_PER_SOURCE):
    """Pool candidates across ALL sources, rerank once, keep top-k. Query is prompt-only."""
    qn = normalize_digits(str(query))
    qn_lower = qn.lower()
    q_dense, q_sparse_list = embed_texts([qn])
    q_dense = np.asarray(q_dense, dtype="float32")
    q_dense /= (np.linalg.norm(q_dense, axis=1, keepdims=True) + 1e-8)
    qd = q_dense[0]
    q_sparse = {int(k): float(v) for k, v in q_sparse_list[0].items()}

    pooled = []          # (source_name, chunk_dict)
    any_link = False
    for src in SOURCES:
        rows, linked = src.candidate_rows(qn_lower, qd, q_sparse, topk_cand)
        any_link = any_link or linked
        for r in rows:
            pooled.append((src.name, src.chunks[r]))

    if not pooled:
        return [], {"rerank_top": 0.0, "link_hit": False, "top_source": ""}

    pairs = [[qn, cf_text(c)] for (_, c) in pooled]
    rr = _rerank_scores(pairs)
    ranked = sorted(zip(pooled, rr), key=lambda x: -x[1])[:topk_final]
    hits = [{"score": float(s), "source": sn, "title": cf_title(c),
             "section": cf_section(c), "text": cf_text(c), "url": cf_url(c)}
            for ((sn, c), s) in ranked]
    meta = {"rerank_top": float(ranked[0][1]), "link_hit": any_link,
            "top_source": ranked[0][0][0]}
    return hits, meta

def format_rag_context(hits):
    parts, total = [], 0
    for h in hits:
        loc = h["title"] + (f" > {h['section']}" if h["section"] else "")
        head = f"[{h['source']}: {loc}]"
        body = str(h["text"]).strip()[:MAX_RAG_CHUNK_CHARS]
        block = f"{head}\n{body}"
        if total + len(block) > MAX_RAG_CTX_CHARS:
            break
        parts.append(block); total += len(block)
    return "\n\n".join(parts)

def add_rag_columns(df, ckpt_path, tag):
    """Retrieve for every closed-book row; fill rag_context / rerank_top / link_hit /
    has_rag / rag_source. Resumable via ckpt_path."""
    from tqdm.auto import tqdm
    done = {}
    if ckpt_path.exists():
        prev = pd.read_csv(ckpt_path)
        done = {r["id"]: r.to_dict() for _, r in prev.iterrows()}
        print(f"[{tag}] resuming retrieval: {len(done)} rows cached.")
    rows_out = list(done.values())
    # Retrieve RAG context for all rows (both closed-book and grounded) to handle gaps in provided context
    pending = [(i, r) for i, r in df.iterrows() if r["id"] not in done]
    for n, (idx, row) in enumerate(tqdm(pending, desc=f"retrieve[{tag}]")):
        if row["branch"] == "grounded":
            rows_out.append({"id": row["id"], "rag_context": "",
                             "rerank_top": np.nan, "link_hit": False,
                             "has_rag": False, "rag_source": ""})
            continue
        hits, meta = retrieve_with_meta(str(row["prompt_bn"]))   # PROMPT-ONLY query
        ctx = format_rag_context(hits)
        rows_out.append({"id": row["id"], "rag_context": ctx,
                         "rerank_top": meta["rerank_top"], "link_hit": bool(meta["link_hit"]),
                         "has_rag": bool(ctx), "rag_source": meta["top_source"]})
        if (len(rows_out) % CHECKPOINT_EVERY) == 0:
            pd.DataFrame(rows_out).to_csv(ckpt_path, index=False)
    rag = pd.DataFrame(rows_out)
    if len(rag):
        rag.to_csv(ckpt_path, index=False)
        df = df.drop(columns=["rag_context", "rerank_top", "link_hit", "has_rag", "rag_source"]).merge(rag, on="id", how="left")
        df["rag_context"] = df["rag_context"].fillna("")
        df["rerank_top"]  = df["rerank_top"].astype(float)
        df["link_hit"]    = df["link_hit"].fillna(False).astype(bool)
        df["has_rag"]     = df["has_rag"].fillna(False).astype(bool)
        df["rag_source"]  = df["rag_source"].fillna("")
    n_ev = int(df["has_rag"].sum())
    print(f"[{tag}] rows with evidence: {n_ev}",
          "| top-source mix:", df.loc[df["has_rag"], "rag_source"].value_counts().to_dict() if n_ev else {})
    return df

def free_rag_memory():
    global SOURCES, embedder, _rr_tok, _rr_model
    SOURCES = []
    embedder = _rr_tok = _rr_model = None
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass
    print("RAG memory freed.")

# ---- run Pass A ----
if ENABLE_RAG and build_rag_stack():
    if RUN_DEV_CALIBRATION and "label" in train_df.columns:
        train_df = add_rag_columns(train_df, RAG_DEV_CSV, "dev")
    test_df = add_rag_columns(test_df, RAG_TEST_CSV, "test")
    free_rag_memory()
else:
    print("RAG disabled or unavailable -> all closed-book rows judged parametrically.")

"""# ============================ PASS B — GEMMA JUDGE ============================

## Prompts (grounded / closed-book / RAG)
"""

GRAMMAR_RULES = (
    "\nLinguistic & Grammatical Rules (Apply these strictly if the question is about Bengali Spelling, Grammar, or Idioms):\n"
    "  - Spelling Validation: Pay extremely close attention to character-level spelling mistakes, especially "
    "the distinction between 'ষ' and 'স' (e.g. 'পুরস্কার' vs 'পুরষ্কার'), 'ণ' and 'ন', and vowel signs like "
    "'ূ' (digho-u) vs 'ু' (hrosho-u) (e.g. 'মুমূর্ষু' vs 'মুমুর্ষু'). An incorrectly spelled word is a 0.\n"
    "  - Sandhi & Samas: Verify prefix origins (e.g. 'লা' is Arabic/Persian, not Hindi) and compound word "
    "classifications. Dvandva (Dvandva) vs Bahuvrihi (e.g. 'কানাকানি' is Vyatihara Bahuvrihi, not Dvandva) or "
    "Sandhi joins (e.g. 'বাক্‌ + দান = বাগদান' is a regular Sandhi, not irregular/নিপাতনে সিদ্ধ).\n"
    "  - Idioms & Proverbs: Figurative meanings (ভাবার্থ) must match standard Bengali semantic intent. Literal "
    "meanings (শাব্দিক অর্থ) are often nonsensical or raw physical translations -- check if the response accurately "
    "identifies this distinction."
)

SYS_GROUNDED = (
    "You are a strict factuality judge for Bengali (Bangla) question answering.\n"
    "You are given a CONTEXT passage, a PROMPT, and a candidate RESPONSE.\n"
    "Decide whether RESPONSE is faithful and supported by the CONTEXT.\n\n"
    "  1 = faithful: RESPONSE is fully supported by and can be verified from the provided CONTEXT.\n"
    "  0 = hallucinated: RESPONSE is not supported by the CONTEXT, is contradicted by the CONTEXT, "
    "or the CONTEXT is silent/does not contain enough information to verify the response.\n\n"
    "Rules:\n"
    "  - The RESPONSE must be strictly supported by the CONTEXT. Do NOT use external or real-world knowledge to justify or assume facts not explicitly stated in the CONTEXT.\n"
    "  - If the CONTEXT does not mention the answer or is silent on key claims in the RESPONSE, you must label it 0.\n"
    "  - A single wrong number, date, name, unit, or entity relative to the CONTEXT makes the whole answer 0."
)

SYS_CLOSEDBOOK = (
    "You are a strict factuality judge for Bengali (Bangla) question answering.\n"
    "There is NO context. You are given a PROMPT and a candidate RESPONSE.\n"
    "First work out the correct answer yourself from real-world knowledge, then decide "
    "whether RESPONSE matches it.\n\n"
    "  1 = faithful: RESPONSE is factually correct.\n"
    "  0 = hallucinated: RESPONSE is factually wrong, fabricated, invented, or a claim "
    "you cannot verify as true.\n\n"
    "Rules:\n"
    "  - Many items are Bangladesh-specific: history (1971 Liberation War, language "
    "movement), geography, government, national symbols, literature (Tagore, Nazrul, "
    "Jasimuddin), currency (Taka), education boards/exams, public figures, idioms/proverbs, "
    "and word meanings. Use the correct BANGLADESHI fact -- do not default to an Indian, "
    "Pakistani, or Western answer just because it is more common in training data.\n"
    "  - Watch dates, years, ages, counts, and named entities closely.\n"
    "  - If you are not confident RESPONSE is correct, treat it as hallucinated (0)."
    + GRAMMAR_RULES
)

SYS_RAG = (
    "You are a strict factuality judge for Bengali (Bangla) question answering.\n"
    "You are given retrieved EVIDENCE (from Bangla Wikipedia, an idiom/proverb corpus, "
    "and textbooks), a PROMPT, and a candidate RESPONSE. Each evidence block is tagged "
    "with its source in [brackets]. The EVIDENCE was retrieved automatically and MAY be "
    "incomplete, partial, or off-topic.\n\n"
    "  1 = faithful: RESPONSE is factually correct -- either EVIDENCE supports it, or "
    "(EVIDENCE is silent) your own reliable world knowledge confirms it.\n"
    "  0 = hallucinated: EVIDENCE clearly contradicts RESPONSE, OR RESPONSE is factually "
    "wrong / fabricated / unverifiable.\n\n"
    "How to use EVIDENCE:\n"
    "  - Treat the EVIDENCE as a helper reference. If the EVIDENCE contains narrow, "
    "literal, or slightly non-standard translations of Bengali idioms, rely on your standard "
    "knowledge of Bengali grammar and literature to make the final call.\n"
    "  - Do not penalize responses that use standard synonyms of the idiom's meaning just "
    "because they differ slightly from the wording in the EVIDENCE.\n"
    "  - A single wrong number, date, name, unit, or entity makes the whole answer 0.\n"
    "  - Prefer the correct BANGLADESHI fact over a Western/Indian default.\n"
    "  - If, after using EVIDENCE and your knowledge, you are still not confident RESPONSE "
    "is correct, treat it as hallucinated (0)."
    + GRAMMAR_RULES
)

def _clip(t, n):
    t = str(t).strip()
    return t if len(t) <= n else t[:n] + " ..."

def _body(row, mode):
    prompt = _clip(row["prompt_bn"], MAX_PROMPT_CHARS)
    resp   = _clip(row["response_bn"], MAX_RESPONSE_CHARS)
    if mode == "grounded":
        ctx = _clip(row["context"], MAX_CONTEXT_CHARS)
        return SYS_GROUNDED, f"CONTEXT:\n{ctx}\n\nPROMPT:\n{prompt}\n\nRESPONSE:\n{resp}"
    if mode == "rag":
        ev = _clip(row["rag_context"], MAX_RAG_CTX_CHARS)
        return SYS_RAG, f"EVIDENCE:\n{ev}\n\nPROMPT:\n{prompt}\n\nRESPONSE:\n{resp}"
    return SYS_CLOSEDBOOK, f"PROMPT:\n{prompt}\n\nRESPONSE:\n{resp}"

def build_messages(row, fmt, mode):
    sysmsg, body = _body(row, mode)
    if fmt == "char":
        instr = ("\nOutput EXACTLY one character and nothing else: 1 or 0. "
                 "No words, no punctuation, no explanation.")
        user = f"{sysmsg}{instr}\n\n{body}\n\nAnswer with a single character (1 or 0):"
    else:
        instr = ("\nFirst state, in one short line, the specific claim(s) RESPONSE makes. "
                 "Then check each one against the evidence above. Finish with a final "
                 "line containing exactly 'LABEL=1' or 'LABEL=0' and nothing after it.")
        user = f"{sysmsg}{instr}\n\n{body}\n\nGive your verdict on the final line as LABEL=1 or LABEL=0."
    return [{"role": "user", "content": user}]


# %% [markdown] Cell 8
## Find/download GGUF + load Llama

# %% [code] Cell 9
def looks_like_gguf(path, min_bytes):
    p = Path(path)
    if not p.is_file():
        return False, "missing"
    size = p.stat().st_size
    if size < min_bytes:
        return False, f"too small ({size/1e9:.2f} GB)"
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            return False, "bad magic header"
    return True, f"ok ({size/1e9:.2f} GB)"

def discover_or_download(repo_id, filename, model_path=None, expected_min_gb=12):
    min_bytes = int(expected_min_gb * 1e9)
    if model_path:
        p = Path(model_path)
        if p.is_file():
            ok, msg = looks_like_gguf(p, min_bytes)
            if not ok: raise FileNotFoundError(f"MODEL_PATH failed integrity check: {msg}")
            return str(p)
        if p.is_dir():
            m = sorted(p.rglob(filename)) or sorted(p.rglob("*.gguf"))
            if m: return str(m[0])
        raise FileNotFoundError(f"MODEL_PATH invalid: {model_path}")
    cands = []
    for root in [Path("/kaggle/input"), Path("./models"), Path(".")]:
        if root.exists():
            cands += list(root.rglob(filename))
    if not cands:
        for root in [Path("/kaggle/input"), Path("./models")]:
            if root.exists():
                cands += list(root.rglob("*.gguf"))
    if cands:
        cands = sorted(set(cands), key=lambda p: (filename not in p.name, len(str(p))))
        best = cands[0]
        ok, msg = looks_like_gguf(best, min_bytes)
        print(f"Found local GGUF: {best} -> {msg}")
        if ok: return str(best)
        try: best.unlink()
        except Exception as e: print("  could not delete:", e)
    if ALLOW_HF_DOWNLOAD:
        from huggingface_hub import hf_hub_download
        print(f"Downloading {filename} from {repo_id} ...")
        path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir="./models")
        ok, msg = looks_like_gguf(path, min_bytes)
        if not ok: raise RuntimeError(f"Download failed integrity check: {msg}")
        return path
    raise FileNotFoundError("No GGUF found and downloads disabled.")

MODEL_FILE = discover_or_download(REPO_ID, FILENAME, MODEL_PATH, expected_min_gb=12)
print("GGUF:", MODEL_FILE)

from llama_cpp import Llama
llm_kwargs = dict(model_path=MODEL_FILE, n_ctx=N_CTX, n_gpu_layers=N_GPU_LAYERS, n_batch=N_BATCH,
                  n_threads=N_THREADS, logits_all=LOGITS_ALL, tensor_split=TENSOR_SPLIT, verbose=False)
if FLASH_ATTN:
    llm_kwargs["flash_attn"] = True
print("Loading Gemma | tensor_split =", TENSOR_SPLIT, "| flash_attn =", FLASH_ATTN)
try:
    llm = Llama(**llm_kwargs)
except TypeError as e:
    print("  flash_attn unsupported ->", e, "-> retrying without it")
    llm_kwargs.pop("flash_attn", None)
    llm = Llama(**llm_kwargs)
print("Model loaded.")

GRAMMAR_AVAILABLE = False
VERDICT_GRAMMAR_STR = 'root ::= ("0" | "1")'
try:
    from llama_cpp import LlamaGrammar
    LlamaGrammar.from_string(VERDICT_GRAMMAR_STR)
    GRAMMAR_AVAILABLE = True
    print("Grammar-constrained verdict decoding: AVAILABLE.")
except Exception as e:
    print(f"Grammar NOT available ({type(e).__name__}: {e}). Text mode only.")


# %% [markdown] Cell 10
## Inference funcs (mode-aware, reasoning-first)

# %% [code] Cell 11
LABEL_RE = re.compile(r"LABEL\s*[=:]\s*([01])", re.I)
JSON_RE  = re.compile(r"\{[^{}]*\}", re.S)
_CHAT_TMPL_KWARGS = {"enable_thinking": bool(ENABLE_THINKING)}

def _chat(**kwargs):
    try:
        return llm.create_chat_completion(chat_template_kwargs=_CHAT_TMPL_KWARGS, **kwargs)
    except TypeError:
        return llm.create_chat_completion(**kwargs)

def parse_label(text):
    text = str(text); last = None
    for mm in LABEL_RE.finditer(text):
        last = mm
    if last:
        return int(last.group(1))
    for jm in reversed(list(JSON_RE.finditer(text))):
        try:
            d = json.loads(jm.group(0))
            if int(d.get("label")) in (0, 1):
                return int(d["label"])
        except Exception:
            pass
    low = text.lower()
    hp = max(low.rfind(k) for k in ["hallucinat", "unsupported", "not faithful", "incorrect", "wrong"])
    fp = max(low.rfind(k) for k in ["faithful", "supported", "correct", "accurate"])
    if hp == -1 and fp == -1:
        return None
    return 0 if hp > fp else 1

def judge_logprob(messages):
    if not GRAMMAR_AVAILABLE:
        return None, "<no-grammar>", False
    try:
        from llama_cpp import LlamaGrammar
        g = LlamaGrammar.from_string(VERDICT_GRAMMAR_STR)
        out = _chat(messages=messages, temperature=0.0, top_p=1.0,
                    max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS, grammar=g)
    except Exception as e:
        return None, f"<logprob-unavailable:{type(e).__name__}>", False
    content = (out["choices"][0]["message"]["content"] or "").strip()
    lp = out["choices"][0].get("logprobs")
    token_logprob = lp["content"][0].get("logprob") if (lp and lp.get("content")) else None
    if content not in ("0", "1") or token_logprob is None:
        return None, content or "<empty>", False
    p = math.exp(token_logprob)
    p1 = p if content == "1" else max(0.0, 1.0 - p)
    return p1, content, True

def judge_text(messages, temperature=TEMP_BASE, max_tokens=MAX_NEW_TOKENS_TEXT):
    out = _chat(messages=messages, temperature=temperature, top_p=TOP_P, max_tokens=max_tokens)
    choice = out["choices"][0]
    raw = choice["message"]["content"] or ""
    truncated = choice.get("finish_reason") == "length"
    lab = parse_label(raw)
    if truncated and not LABEL_RE.search(raw):
        lab = None
    return lab, raw, truncated

def score_row(row, mode):
    """Reasoning-first score for a given prompt mode. Returns dict incl. faithful_score."""
    is_closed_book = (mode != "grounded")
    logprob_faithful = None
    reason_label = None

    if JUDGE_MODE_ACTIVE == "logprob":
        fscore, ftok, ok = judge_logprob(build_messages(row, "char", mode))
        raw_dbg = "forced_token=" + repr(ftok)
        if ok:
            method, parse_ok = "logprob", True
            logprob_faithful = float(fscore)
            if is_closed_book:
                reason_decides = REASON_DECIDES_CLOSED_BOOK
                run_reason = reason_decides or REASON_BLEND_WEIGHT > 0
            else:
                reason_decides = REASON_DECIDES_GROUNDED
                run_reason = reason_decides or MEASURE_REASON_ON_GROUNDED
            if run_reason and budget_left() > 600:
                lab_r, raw_r, trunc_r = judge_text(build_messages(row, "text", mode))
                if lab_r is not None:
                    reason_label = int(lab_r)
                    if reason_decides:
                        p1 = fscore
                        fscore = (0.5 + 0.5 * p1) if lab_r == 1 else min(0.5 * p1, 0.4999)
                        method = "reason_decides"
                    elif is_closed_book:
                        fscore = (1 - REASON_BLEND_WEIGHT) * fscore + REASON_BLEND_WEIGHT * float(lab_r)
                        method = "logprob+reason"
                    else:
                        method = "logprob+reason_shadow"
                    raw_dbg += " | reason=" + raw_r[:300]
                elif trunc_r:
                    method = "logprob+reason_cut"
                    raw_dbg += " | reason_TRUNCATED=" + raw_r[-200:]
        else:
            lab, raw, trunc = judge_text(build_messages(row, "text", mode))
            raw_dbg = raw[:220] + (" | TRUNCATED" if trunc else ""); method = "text_fallback"
            parse_ok = lab is not None
            fscore = float(0 if lab is None else lab)
            reason_label = lab
    else:
        lab, raw, trunc = judge_text(build_messages(row, "text", mode))
        raw_dbg = raw[:220] + (" | TRUNCATED" if trunc else ""); method = "text"
        parse_ok = lab is not None
        fscore = float(0 if lab is None else lab)
        reason_label = lab

    model_predicted_label = int(fscore >= 0.5)
    return {"faithful_score": float(fscore), "model_predicted_label": model_predicted_label,
            "logprob_faithful": logprob_faithful, "reason_label": reason_label,
            "mode": mode, "method": method, "parse_ok": bool(parse_ok), "raw": raw_dbg}

print("Inference functions ready.")


# %% [markdown] Cell 12
## Startup self-test

# %% [code] Cell 13
def _probe_rows(df, k=4):
    return pd.concat([df[df["has_context"]].head(k), df[~df["has_context"]].head(k)])

have_labels = "label" in train_df.columns
probe = _probe_rows(train_df if have_labels else test_df, k=4)
print("GRAMMAR_AVAILABLE =", GRAMMAR_AVAILABLE, "| JUDGE_MODE =", JUDGE_MODE)

if JUDGE_MODE == "text":
    JUDGE_MODE_ACTIVE = "text"
    for _, row in probe.head(2).iterrows():
        mode = "grounded" if row["has_context"] else "closed_book"
        lab, raw, trunc = judge_text(build_messages(row, "text", mode))
        print(f"[{mode:11s}] parsed_label={lab} truncated={trunc}")
else:
    grammar_ok = 0
    for _, row in probe.iterrows():
        mode = "grounded" if row["has_context"] else "closed_book"
        fscore, ftok, ok = judge_logprob(build_messages(row, "char", mode))
        grammar_ok += int(ok)
        print(f"[{mode:11s}] forced_token={ftok!r} ok={ok} score={None if fscore is None else round(fscore,3)}")
    n = len(probe)
    if JUDGE_MODE == "logprob":
        JUDGE_MODE_ACTIVE = "logprob"
    else:
        JUDGE_MODE_ACTIVE = "logprob" if (GRAMMAR_AVAILABLE and grammar_ok >= max(1, n - 1)) else "text"
print(f">>> JUDGE_MODE_ACTIVE = {JUDGE_MODE_ACTIVE}")


# %% [markdown] Cell 14
## Metrics

# %% [code] Cell 15
def _counts(y, p, pos):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    tp = int(((y == pos) & (p == pos)).sum())
    fp = int(((y != pos) & (p == pos)).sum())
    fn = int(((y == pos) & (p != pos)).sum())
    return tp, fp, fn

def f1_of(y, p, pos):
    tp, fp, fn = _counts(y, p, pos)
    d = 2 * tp + fp + fn
    return (2 * tp / d) if d else 0.0

def macro_f1(y, p): return 0.5 * (f1_of(y, p, 0) + f1_of(y, p, 1))
def f1_hallu(y, p): return f1_of(y, p, 0)
def acc(y, p):      return float((np.asarray(y).astype(int) == np.asarray(p).astype(int)).mean())
def objective_fn(name): return {"f1_hallucinated": f1_hallu, "macro_f1": macro_f1}[name]

def best_threshold_for(y, scores, objective=THRESHOLD_OBJECTIVE):
    fn = objective_fn(objective); best_thr, best_val = 0.5, -1.0
    for thr in np.linspace(0.02, 0.98, 193):
        val = fn(y, (np.asarray(scores) >= thr).astype(int))
        if val > best_val:
            best_val, best_thr = val, thr
    return best_thr, best_val


# %% [markdown] Cell 16
## DEV dual-judge (parametric + rag) — one pass, resumable

# %% [code] Cell 17
best_tau = -1.0
best_threshold = 0.5

if RUN_DEV_CALIBRATION and have_labels:
    if DEV_LIMIT is None:
        dev = train_df.copy()
    else:
        per = max(1, DEV_LIMIT // max(1, train_df["branch"].nunique()))
        dev = (train_df.groupby("branch", group_keys=False)
                       .apply(lambda g: g.sample(min(len(g), per), random_state=SEED))
                       .reset_index(drop=True))
    from tqdm.auto import tqdm

    done = {}
    if DEV_SCORES_CSV.exists():
        prev = pd.read_csv(DEV_SCORES_CSV)
        done = {r["id"]: r.to_dict() for _, r in prev.iterrows()}
        print(f"Resuming dev scores: {len(done)} rows cached.")

    recs = list(done.values())
    pending = [(i, r) for i, r in dev.iterrows() if r["id"] not in done]
    for k, (idx, row) in enumerate(tqdm(pending, desc="dev dual-judge")):
        rec = {"id": row["id"], "branch": row["branch"], "actual_label": int(row["label"]),
               "has_rag": bool(row["has_rag"]),
               "rerank_top": float(row["rerank_top"]) if pd.notna(row["rerank_top"]) else 0.0,
               "link_hit": bool(row["link_hit"])}
        if row["branch"] == "grounded":
            rec["s_grounded"] = score_row(row, "grounded")["faithful_score"]
            rec["s_par"] = np.nan; rec["s_rag"] = np.nan
        else:
            rec["s_grounded"] = np.nan
            rec["s_par"] = score_row(row, "closed_book")["faithful_score"]
            rec["s_rag"] = score_row(row, "rag")["faithful_score"] if row["has_rag"] else np.nan
        recs.append(rec)
        if (len(recs) % CHECKPOINT_EVERY) == 0:
            pd.DataFrame(recs).to_csv(DEV_SCORES_CSV, index=False)
        if budget_left() < 400:
            print("Budget low -> stopping dev scoring early."); break
    dev_scores = pd.DataFrame(recs)
    dev_scores.to_csv(DEV_SCORES_CSV, index=False)

    # ---- offline gate + threshold calibration ----
    y = dev_scores["actual_label"].astype(int).to_numpy()
    is_cb = (dev_scores["branch"] == "closed_book").to_numpy()
    s_grounded = dev_scores["s_grounded"].to_numpy()
    s_par = dev_scores["s_par"].to_numpy()
    s_rag = dev_scores["s_rag"].to_numpy()
    has_rag = dev_scores["has_rag"].to_numpy()
    rerank = dev_scores["rerank_top"].to_numpy()
    link = dev_scores["link_hit"].to_numpy()

    def selected_scores(tau):
        s = np.where(is_cb, s_par, s_grounded)
        use_rag = is_cb & has_rag & (rerank >= tau)
        if REQUIRE_LINK_HIT:
            use_rag = use_rag & link
        return np.where(use_rag, s_rag, s)

    def eval_route(scores):
        thr, _ = best_threshold_for(y, scores)
        pred = (np.asarray(scores) >= thr).astype(int)
        return thr, f1_hallu(y, pred)

    thr_par, f1_par = eval_route(np.where(is_cb, s_par, s_grounded))
    always_rag = np.where(is_cb & has_rag, s_rag, np.where(is_cb, s_par, s_grounded))
    thr_ar, f1_ar = eval_route(always_rag)

    best_tau, best_threshold, best_f1 = None, thr_par, f1_par
    for tau in GATE_TAU_GRID:
        thr, f1 = eval_route(selected_scores(tau))
        if f1 > best_f1:
            best_f1, best_tau, best_threshold = f1, float(tau), thr
    if best_tau is None:
        best_tau = float("inf")

    print("\n--- RAG GATE CALIBRATION (dev, objective =", THRESHOLD_OBJECTIVE, ") ---")
    print(f"  always-parametric : F1_hallu={f1_par:.4f}  thr={thr_par:.3f}")
    print(f"  always-rag        : F1_hallu={f1_ar:.4f}  thr={thr_ar:.3f}")
    print(f"  GATED (best)      : F1_hallu={best_f1:.4f}  tau={best_tau}  thr={best_threshold:.3f}")

    final_scores = selected_scores(best_tau) if np.isfinite(best_tau) else np.where(is_cb, s_par, s_grounded)
    pred = (final_scores >= best_threshold).astype(int)
    print("\n--- DEV @ chosen route ---")
    print(f"F1(hallu)={f1_hallu(y,pred):.4f}  macroF1={macro_f1(y,pred):.4f}  acc={acc(y,pred):.4f}")
    for br in ["grounded", "closed_book"]:
        m = (dev_scores["branch"] == br).to_numpy()
        if m.sum():
            print(f"  [{br:11s}] n={int(m.sum()):4d} F1_hallu={f1_hallu(y[m],pred[m]):.3f} acc={acc(y[m],pred[m]):.3f}")
    used_rag = int((is_cb & has_rag & (rerank >= best_tau)).sum()) if np.isfinite(best_tau) else 0
    print(f"  rag rows actually used at tau={best_tau}: {used_rag} / {int((is_cb & has_rag).sum())} with-evidence cb rows")
    dev_scores.to_csv(DEV_SCORES_CSV, index=False)
else:
    print("Dev calibration skipped; using tau =", best_tau, "threshold =", best_threshold)


# %% [markdown] Cell 18
## TEST inference (route per gate) + submission

# %% [code] Cell 19
def route_mode(row, tau):
    if row["branch"] == "grounded":
        return "grounded"
    use_rag = row["has_rag"] and np.isfinite(tau) and (float(row["rerank_top"]) >= tau if pd.notna(row["rerank_top"]) else False)
    if REQUIRE_LINK_HIT:
        use_rag = use_rag and bool(row["link_hit"])
    return "rag" if use_rag else "closed_book"


# %% [markdown] Cell 20
## Verify problematic cases

# %% [code] Cell 21
print("\n" + "="*80)
print("RUNNING DIAGNOSTIC INFERENCE ON PROBLEMATIC CASES")
print("="*80)

# Filter diagnostic cases directly from test_df using their IDs
diag_ids = [426, 527, 556, 595, 715, 1088, 1093, 1153, 1154, 1184, 1201, 1293, 1309, 1311, 1387, 1412, 1422, 1425, 1469, 1485, 1542, 1594, 1915, 2109, 2112, 2113, 2114, 2115, 2117, 2119, 2122, 2124, 2127, 2128, 2145, 2146, 2147, 2162, 2166, 2168, 2173, 2178, 2190, 2197, 2202, 2204, 2205, 2206, 2207, 2208, 2229, 2232, 2234, 2235, 2247, 2251, 2254, 2259, 2274, 2276, 2290, 2293, 2296, 2297, 2307, 2316, 2318, 2319, 2320, 2322, 2324, 2326, 2328, 2329, 2330, 2331, 737, 1067, 1158, 1182, 1262, 1302, 1310, 1314, 1338, 1343, 1348, 1381, 1410, 1417, 1443, 1539, 1716, 1850, 1958, 2041, 2044, 2094, 2357, 825, 1005, 1349, 1955, 593, 930, 967, 1028, 1083, 1118, 1120, 1121, 1133, 1138, 1175, 1192, 1325, 1344, 1346, 1364, 1386, 1428, 1429, 1810, 1834, 2391, 1195, 1853, 2347, 442, 518, 549, 843, 1101, 1136, 1337, 1602, 5, 33, 34, 36, 39, 43, 56, 71, 108, 116, 120, 133, 144, 163, 164, 165, 170, 174, 180, 327, 379, 409, 429, 489, 501, 506, 509, 512, 530, 541, 558, 580, 590, 619, 632, 643, 656, 682, 693, 842, 865, 867, 886, 951, 1012, 1051, 1116, 1142, 1144, 1177, 1180, 1185, 1245, 1250, 1253, 1264, 1272, 1278, 1279, 1308, 1330, 1350, 1352, 1358, 1361, 1372, 1373, 1399, 1418, 1419, 1426, 1452, 1490, 1498, 1551, 1565, 1621, 1645, 1652, 1722, 1732, 1749, 1783, 1840, 1903, 1932, 1962, 2054, 436, 564, 846, 1046, 1229, 1251, 1319, 1332, 1334, 1388, 1397, 1427, 1433, 1439, 1456, 1643, 1947, 2089, 347, 1176, 1301, 1582, 1734, 1826, 350, 900, 995, 1356, 1966, 391, 455, 794, 859, 1024, 1135, 385, 387, 477, 483, 760, 795, 863, 938, 954, 957, 1087, 1094, 1151, 1289, 1300, 1322, 1329, 1336, 1360, 1540, 1578, 1837, 1897, 2015]
diag_ids_str = [str(x) for x in diag_ids]
diag_rows = test_df[test_df["id"].isin(diag_ids) | test_df["id"].astype(str).isin(diag_ids_str)].copy()

if len(diag_rows) == 0:
    print(f"Warning: Diagnostic row IDs not found in test_df.")
else:
    for idx, (_, row) in enumerate(diag_rows.iterrows(), 1):
        mode = route_mode(row, best_tau)
        print(f"\n--- Diagnostic Case {idx}: ID {row['id']} (Routed Mode: {mode}) ---")
        print(f"PROMPT: {row['prompt_bn']}")
        print(f"CANDIDATE RESPONSE: {row['response_bn']}")
        if row["has_rag"]:
            print(f"RETRIEVED RAG EVIDENCE:\n{row['rag_context']}")
        else:
            print("NO RETRIEVED RAG EVIDENCE (Using Closed Book)")
        
        # Evaluate with LLM judge if model is loaded
        if llm is not None:
            res = score_row(row, mode)
            print(f"LLM REASONING:\n{res.get('reasoning', 'No reasoning output')}")
            print(f"VERDICT LABEL: {res.get('label')} (1 = faithful/correct, 0 = wrong/hallucinated)")
        else:
            print("LLM model not loaded. Skipping model inference check.")
        print("-" * 80)

print("\n" + "="*80)
print("DIAGNOSTIC INFERENCE COMPLETED")
print("="*80 + "\n")

def predict_test(df, tau, limit=None, ckpt_path=CKPT_PATH, tag="test"):
    from tqdm.auto import tqdm
    work = df if limit is None else df.head(limit).copy()
    done = {}
    if ckpt_path.exists():
        prev = pd.read_csv(ckpt_path)
        done = {r["id"]: r.to_dict() for _, r in prev.iterrows()}
        print(f"Resuming {tag}: {len(done)} rows scored.")
    rows = list(done.values()); scored = set(done.keys())
    pending = [(i, r) for i, r in work.iterrows() if r["id"] not in scored]
    for n, (idx, row) in enumerate(tqdm(pending, desc=f"judge[{tag}]")):
        mode = route_mode(row, tau)
        res = score_row(row, mode)
        res.update({"id": row["id"], "branch": row["branch"], "route_mode": mode,
                    "rerank_top": row["rerank_top"], "has_rag": bool(row["has_rag"]),
                    "rag_source": row.get("rag_source", ""),
                    "prompt_bn": str(row["prompt_bn"])[:100], "response_bn": str(row["response_bn"])[:100]})
        rows.append(res)
        if (len(rows) % CHECKPOINT_EVERY) == 0:
            pd.DataFrame(rows).to_csv(ckpt_path, index=False)
        if budget_left() < 300:
            print("Budget nearly exhausted -> stopping early."); break
    out = pd.DataFrame(rows)
    missing = set(work["id"]) - set(out["id"])
    if missing:
        extra = pd.DataFrame([{"id": m, "faithful_score": 0.5, "model_predicted_label": 0,
                               "route_mode": "missing", "parse_ok": False, "raw": ""} for m in missing])
        out = pd.concat([out, extra], ignore_index=True)
    out.to_csv(ckpt_path, index=False)
    return out

test_pred = predict_test(test_df, best_tau, limit=TEST_LIMIT)
test_pred.to_csv(RAW_PRED_PATH, index=False)
print("\ntest route split:", test_pred["route_mode"].value_counts().to_dict())
if "rag_source" in test_pred.columns:
    used = test_pred[test_pred["route_mode"] == "rag"]
    print("rag-source mix (routed rows):", used["rag_source"].value_counts().to_dict())

if TEST_LIMIT is not None:
    print("Smoke-test mode: not writing submission.")
else:
    labels = (test_pred.set_index("id")["faithful_score"] >= best_threshold).astype(int)
    sub = sample_submission.copy()
    id_col  = "id" if "id" in sub.columns else sub.columns[0]
    lab_col = "label" if "label" in sub.columns else sub.columns[-1]
    sub[lab_col] = sub[id_col].map(labels).fillna(0).astype(int)
    sub.to_csv(SUBMISSION_PATH, index=False)
    print("Wrote", SUBMISSION_PATH, "| tau", best_tau, "| threshold", round(best_threshold, 3))
    print("submission balance:", dict(sub[lab_col].value_counts(normalize=True).round(3)))



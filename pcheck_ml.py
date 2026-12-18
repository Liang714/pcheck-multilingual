"""P-Check multilingual stress test (no training, free GPU).

Question: how much does a personalized LLM judge lose when the user's past
conversations are not in English?

Pipeline (each stage is a CLI call so every model runs in its own process,
which frees the GPU cleanly and lets two GPUs work on halves in parallel):

  prepare   sample N PRISM test users, parse their histories
  translate translate histories EN -> KO / ZH / MS with NLLB-200
  backtranslate
            translate every translation back to English with NLLB and score
            it with chrF against the original (a reference-free estimate of
            translation quality, used for a sensitivity analysis)
  gp        Llama-3.1-8B writes each user's General Profile (GP) from the
            history in each language version
  checklist base Llama-3.2-3B writes a P-Check style checklist per test pair
  judge    Llama-3.1-8B judges each test pair in three ways:
            (a) plain 1-10 score per answer from the GP, also read as a
                G-Eval style probability-weighted score from token logprobs,
            (b) P-Check checklist scoring,
            (c) pairwise A/B choice, asked in both orders to cancel
                position bias (MT-Bench / FairEval style)
  eval      accuracy per language and setting, user-clustered bootstrap CIs,
            paired differences vs EN with exact McNemar tests and Holm
            correction, decision flip rates, QE-filtered sensitivity check

Only the user's history is translated. The test query and the two candidate
answers stay in English, so any accuracy change comes from the history
language alone.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
from collections import Counter, defaultdict

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

REPO = os.environ.get("PCHECK_REPO", "P-Check_")
OUT = os.environ.get("PCHECK_OUT", "out")
N_USERS = int(os.environ.get("PCHECK_N_USERS", "100"))
SEED = 42

LANGS = ["en", "ko", "zh", "ms"]
VERSIONS = LANGS + ["mixed", "cs"]
# "mixed": past conversation i is in MIX_CYCLE[i % 4], like a user who
# switches language between sessions.
MIX_CYCLE = ["en", "zh", "ms", "ko"]
# "cs": every conversation is bilingual. Conversation i pairs English with
# CS_PARTNERS[i % 3], and each sentence-level segment is in English or the
# partner language with probability CS_RATE (inter-sentential code-switching,
# deterministic per segment). It reuses the cached translations, so it costs
# no extra translation time.
CS_PARTNERS = ["zh", "ms", "ko"]
CS_RATE = 0.5
NLLB_CODES = {"ko": "kor_Hang", "zh": "zho_Hans", "ms": "zsm_Latn"}

NLLB_MODEL = "facebook/nllb-200-distilled-600M"
CHECKLIST_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
# 4-bit AWQ build of Llama-3.1-8B-Instruct: fits one 16 GB T4.
JUDGE_MODEL = os.environ.get("PCHECK_JUDGE", "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
# The profile (GP) writer. Separate from the judge so a second judge from another model family can
# score the SAME profiles: when one model writes the profile and also judges it, self-preference
# bias (Panickssery et al., NeurIPS 2024) can inflate agreement. Default: the same model as before.
GP_MODEL = os.environ.get("PCHECK_GP_MODEL", "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
# Suffix for the judge's output files and the results, so a second judge never overwrites the
# first: PCHECK_JUDGE=Qwen/Qwen2.5-7B-Instruct-AWQ PCHECK_JUDGE_TAG=_qwen python pcheck_ml.py judge
JUDGE_TAG = os.environ.get("PCHECK_JUDGE_TAG", "")
# The confirmatory test, fixed before any result is seen: pairwise judge with P(chosen) averaged
# over both orders. Its 5 language comparisons are Holm-corrected as one family; everything else
# is exploratory and corrected over all 25 tests together.
PRIMARY_SETTING = "pairwise_prob"

MAX_MODEL_LEN = 16384
GP_MAX_TOKENS = 1000
CHECKLIST_MAX_TOKENS = 2000
JUDGE_CK_MAX_TOKENS = 2500
JUDGE_PLAIN_MAX_TOKENS = 400
JUDGE_PAIR_MAX_TOKENS = 400
# Top-k log-probabilities kept at the score / choice token (vLLM's default cap is 20).
LOGPROBS_K = 20
N_BOOT = 2000
TEMPERATURE = 0.0  # the repo samples at 1.0; greedy keeps runs repeatable
CHUNK = 256  # prompts per vLLM call; results are saved after each chunk

GP_SYSTEM = "You are a helpful assistant."  # as in the repo's openai_async.py
CHECKLIST_SYSTEM = "You are a rigorous personalization checklist designer."  # repo
JUDGE_SYSTEM = ("You are a strict personalization verifier. Evaluate ONLY with the "
                "given inputs; do not use outside knowledge.")  # repo

# The trained P-Check model learned the output format from data. The base
# model has not, so the schema is spelled out.
CHECKLIST_SCHEMA_HINT = (
    "- Output format: return ONLY one JSON object, no other text, in this shape:\n"
    '  {"checklist": [{"evidence": "...", "facet": "...", "criterion": "...", '
    '"category": "Essential" | "Important" | "Optional"}, ...]}\n'
    "- Write the checklist in English.\n"
)

PLAIN_JUDGE_PROMPT = """##Task
Rate how well the [Candidate Model response] is personalized for this user, on a 1-10 scale. Use [User GP] and [Current User Query] to understand what this user wants. 10 = exactly what this user would prefer; 1 = clearly not what this user would prefer.

First give brief reasoning, then the score.

[User GP]: {GP}

[Current User Query]: {query}

[Candidate Model response]: {response}

Return ONLY a single JSON object with this shape (no extra text):
{"reasoning": "<brief reasoning>", "score": <1-10 score>}
[Verify Result] (Json format):"""

# Pairwise comparison, asked twice with the answers swapped (Zheng et al.,
# NeurIPS 2023; Wang et al., ACL 2024). Our own prompt, built from the same
# inputs as the plain judge.
PAIR_JUDGE_PROMPT = """##Task
Two assistants answered the same query from this user. Decide which response this user would prefer. Use [User GP] and [Current User Query] to understand what this user wants. Judge personalization fit, not length, and do not let the order of the responses affect your decision.

First give brief reasoning, then your choice.

[User GP]: {GP}

[Current User Query]: {query}

[Response A]: {response_a}

[Response B]: {response_b}

Return ONLY a single JSON object with this shape (no extra text):
{"reasoning": "<brief reasoning>", "preferred": "A" or "B"}
[Verify Result] (Json format):"""

# Where the decisive token sits in each judge's JSON output, and which values it may take.
SCORE_KEY_RE = re.compile(r'"score"\s*:\s*$')
CHOICE_KEY_RE = re.compile(r'"preferred"\s*:\s*"$')
SCORE_LABELS = [str(i) for i in range(1, 11)]
CHOICE_LABELS = ["A", "B"]


def p(*parts):
    return os.path.join(OUT, *parts)


def fill(template, **kw):
    """Replace {key} placeholders without touching other braces (JSON examples)."""
    return re.sub(r"\{(" + "|".join(map(re.escape, kw)) + r")\}",
                  lambda m: str(kw[m.group(1)]), template)


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_json(obj, path, **kw):
    """Write JSON atomically: a run killed mid-write (Kaggle's 12 h limit) never
    leaves a half-written cache behind, because the old file is replaced only
    once the new one is complete."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, **kw)
    os.replace(tmp, path)


def read_jsonl(pattern):
    """All rows of every file matching pattern.

    A process killed while appending can leave a cut-off last line. That line
    is skipped (and reported) so the run resumes and regenerates it, instead
    of every later stage failing on a JSON error.
    """
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f, encoding="utf-8") as fh:
            lines = [line for line in fh if line.strip()]
        for i, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise
                print(f"[warn] {f}: skipped a cut-off last line; it will be regenerated", flush=True)
    return rows


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# PRISM history parsing
# --------------------------------------------------------------------------

HIST_START = "[Interaction History of User]\n<previous interaction 1>:\n"
FOOTER_START = "[User’s General Profile] (GP) (Write only"
BLOCK_RE = re.compile(
    r"<previous interaction (\d+)>:\n\[User Query\]:(.*?)\n\n\[Chosen Model Response\]:(.*?)"
    r"\n\n\[Rejected Model Response\]:(.*?)\n\n(?=<previous interaction \d+>:\n|$)",
    re.S)


def parse_gp_input(model_input):
    """Split the repo's GP-generation prompt into header, interactions, footer."""
    h = model_input.index(HIST_START)
    f = model_input.index(FOOTER_START)
    header = model_input[:h] + "[Interaction History of User]\n"
    body = model_input[h + len("[Interaction History of User]\n"):f]
    footer = model_input[f:]
    # The body ends with "\n\n\n" + whatever padding; keep it exactly.
    m_end = re.search(r"\n*$", body)
    tail = body[m_end.start():]
    body_core = body[:m_end.start()] + "\n\n"
    inters = [{"query": q, "chosen": c, "reject": r}
              for _, q, c, r in BLOCK_RE.findall(body_core)]
    sep = tail[2:] if tail.startswith("\n\n") else tail
    return {"header": header, "interactions": inters, "sep": sep, "footer": footer}


def build_gp_input(parsed, interactions, start_index=1):
    blocks = []
    for k, it in enumerate(interactions):
        blocks.append(f"<previous interaction {k + start_index}>:\n[User Query]:{it['query']}\n\n"
                      f"[Chosen Model Response]:{it['chosen']}\n\n"
                      f"[Rejected Model Response]:{it['reject']}\n\n")
    return parsed["header"] + "".join(blocks) + parsed["sep"] + parsed["footer"]


# --------------------------------------------------------------------------
# Translation helpers
# --------------------------------------------------------------------------

LIST_PREFIX = re.compile(r"^(\s*(?:[-*•]|\d+[.)])\s+)")
MAX_SEG_CHARS = 600


def split_segments(text):
    """Split text into (kind, value) pieces: ('keep', s) stays, ('tr', s) is translated."""
    out = []
    lines = text.split("\n")
    for li, line in enumerate(lines):
        if li:
            out.append(("keep", "\n"))
        if not re.search(r"[A-Za-z]", line):
            if line:
                out.append(("keep", line))
            continue
        m = LIST_PREFIX.match(line)
        if m:
            out.append(("keep", m.group(1)))
            line = line[m.end():]
        lead = re.match(r"^\s*", line).group(0)
        if lead:
            out.append(("keep", lead))
            line = line[len(lead):]
        if len(line) <= MAX_SEG_CHARS:
            out.append(("tr", line))
            continue
        sents = re.split(r"(?<=[.!?])\s+", line)
        buf = ""
        for s in sents:
            if buf and len(buf) + 1 + len(s) > MAX_SEG_CHARS:
                out.append(("tr", buf))
                out.append(("keep", " "))
                buf = s
            else:
                buf = f"{buf} {s}" if buf else s
        if buf:
            out.append(("tr", buf))
    return out


def join_segments(pieces, lang, cache):
    joiner_space = lang in ("ms", "en")
    res = []
    for kind, s in pieces:
        if kind == "keep":
            # CJK text does not use spaces between sentence chunks.
            res.append(s if (s != " " or joiner_space) else "")
        else:
            res.append(cache[s])
    return "".join(res)


def segments_to_translate(texts):
    segs = set()
    for t in texts:
        segs.update(s for k, s in split_segments(t) if k == "tr")
    return sorted(segs)


def translate_interaction(it, lang, caches):
    if lang == "en":
        return dict(it)
    return {k: join_segments(split_segments(it[k]), lang, caches[lang]) for k in ("query", "chosen", "reject")}


def stable_unit(*parts):
    """A number in [0, 1) that depends only on parts: the same on every run and machine."""
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(1 << 48)


def codeswitch_text(text, partner, caches, conv_index, field, rate=CS_RATE):
    """Put each translatable segment of text in English or in the partner language.

    The choice is a deterministic coin flip per (conversation, field, segment),
    so every run builds the same history. Spaces between chunks are kept,
    because a switch point between a CJK and a Latin chunk needs one.
    """
    res = []
    k = 0
    for kind, s in split_segments(text):
        if kind == "keep":
            res.append(s)
            continue
        use_partner = stable_unit(SEED, conv_index, field, k, s) < rate
        res.append(caches[partner][s] if use_partner else s)
        k += 1
    return "".join(res)


def codeswitch_interaction(it, conv_index, caches):
    partner = CS_PARTNERS[conv_index % len(CS_PARTNERS)]
    return {k: codeswitch_text(it[k], partner, caches, conv_index, k) for k in ("query", "chosen", "reject")}


def version_interactions(interactions, version, caches):
    if version in LANGS:
        return [translate_interaction(it, version, caches) for it in interactions]
    if version == "cs":
        return [codeswitch_interaction(it, i, caches) for i, it in enumerate(interactions)]
    return [translate_interaction(it, MIX_CYCLE[i % len(MIX_CYCLE)], caches)
            for i, it in enumerate(interactions)]


# --------------------------------------------------------------------------
# Language detection (rough, script + stopwords; good enough to tell which
# language the model answered in)
# --------------------------------------------------------------------------

MS_WORDS = {"yang", "dan", "untuk", "dengan", "tidak", "ini", "itu", "adalah", "dalam", "pengguna", "lebih", "anda"}
EN_WORDS = {"the", "and", "to", "of", "with", "is", "that", "for", "user", "prefers", "more", "this"}


def detect_lang(text):
    if not text:
        return "empty"
    hangul = len(re.findall(r"[가-힣]", text))
    cjk = len(re.findall(r"[一-鿿]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    total = hangul + cjk + latin or 1
    if hangul / total > 0.2:
        return "ko"
    if cjk / total > 0.2:
        return "zh"
    words = re.findall(r"[a-z]+", text.lower())
    ms = sum(w in MS_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "ms" if ms > en else "en"


# --------------------------------------------------------------------------
# Scoring (uses the repo's own parser and weighted sum)
# --------------------------------------------------------------------------

def repo_eval():
    sys.path.insert(0, os.path.join(REPO, "src"))
    import eval as pc_eval  # noqa: E402  (the repo's src/eval.py)
    return pc_eval


def parse_checklist(raw, pc_eval):
    obj = pc_eval.parse_output_safely(raw)
    if isinstance(obj, dict) and isinstance(obj.get("checklist"), list):
        items = [c for c in obj["checklist"] if isinstance(c, dict) and c.get("criterion")]
        return items or None
    if isinstance(obj, dict) and isinstance(obj.get("results"), list):  # bare array
        items = [c for c in obj["results"] if isinstance(c, dict) and c.get("criterion")]
        return items or None
    return None


def plain_score(raw, pc_eval):
    obj = pc_eval.parse_output_safely(raw)
    if isinstance(obj, dict) and "score" in obj:
        try:
            return float(obj["score"])
        except (TypeError, ValueError):
            pass
    m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', raw or "")
    return float(m.group(1)) if m else None


def checklist_score(raw, checklist, pc_eval):
    return pc_eval.calculate_score(pc_eval.parse_output_safely(raw), checklist)


def choice_label(raw, pc_eval):
    """'A' / 'B' from the pairwise judge, or None."""
    obj = pc_eval.parse_output_safely(raw)
    val = obj.get("preferred") if isinstance(obj, dict) else None
    if not isinstance(val, str):
        m = re.search(r'"preferred"\s*:\s*"?\s*([AB])\b', raw or "")
        val = m.group(1) if m else None
    val = (val or "").strip().strip('"').upper()[:1]
    return val if val in CHOICE_LABELS else None


# --------------------------------------------------------------------------
# Token-probability readouts (G-Eval, Liu et al., EMNLP 2023)
#
# A 1-10 integer score throws away the judge's uncertainty and produces many
# ties (which count as wrong). G-Eval instead reads the probability of every
# score label at the score position and uses the expected value. The same
# readout on the pairwise judge gives P(A) vs P(B).
# --------------------------------------------------------------------------

def label_distribution(token_texts, top_logprobs, key_re, labels):
    """Probability of each label at the first generated token that follows key_re.

    token_texts: the decoded text of each generated token, in order.
    top_logprobs: for each position, a list of (token_text, logprob) pairs.
    Whitespace-only tokens right after the key are skipped. The result is
    renormalised over the valid labels, or None when the key never appears or
    the top-k holds no valid label.
    """
    text = ""
    armed = False
    for tok, tops in zip(token_texts, top_logprobs, strict=True):
        if not armed and key_re.search(text):
            armed = True
        if armed:
            # Skip whitespace and an opening quote: some answers write "score": "7".
            if not tok.strip().strip('"'):
                text += tok
                continue
            mass = defaultdict(float)
            for cand, lp in tops:
                lab = cand.strip().strip('"')
                if lab in labels:
                    mass[lab] += math.exp(lp)
            z = sum(mass.values())
            return {lab: mass[lab] / z for lab in labels} if z > 0 else None
        text += tok
    return None


def expected_score(dist):
    """Probability-weighted score: sum of p(s) * s over the score labels."""
    if not dist:
        return None
    return sum(float(k) * v for k, v in dist.items())


def vllm_readout(output, key_re, labels):
    """Pull label_distribution out of one vLLM CompletionOutput (needs logprobs=k)."""
    if not getattr(output, "logprobs", None):
        return None
    texts, tops = [], []
    for tid, pos in zip(output.token_ids, output.logprobs, strict=False):
        sampled = pos.get(tid)
        texts.append(sampled.decoded_token if sampled is not None and sampled.decoded_token else "")
        tops.append([(lp.decoded_token or "", lp.logprob) for lp in pos.values()])
    return label_distribution(texts, tops, key_re, labels)


# --------------------------------------------------------------------------
# Statistics
#
# Pairs from the same user share one profile, so they are not independent.
# Confidence intervals therefore resample users, not pairs (cluster bootstrap;
# Miller 2024, "Adding Error Bars to Evals"). Paired language-vs-English
# differences get an exact McNemar test, and the family of comparisons in one
# judge setting is Holm-corrected.
# --------------------------------------------------------------------------

def bootstrap_ci(values, n=N_BOOT, seed=0, clusters=None):
    """95% percentile bootstrap CI of the mean.

    With clusters (one label per value), whole clusters are resampled and the
    mean is the pooled ratio sum/count over the resampled clusters.
    """
    if not values:
        return (None, None)
    rng = random.Random(seed)
    if clusters is None:
        k = len(values)
        means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    else:
        agg = defaultdict(lambda: [0.0, 0])
        for v, c in zip(values, clusters, strict=True):
            agg[c][0] += v
            agg[c][1] += 1
        groups = list(agg.values())
        g = len(groups)
        means = []
        for _ in range(n):
            tot = cnt = 0
            for _ in range(g):
                sm, ct = groups[rng.randrange(g)]
                tot += sm
                cnt += ct
            means.append(tot / cnt)
        means.sort()
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts.

    b = pairs right in English but wrong in the other language, c = the reverse.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a {name: p} dict (None entries are skipped)."""
    items = sorted(((p_, k) for k, p_ in pvals.items() if p_ is not None))
    m = len(items)
    out, running = {}, 0.0
    for i, (p_, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p_))
        out[k] = running
    return out


def mde_paired(n_pairs, discordant_rate, alpha=0.05, power=0.8):
    """Smallest accuracy difference a paired test can detect (normal approximation).

    With n pairs and a share q of pairs whose outcome differs between the two
    conditions, the difference in accuracy has standard error about sqrt(q/n).
    """
    if (alpha, power) != (0.05, 0.8):
        raise ValueError("only alpha=0.05, power=0.8 are tabulated")
    if not n_pairs or not discordant_rate:
        return None
    z_a, z_b = 1.959964, 0.841621  # two-sided 5%, 80% power
    return (z_a + z_b) * math.sqrt(discordant_rate / n_pairs)


# --------------------------------------------------------------------------
# chrF (Popovic, WMT 2015): character n-gram F-score, as in sacreBLEU's
# default chrF2 (orders 1-6, beta 2, whitespace ignored). Used to compare a
# round-trip (EN -> X -> EN) translation with the English original.
# --------------------------------------------------------------------------

def _char_ngrams(text, n):
    s = re.sub(r"\s+", "", text)
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyp, ref, order=6, beta=2.0):
    """Sentence-level chrF in [0, 100]."""
    eps = 1e-16
    f_sum, eff = 0.0, 0
    for n in range(1, order + 1):
        h, r = _char_ngrams(hyp, n), _char_ngrams(ref, n)
        nh, nr = sum(h.values()), sum(r.values())
        match = sum((h & r).values())
        prec = match / nh if nh else eps
        rec = match / nr if nr else eps
        denom = beta ** 2 * prec + rec
        f_sum += (1 + beta ** 2) * prec * rec / denom if denom > 0 else eps
        if nh and nr:
            eff += 1
    return 100 * f_sum / eff if eff else 0.0


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------

def stage_prepare(args):
    src = os.path.join(REPO, "data", "PRISM", "PRISM_GP_gen_test_user_input.json")
    data = load_json(src)
    rng = random.Random(SEED)
    picked = rng.sample(data, min(N_USERS, len(data)))
    users, pairs, iid = [], [], 0
    for u in picked:
        parsed = parse_gp_input(u["model_input"])
        assert build_gp_input(parsed, parsed["interactions"]) == u["model_input"], u["user_id"]
        users.append({"user_id": u["user_id"], **parsed})
        for t in u["test"]:
            iid += 1
            pairs.append({"instance_id": iid, "user_id": u["user_id"], "query": t["query"],
                          "chosen": t["chosen"], "reject": t["reject"]})
    os.makedirs(OUT, exist_ok=True)
    save_json(users, p("users.json"))
    save_json(pairs, p("pairs.json"))
    n_int = sum(len(u["interactions"]) for u in users)
    print(f"[prepare] {len(users)} users, {len(pairs)} test pairs, {n_int} past conversations")


def load_caches():
    caches = {"en": {}}
    for lang in NLLB_CODES:
        caches[lang] = {}
        for f in sorted(glob.glob(p(f"trans_{lang}.shard*.json"))):
            caches[lang].update(load_json(f))
    return caches


def load_nllb():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, torch_dtype=torch.float16).cuda().eval()
    return tok, model


def nllb_translate(tok, model, texts, src_code, tgt_code, path, label):
    """Translate texts not yet in the JSON cache at path; save progress as it goes."""
    import torch
    cache = load_json(path) if os.path.exists(path) else {}
    todo = sorted({t for t in texts if t not in cache}, key=len)
    print(f"[{label}] {len(todo)} segments to go", flush=True)
    tok.src_lang = src_code
    bos = tok.convert_tokens_to_ids(tgt_code)
    for b in range(0, len(todo), 48):
        batch = todo[b:b + 48]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=1,
                                 max_new_tokens=int(enc["input_ids"].shape[1] * 2 + 16))
        for src, o in zip(batch, tok.batch_decode(gen, skip_special_tokens=True), strict=True):
            cache[src] = o
        if (b // 48) % 20 == 0 or b + 48 >= len(todo):
            save_json(cache, path)
            print(f"  {label}: {min(b + 48, len(todo))}/{len(todo)}", flush=True)
    save_json(cache, path)
    return cache


def stage_translate(args):
    users = load_json(p("users.json"))
    texts = [it[k] for u in users for it in u["interactions"] for k in ("query", "chosen", "reject")]
    segs = segments_to_translate(texts)
    mine = [s for i, s in enumerate(segs) if i % args.num_shards == args.shard]
    tok, model = load_nllb()
    for lang, code in NLLB_CODES.items():
        nllb_translate(tok, model, mine, "eng_Latn", code, p(f"trans_{lang}.shard{args.shard}.json"),
                       f"translate {lang} shard {args.shard}")


def stage_backtranslate(args):
    """Round-trip each translated segment back to English (for chrF quality estimates)."""
    caches = load_caches()
    tok, model = load_nllb()
    for lang, code in NLLB_CODES.items():
        segs = sorted(set(caches[lang].values()))
        mine = [s for i, s in enumerate(segs) if i % args.num_shards == args.shard]
        nllb_translate(tok, model, mine, code, "eng_Latn", p(f"back_{lang}.shard{args.shard}.json"),
                       f"backtranslate {lang} shard {args.shard}")


def load_back():
    back = {}
    for lang in NLLB_CODES:
        back[lang] = {}
        for f in sorted(glob.glob(p(f"back_{lang}.shard*.json"))):
            back[lang].update(load_json(f))
    return back


def segment_qe(caches, back):
    """{lang: {english segment: round-trip chrF}} for every segment with a back-translation."""
    out = {}
    for lang in NLLB_CODES:
        out[lang] = {}
        for src, tr in caches.get(lang, {}).items():
            if tr in back.get(lang, {}):
                out[lang][src] = chrf(back[lang][tr], src)
    return out


def user_qe(users, seg_qe):
    """{user_id: {lang: length-weighted mean round-trip chrF over the user's history}}."""
    res = {}
    for u in users:
        texts = [it[k] for it in u["interactions"] for k in ("query", "chosen", "reject")]
        segs = [s for t in texts for kind, s in split_segments(t) if kind == "tr"]
        res[u["user_id"]] = {}
        for lang, table in seg_qe.items():
            scored = [(table[s], len(s)) for s in segs if s in table]
            w = sum(n for _, n in scored)
            res[u["user_id"]][lang] = sum(q * n for q, n in scored) / w if w else None
    return res


def make_llm(model_id):
    from vllm import LLM
    return LLM(model=model_id, dtype="float16", max_model_len=MAX_MODEL_LEN,
               gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=SEED)


def run_chat(llm, items, key_fn, conv_fn, max_tokens, out_path, meta_fn, readout=None):
    """Generate for items not yet in out_path, saving after each chunk.

    readout=(key_re, labels) also stores the label probabilities at the
    decisive token (G-Eval style), which needs the top-k logprobs.
    """
    from vllm import SamplingParams
    done = {r["key"] for r in read_jsonl(out_path)}
    todo = [it for it in items if key_fn(it) not in done]
    print(f"  {len(todo)} to generate ({len(items) - len(todo)} already saved)", flush=True)
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=max_tokens, seed=SEED,
                        logprobs=LOGPROBS_K if readout else None)
    for b in range(0, len(todo), CHUNK):
        batch = todo[b:b + CHUNK]
        outs = llm.chat([conv_fn(it) for it in batch], sp, use_tqdm=True)
        rows = []
        for it, o in zip(batch, outs, strict=True):
            row = {"key": key_fn(it), **meta_fn(it), "output": o.outputs[0].text,
                   "finish": o.outputs[0].finish_reason}
            if readout:
                row["dist"] = vllm_readout(o.outputs[0], *readout)
            rows.append(row)
        append_jsonl(out_path, rows)
        print(f"  saved {min(b + CHUNK, len(todo))}/{len(todo)}", flush=True)


def msgs(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def stage_gp(args):
    users = load_json(p("users.json"))
    users = [u for i, u in enumerate(users) if i % args.num_shards == args.shard]
    caches = load_caches()
    llm = make_llm(GP_MODEL)
    tok = llm.get_tokenizer()
    budget = MAX_MODEL_LEN - GP_MAX_TOKENS - 200
    items = []
    for u in users:
        vers = {v: version_interactions(u["interactions"], v, caches) for v in VERSIONS}
        # Keep the SAME past conversations in every version: drop the oldest
        # until the longest version fits the context window.
        start = 0
        while True:
            longest = max(len(tok.encode(build_gp_input(u, vers[v][start:], start + 1))) for v in VERSIONS)
            if longest <= budget or start >= len(u["interactions"]) - 1:
                break
            start += 1
        for v in VERSIONS:
            items.append({"user_id": u["user_id"], "version": v, "kept_from": start,
                          "n_kept": len(u["interactions"]) - start,
                          "prompt": build_gp_input(u, vers[v][start:], start + 1)})
    print(f"[gp] {len(items)} profiles (shard {args.shard})")
    run_chat(llm, items, lambda it: f"{it['user_id']}|{it['version']}",
             lambda it: msgs(GP_SYSTEM, it["prompt"]), GP_MAX_TOKENS,
             p(f"gp.shard{args.shard}.jsonl"),
             lambda it: {"user_id": it["user_id"], "version": it["version"],
                         "kept_from": it["kept_from"], "n_kept": it["n_kept"]})


def checklist_prompt():
    tmpl = read_text(os.path.join(REPO, "prompt", "Checklist_gen_train_prompt.txt"))
    anchor = "\n\n[User's General Preference] (GP): {GP}"
    assert anchor in tmpl, "checklist prompt changed upstream"
    return tmpl.replace(anchor, "\n" + CHECKLIST_SCHEMA_HINT + anchor, 1)


def gp_table():
    return {(r["user_id"], r["version"]): r["output"].strip() for r in read_jsonl(p("gp.shard*.jsonl"))}


def stage_checklist(args):
    pairs = load_json(p("pairs.json"))
    gps = gp_table()
    tmpl = checklist_prompt()
    items = [{**pr, "version": v, "GP": gps[(pr["user_id"], v)]}
             for pr in pairs for v in VERSIONS if (pr["user_id"], v) in gps]
    items = [it for i, it in enumerate(items) if i % args.num_shards == args.shard]
    print(f"[checklist] {len(items)} checklists (shard {args.shard})")
    llm = make_llm(CHECKLIST_MODEL)
    run_chat(llm, items, lambda it: f"{it['instance_id']}|{it['version']}",
             lambda it: msgs(CHECKLIST_SYSTEM, fill(tmpl, GP=it["GP"], query=it["query"])),
             CHECKLIST_MAX_TOKENS, p(f"checklist.shard{args.shard}.jsonl"),
             lambda it: {"instance_id": it["instance_id"], "version": it["version"]})


def stage_judge(args):
    pc_eval = repo_eval()
    pairs = {pr["instance_id"]: pr for pr in load_json(p("pairs.json"))}
    gps = gp_table()
    ck_tmpl = read_text(os.path.join(REPO, "prompt", "Reward_infer_prompt.txt"))
    plain, ck = [], []
    for (uid, v), gp in sorted(gps.items()):
        for pr in pairs.values():
            if pr["user_id"] != uid:
                continue
            for rt in ("chosen", "reject"):
                plain.append({**pr, "version": v, "GP": gp, "rt": rt})
    for r in read_jsonl(p("checklist.shard*.jsonl")):
        items = parse_checklist(r["output"], pc_eval)
        if not items:
            continue
        pr = pairs[r["instance_id"]]
        ck_str = "\n".join(f"criterion {j + 1}: {c['criterion']}" for j, c in enumerate(items))
        for rt in ("chosen", "reject"):
            ck.append({**pr, "version": r["version"], "GP": gps[(pr["user_id"], r["version"])],
                       "rt": rt, "ck_str": ck_str})
    # Pairwise judge: "AB" shows the chosen answer first, "BA" shows it second.
    pw = [{**it, "rt": "AB" if it["rt"] == "chosen" else "BA"} for it in plain]
    plain = [it for i, it in enumerate(plain) if i % args.num_shards == args.shard]
    pw = [it for i, it in enumerate(pw) if i % args.num_shards == args.shard]
    ck = [it for i, it in enumerate(ck) if i % args.num_shards == args.shard]
    key = lambda it: f"{it['instance_id']}|{it['version']}|{it['rt']}"  # noqa: E731
    meta = lambda it: {"instance_id": it["instance_id"], "version": it["version"], "rt": it["rt"]}  # noqa: E731
    llm = make_llm(JUDGE_MODEL)
    score_readout = (SCORE_KEY_RE, SCORE_LABELS) if digits_are_one_token(llm.get_tokenizer()) else None
    if score_readout is None:
        print("[judge] this tokenizer splits '10' into digits: G-Eval score readout off for this judge")
    print(f"[judge] plain: {len(plain)} calls (shard {args.shard})")
    run_chat(llm, plain, key,
             lambda it: msgs(JUDGE_SYSTEM, fill(PLAIN_JUDGE_PROMPT, GP=it["GP"], query=it["query"],
                                                response=it[it["rt"]])),
             JUDGE_PLAIN_MAX_TOKENS, p(f"judge{JUDGE_TAG}_plain.shard{args.shard}.jsonl"), meta,
             readout=score_readout)
    print(f"[judge] checklist: {len(ck)} calls (shard {args.shard})")
    run_chat(llm, ck, key,
             lambda it: msgs(JUDGE_SYSTEM, fill(ck_tmpl, GP=it["GP"], query=it["query"],
                                                checklist=it["ck_str"], response=it[it["rt"]])),
             JUDGE_CK_MAX_TOKENS, p(f"judge{JUDGE_TAG}_ck.shard{args.shard}.jsonl"), meta)
    print(f"[judge] pairwise: {len(pw)} calls (shard {args.shard})")
    run_chat(llm, pw, key,
             lambda it: msgs(JUDGE_SYSTEM, fill(PAIR_JUDGE_PROMPT, GP=it["GP"], query=it["query"],
                                                **pair_order(it, it["rt"]))),
             JUDGE_PAIR_MAX_TOKENS, p(f"judge{JUDGE_TAG}_pair.shard{args.shard}.jsonl"), meta,
             readout=(CHOICE_KEY_RE, CHOICE_LABELS))


def digits_are_one_token(tok):
    """True if "10" is a single token, which the G-Eval readout over labels 1-10 needs.

    Llama 3 groups up to three digits into one token. Qwen2.5 splits every digit, so its "10"
    would be read as "1" and the expected score would be wrong; the readout is turned off there
    (the argmax score and the pairwise readout still work).
    """
    return len(tok.encode("10", add_special_tokens=False)) == 1


def pair_order(pr, order):
    """Fill Response A/B for one presentation order of a test pair."""
    if order == "AB":
        return {"response_a": pr["chosen"], "response_b": pr["reject"]}
    return {"response_a": pr["reject"], "response_b": pr["chosen"]}


def _decision(sa, sb):
    return "chosen" if sa > sb else ("reject" if sb > sa else "tie")


def pair_outcomes(rows, score_fn):
    """{(instance_id, version): outcome} for pairs where both scores parsed; ties count as wrong."""
    by = defaultdict(dict)
    for r in rows:
        by[(r["instance_id"], r["version"])][r["rt"]] = r
    res, failed = {}, Counter()
    for k, d in by.items():
        if "chosen" not in d or "reject" not in d:
            continue
        sa, sb = score_fn(d["chosen"]), score_fn(d["reject"])
        if sa is None or sb is None:
            failed[k[1]] += 1
            continue
        res[k] = {"correct": int(sa > sb), "tie": int(sa == sb), "decision": _decision(sa, sb)}
    return res, failed


def swap_outcomes(rows, p_first_fn):
    """Outcomes for the pairwise judge, asked in both orders.

    p_first_fn(row) is the judge's probability (or 0/1 choice) that the
    response shown FIRST is better. Averaging P(chosen) over the two orders
    cancels a constant position bias (Wang et al., ACL 2024). With hard 0/1
    choices this is the MT-Bench rule: a pair is a win only if both orders
    agree, and an inconsistent pair is a tie, which counts as wrong.
    Also returns how often the two orders agreed, per version.
    """
    by = defaultdict(dict)
    for r in rows:
        by[(r["instance_id"], r["version"])][r["rt"]] = r
    res, failed = {}, Counter()
    agree = defaultdict(lambda: [0, 0])
    for k, d in by.items():
        if "AB" not in d or "BA" not in d:
            continue
        pa, pb = p_first_fn(d["AB"]), p_first_fn(d["BA"])
        if pa is None or pb is None:
            failed[k[1]] += 1
            continue
        p_chosen = (pa + (1 - pb)) / 2
        res[k] = {"correct": int(p_chosen > 0.5), "tie": int(p_chosen == 0.5),
                  "decision": _decision(p_chosen, 0.5), "p_chosen": p_chosen}
        agree[k[1]][0] += int((pa > 0.5) != (pb > 0.5))  # same answer picked in both orders
        agree[k[1]][1] += 1
    return res, failed, {v: a / n for v, (a, n) in agree.items() if n}


def summarize(outcomes, failed, n_expected, user_of=None):
    """Per-version accuracy, CIs and paired comparison with English.

    user_of maps instance_id -> user_id; when given, CIs resample users.
    """
    rows = {}
    en = {k[0]: o for k, o in outcomes.items() if k[1] == "en"}
    clus = (lambda iids: [user_of[i] for i in iids]) if user_of else (lambda iids: None)
    for v in VERSIONS:
        mine = sorted(((k[0], o) for k, o in outcomes.items() if k[1] == v), key=lambda x: x[0])
        vals = [o["correct"] for _, o in mine]
        ties = sum(o["tie"] for _, o in mine)
        acc = sum(vals) / len(vals) if vals else None
        lo, hi = bootstrap_ci(vals, clusters=clus([i for i, _ in mine]))
        row = {"acc": acc, "ci": (lo, hi), "n": len(vals), "ties": ties,
               "parse_fail": failed.get(v, 0), "expected": n_expected,
               "diff_vs_en": None, "diff_ci": (None, None), "p_mcnemar": None,
               "flip_rate": None, "n_paired": 0, "discordant": None}
        if v != "en":
            paired = [(i, o, en[i]) for i, o in mine if i in en]
            diffs = [o["correct"] - e["correct"] for _, o, e in paired]
            if diffs:
                b = sum(e["correct"] and not o["correct"] for _, o, e in paired)
                c = sum(o["correct"] and not e["correct"] for _, o, e in paired)
                row.update(diff_vs_en=sum(diffs) / len(diffs),
                           diff_ci=bootstrap_ci(diffs, clusters=clus([i for i, _, _ in paired])),
                           p_mcnemar=mcnemar_exact(b, c), n_paired=len(diffs),
                           discordant=(b + c) / len(diffs),
                           flip_rate=sum(o.get("decision") != e.get("decision")
                                         for _, o, e in paired) / len(paired))
        rows[v] = row
    holm_p = holm({v: r["p_mcnemar"] for v, r in rows.items()})
    for v, r in rows.items():
        r["p_holm"] = holm_p.get(v)
    return rows


def add_global_holm(S):
    """Holm over every (setting, language) test at once: the exploratory family (25 tests)."""
    adj = holm({(k, v): r["p_mcnemar"] for k, rows in S.items() for v, r in rows.items()})
    for (k, v), q in adj.items():
        S[k][v]["p_holm_all"] = q
    return S


def pct(x):
    return "" if x is None else f"{100 * x:.1f}"


def pts(x):
    return "" if x is None else f"{100 * x:+.1f}"


def pval(x):
    return "" if x is None else ("<0.001" if x < 0.001 else f"{x:.3f}")


NAMES = {"en": "English", "ko": "Korean", "zh": "Chinese", "ms": "Malay",
         "mixed": "Mixed (one language per conversation)",
         "cs": "Code-switched (EN + one language, by sentence)"}
SETTINGS = {
    "plain": "Plain score (argmax)",
    "plain_geval": "Plain score (G-Eval expected)",
    "checklist": "P-Check checklist",
    "pairwise": "Pairwise, both orders",
    "pairwise_prob": "Pairwise, P(chosen) averaged",
}


def run_manifest():
    """What produced these numbers: config, code hash, library versions, P-Check commit."""
    from importlib import metadata
    import subprocess

    def ver(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    try:
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    with open(__file__, "rb") as fh:
        code = fh.read()
    return {
        "pcheck_ml_sha256": hashlib.sha256(code).hexdigest(),
        "pcheck_repo_commit": commit,
        "python": platform.python_version(),
        "packages": {k: ver(k) for k in ("vllm", "torch", "transformers")},
        "models": {"nllb": NLLB_MODEL, "gp": GP_MODEL, "checklist": CHECKLIST_MODEL, "judge": JUDGE_MODEL,
                   "judge_tag": JUDGE_TAG, "primary_setting": PRIMARY_SETTING},
        "config": {"n_users": N_USERS, "seed": SEED, "temperature": TEMPERATURE,
                   "max_model_len": MAX_MODEL_LEN, "logprobs_k": LOGPROBS_K, "n_boot": N_BOOT,
                   "versions": VERSIONS, "mix_cycle": MIX_CYCLE, "cs_partners": CS_PARTNERS,
                   "cs_rate": CS_RATE},
    }


def score_all(pc_eval):
    """Outcomes for every judge setting: {setting: (outcomes, failed, extra)}."""
    ck_rows = read_jsonl(p("checklist.shard*.jsonl"))
    ck_items = {(r["instance_id"], r["version"]): parse_checklist(r["output"], pc_eval) for r in ck_rows}
    plain_rows = read_jsonl(p(f"judge{JUDGE_TAG}_plain.shard*.jsonl"))
    pair_rows = read_jsonl(p(f"judge{JUDGE_TAG}_pair.shard*.jsonl"))

    def ck_fn(r):
        items = ck_items.get((r["instance_id"], r["version"]))
        return checklist_score(r["output"], items, pc_eval) if items else None

    def hard_first(r):
        lab = choice_label(r["output"], pc_eval)
        return None if lab is None else float(lab == "A")

    def soft_first(r):
        d = r.get("dist")
        return d["A"] if d else None

    out = {"plain": pair_outcomes(plain_rows, lambda r: plain_score(r["output"], pc_eval)) + ({},),
           "plain_geval": pair_outcomes(plain_rows, lambda r: expected_score(r.get("dist"))) + ({},)}
    ck_out, ck_fail = pair_outcomes(read_jsonl(p(f"judge{JUDGE_TAG}_ck.shard*.jsonl")), ck_fn)
    for (_iid, v), items in ck_items.items():  # the checklist itself failed to parse
        if not items:
            ck_fail[v] += 1
    out["checklist"] = (ck_out, ck_fail, {})
    out["pairwise"] = swap_outcomes(pair_rows, hard_first)
    out["pairwise_prob"] = swap_outcomes(pair_rows, soft_first)
    return out


def qe_sensitivity(scored, user_of, qe_by_user):
    """Re-run the paired comparison on users whose translations are at or above median quality.

    A user's quality is the mean round-trip chrF over KO/ZH/MS. If a drop
    survives on the well-translated half, translation errors alone are an
    unlikely explanation.
    """
    means = {u: sum(d.values()) / len(d) for u, d in qe_by_user.items()
             if d and all(x is not None for x in d.values())}
    if not means:
        return None, {}
    vals = sorted(means.values())
    med = vals[len(vals) // 2]
    keep = {u for u, m in means.items() if m >= med}
    res = {}
    for name, (outcomes, _failed, _extra) in scored.items():
        sub = {k: o for k, o in outcomes.items() if user_of[k[0]] in keep}
        res[name] = summarize(sub, {}, None, user_of)
    return {"median_chrf": med, "n_users": len(keep)}, res


def stage_eval(args):
    pc_eval = repo_eval()
    pairs = load_json(p("pairs.json"))
    users = load_json(p("users.json"))
    user_of = {pr["instance_id"]: pr["user_id"] for pr in pairs}
    scored = score_all(pc_eval)
    S = add_global_holm({name: summarize(o, f, len(pairs), user_of) for name, (o, f, _e) in scored.items()})
    consistency = {name: e for name, (_o, _f, e) in scored.items() if e}

    gp_rows = read_jsonl(p("gp.shard*.jsonl"))
    gp_lang = {v: Counter(detect_lang(r["output"]) for r in gp_rows if r["version"] == v) for v in VERSIONS}
    gp_cut = {v: sum(r["finish"] == "length" for r in gp_rows if r["version"] == v) for v in VERSIONS}

    caches, back = load_caches(), load_back()
    seg_qe = segment_qe(caches, back)
    qe_users = user_qe(users, seg_qe) if any(seg_qe.values()) else {}
    qe_info, S_qe = qe_sensitivity(scored, user_of, qe_users) if qe_users else (None, {})

    L = ["## 1. Accuracy: share of test pairs where the user's chosen answer wins", "",
         "| History | " + " | ".join(SETTINGS.values()) + " |",
         "| --- |" + " --- |" * len(SETTINGS)]
    for v in VERSIONS:
        cells = []
        for k in SETTINGS:
            r = S[k][v]
            cells.append(f"{pct(r['acc'])} [{pct(r['ci'][0])}–{pct(r['ci'][1])}] (n={r['n']})"
                         if r["acc"] is not None else "")
        L.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    L += ["", "95% CIs resample users (pairs from one user share a profile). Ties count as wrong.", "",
          "## 2. Change against English on the same pairs (points), Holm-corrected McNemar p", "",
          f"Confirmatory test, fixed before the run: **{SETTINGS[PRIMARY_SETTING]}**, Holm over its 5 "
          "languages. Every other column is exploratory, Holm over all 25 tests.", "",
          "| History | " + " | ".join(SETTINGS.values()) + " |",
          "| --- |" + " --- |" * len(SETTINGS)]
    for v in VERSIONS[1:]:
        cells = []
        for k in SETTINGS:
            r = S[k][v]
            cells.append("" if r["diff_vs_en"] is None else
                         f"{pts(r['diff_vs_en'])} [{pts(r['diff_ci'][0])}, {pts(r['diff_ci'][1])}] "
                         f"p={pval(r['p_holm'] if k == PRIMARY_SETTING else r.get('p_holm_all'))}")
        L.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    L += ["", "## 3. Robustness: how often the decision changes from the English one (flip rate)", "",
          "| History | " + " | ".join(SETTINGS.values()) + " |",
          "| --- |" + " --- |" * len(SETTINGS)]
    for v in VERSIONS[1:]:
        L.append(f"| {NAMES[v]} | " + " | ".join(pct(S[k][v]["flip_rate"]) for k in SETTINGS) + " |")
    L += ["", "## 4. Diagnostics", "",
          "| History | Ties (plain argmax / G-Eval) | Unparsed pairs (plain / G-Eval / checklist / pairwise) "
          "| Pairwise order agreement % | Profile written in | Profiles cut off |",
          "| --- | --- | --- | --- | --- | --- |"]
    for v in VERSIONS:
        agree = consistency.get("pairwise", {}).get(v)
        langs = ", ".join(f"{k} {c}" for k, c in gp_lang[v].most_common())
        L.append(f"| {NAMES[v]} | {S['plain'][v]['ties']} / {S['plain_geval'][v]['ties']} | "
                 f"{S['plain'][v]['parse_fail']} / {S['plain_geval'][v]['parse_fail']} / "
                 f"{S['checklist'][v]['parse_fail']} / {S['pairwise'][v]['parse_fail']} | "
                 f"{pct(agree)} | {langs} | {gp_cut[v]} |")
    disc = [S[k][v]["discordant"] for k in SETTINGS for v in VERSIONS[1:] if S[k][v]["discordant"]]
    n_pairs = max((S[k][v]["n_paired"] for k in SETTINGS for v in VERSIONS[1:]), default=0)
    if disc and n_pairs:
        q = sorted(disc)[len(disc) // 2]
        L += ["", f"Smallest change this design can detect (80% power, 5% level, median discordance "
                  f"{100 * q:.0f}% over {n_pairs} pairs): about {100 * mde_paired(n_pairs, q):.1f} points."]
    if qe_info:
        L += ["", "## 5. Translation quality (round-trip chrF, 0–100) and sensitivity check", "",
              "| Language | Mean round-trip chrF per user | Users |", "| --- | --- | --- |"]
        for lang in NLLB_CODES:
            vals = [d[lang] for d in qe_users.values() if d.get(lang) is not None]
            L.append(f"| {NAMES[lang]} | {sum(vals) / len(vals):.1f} | {len(vals)} |" if vals else
                     f"| {NAMES[lang]} | | 0 |")
        L += ["", f"Change against English, only the {qe_info['n_users']} users whose mean round-trip "
                  f"chrF ≥ {qe_info['median_chrf']:.1f} (the median):", "",
              "| History | " + " | ".join(SETTINGS.values()) + " |",
              "| --- |" + " --- |" * len(SETTINGS)]
        for v in VERSIONS[1:]:
            L.append(f"| {NAMES[v]} | " + " | ".join(
                f"{pts(S_qe[k][v]['diff_vs_en'])} [{pts(S_qe[k][v]['diff_ci'][0])}, "
                f"{pts(S_qe[k][v]['diff_ci'][1])}]" if S_qe[k][v]["diff_vs_en"] is not None else ""
                for k in SETTINGS) + " |")
    md = "\n".join(L)
    with open(p(f"results{JUDGE_TAG}.md"), "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    save_json({"settings": S, "pairwise_order_agreement": consistency, "qe": qe_info,
               "qe_sensitivity": S_qe}, p(f"results{JUDGE_TAG}.json"), indent=2, default=str)
    save_json(run_manifest(), p(f"manifest{JUDGE_TAG}.json"), indent=2)
    print(md)


def stage_handcheck(args):
    """Side-by-side CSV for checking translations by hand.

    20 random past conversations per language, plus the 10 segments with the
    lowest round-trip chrF (when back-translations exist), for error analysis.
    """
    import csv
    users = load_json(p("users.json"))
    caches, back = load_caches(), load_back()
    seg_qe = segment_qe(caches, back)
    rng = random.Random(SEED + 1)
    flat = [(u["user_id"], i, it) for u in users for i, it in enumerate(u["interactions"])]
    with open(p("handcheck.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "lang", "user_id", "conversation", "field", "english", "translation",
                    "back_translation", "roundtrip_chrF", "meaning_error (y/n)", "note"])
        for lang in NLLB_CODES:
            for uid, i, it in rng.sample(flat, min(20, len(flat))):
                tr = translate_interaction(it, lang, caches)
                for k in ("query", "chosen"):
                    w.writerow(["random", lang, uid, i + 1, k, it[k], tr[k], "", "", "", ""])
            worst = sorted(seg_qe.get(lang, {}).items(), key=lambda kv: kv[1])[:10]
            for src, q in worst:
                tr = caches[lang][src]
                w.writerow(["lowest_chrF", lang, "", "", "segment", src, tr, back[lang].get(tr, ""),
                            f"{q:.1f}", "", ""])
    print(f"[handcheck] wrote {p('handcheck.csv')}")


STAGES = {"prepare": stage_prepare, "translate": stage_translate, "backtranslate": stage_backtranslate,
          "gp": stage_gp, "checklist": stage_checklist, "judge": stage_judge, "eval": stage_eval,
          "handcheck": stage_handcheck}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    STAGES[args.stage](args)

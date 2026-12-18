"""CPU tests for the v2 research upgrades.

They cover the G-Eval readout, the position-swapped pairwise judge, the
user-clustered statistics, round-trip chrF, the code-switched history and an
end-to-end `eval` run on synthetic model outputs.
"""

import json
import math
import random
from types import SimpleNamespace

import pytest

import pcheck_ml as pm

# --------------------------------------------------------------------------
# G-Eval readout
# --------------------------------------------------------------------------


def lp(p):
    return math.log(p)


def test_label_distribution_reads_the_score_position():
    texts = ['{"', 'reasoning', '":', ' "short', '",', ' "', 'score', '":', ' ', '7', '}']
    tops = [[(t, 0.0)] for t in texts]
    tops[9] = [("7", lp(0.6)), ("8", lp(0.3)), ("x", lp(0.05)), ("6", lp(0.05))]
    dist = pm.label_distribution(texts, tops, pm.SCORE_KEY_RE, pm.SCORE_LABELS)
    assert dist["7"] == pytest.approx(0.6 / 0.95)
    assert dist["8"] == pytest.approx(0.3 / 0.95)
    assert sum(dist.values()) == pytest.approx(1.0)
    assert pm.expected_score(dist) == pytest.approx((7 * 0.6 + 8 * 0.3 + 6 * 0.05) / 0.95)


def test_label_distribution_handles_space_inside_the_token_and_two_digit_scores():
    texts = ['{"score":', ' 10', '}']
    tops = [[(texts[0], 0.0)], [(" 10", lp(0.5)), (" 9", lp(0.5))], [("}", 0.0)]]
    dist = pm.label_distribution(texts, tops, pm.SCORE_KEY_RE, pm.SCORE_LABELS)
    assert pm.expected_score(dist) == pytest.approx(9.5)


def test_label_distribution_reads_a_quoted_score():
    """Some outputs write "score": "7"; the readout must look past the quote."""
    texts = ['{"score":', ' "', '7', '"}']
    tops = [[(texts[0], 0.0)], [(' "', 0.0)], [("7", lp(0.75)), ("8", lp(0.25))], [('"}', 0.0)]]
    dist = pm.label_distribution(texts, tops, pm.SCORE_KEY_RE, pm.SCORE_LABELS)
    assert pm.expected_score(dist) == pytest.approx(7.25)


def test_label_distribution_missing_key_or_labels_gives_none():
    texts = ['{"reasoning": "x"}']
    assert pm.label_distribution(texts, [[(texts[0], 0.0)]], pm.SCORE_KEY_RE, pm.SCORE_LABELS) is None
    texts = ['"score":', ' high']
    tops = [[(texts[0], 0.0)], [(" high", 0.0)]]
    assert pm.label_distribution(texts, tops, pm.SCORE_KEY_RE, pm.SCORE_LABELS) is None
    assert pm.expected_score(None) is None


def test_choice_readout_for_the_pairwise_judge():
    texts = ['{"preferred": "', 'B', '"}']
    tops = [[(texts[0], 0.0)], [("B", lp(0.8)), ("A", lp(0.2))], [('"}', 0.0)]]
    dist = pm.label_distribution(texts, tops, pm.CHOICE_KEY_RE, pm.CHOICE_LABELS)
    assert dist == pytest.approx({"A": 0.2, "B": 0.8})


def test_vllm_readout_on_a_fake_completion_output():
    def L(tok, p):
        return SimpleNamespace(decoded_token=tok, logprob=lp(p))

    out = SimpleNamespace(
        token_ids=[1, 2, 3],
        logprobs=[{1: L('{"score": ', 1.0)}, {3: L("4", 0.25), 4: L("5", 0.75)}, {9: L("}", 1.0)}],
    )
    out.token_ids = [1, 4, 9]  # the sampled token at position 1 is "5"
    dist = pm.vllm_readout(out, pm.SCORE_KEY_RE, pm.SCORE_LABELS)
    assert pm.expected_score(dist) == pytest.approx(4.75)
    assert pm.vllm_readout(SimpleNamespace(logprobs=None), pm.SCORE_KEY_RE, pm.SCORE_LABELS) is None


@pytest.mark.parametrize("raw, label", [
    ('{"reasoning": "x", "preferred": "A"}', "A"),
    ('{"reasoning": "x", "preferred": "b"}', "B"),
    ('blah "preferred": "B" and more', "B"),
    ('{"preferred": "neither"}', None),
])
def test_choice_label(raw, label):
    fake_eval = SimpleNamespace(parse_output_safely=lambda r: _safe_json(r))
    assert pm.choice_label(raw, fake_eval) == label


def _safe_json(raw):
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


# --------------------------------------------------------------------------
# Pairwise judge with both orders
# --------------------------------------------------------------------------


def swap_rows(iid, version, p_ab, p_ba):
    return [{"instance_id": iid, "version": version, "rt": "AB", "p": p_ab},
            {"instance_id": iid, "version": version, "rt": "BA", "p": p_ba}]


def test_pair_order_puts_the_chosen_answer_first_then_second():
    pr = {"chosen": "C", "reject": "R"}
    assert pm.pair_order(pr, "AB") == {"response_a": "C", "response_b": "R"}
    assert pm.pair_order(pr, "BA") == {"response_a": "R", "response_b": "C"}


def test_swap_outcomes_hard_choices_follow_the_mt_bench_rule():
    rows = (swap_rows(1, "en", 1.0, 0.0)      # chosen both times -> win
            + swap_rows(2, "en", 1.0, 1.0)    # always "A" -> position bias -> tie
            + swap_rows(3, "en", 0.0, 1.0)    # rejected both times -> loss
            + swap_rows(4, "en", None, 0.0))  # unparsed
    out, failed, agree = pm.swap_outcomes(rows, lambda r: r["p"])
    assert out[(1, "en")]["correct"] == 1 and out[(1, "en")]["decision"] == "chosen"
    assert out[(2, "en")] == {"correct": 0, "tie": 1, "decision": "tie", "p_chosen": 0.5}
    assert out[(3, "en")]["decision"] == "reject"
    assert failed["en"] == 1
    assert agree["en"] == pytest.approx(2 / 3)


def test_swap_outcomes_soft_probabilities_cancel_a_constant_position_bias():
    # The judge adds +0.3 to whatever is shown first; the true P(chosen) is 0.6.
    bias, true = 0.3, 0.6
    rows = swap_rows(1, "en", min(1, true + bias), (1 - true) + bias)
    out, _, _ = pm.swap_outcomes(rows, lambda r: r["p"])
    assert out[(1, "en")]["p_chosen"] == pytest.approx(true)
    assert out[(1, "en")]["correct"] == 1


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def test_mcnemar_exact_known_values():
    assert pm.mcnemar_exact(0, 0) == 1.0
    assert pm.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert pm.mcnemar_exact(5, 5) == 1.0
    # scipy.stats.binomtest(3, 15, 0.5).pvalue
    assert pm.mcnemar_exact(12, 3) == pytest.approx(0.03515625)


def test_holm_adjustment():
    adj = pm.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monotone: never below the previous one
    assert "d" not in adj


def test_cluster_bootstrap_is_wider_when_pairs_within_a_user_agree():
    rng = random.Random(1)
    values, clusters = [], []
    for u in range(40):  # each user is all-right or all-wrong
        v = int(rng.random() < 0.6)
        values += [v] * 5
        clusters += [u] * 5
    lo_i, hi_i = pm.bootstrap_ci(values)
    lo_c, hi_c = pm.bootstrap_ci(values, clusters=clusters)
    assert (hi_c - lo_c) > 1.5 * (hi_i - lo_i)
    mean = sum(values) / len(values)
    assert lo_c <= mean <= hi_c


def test_mde_paired():
    assert pm.mde_paired(377, 0.3) == pytest.approx(2.8016 * math.sqrt(0.3 / 377), rel=1e-3)
    assert pm.mde_paired(0, 0.3) is None


def test_summary_has_flip_rate_mcnemar_and_holm():
    outcomes, user_of = {}, {}
    for iid in range(1, 21):
        user_of[iid] = f"u{iid % 5}"
        outcomes[(iid, "en")] = {"correct": 1, "tie": 0, "decision": "chosen"}
        wrong = iid <= 8
        outcomes[(iid, "ko")] = {"correct": int(not wrong), "tie": 0,
                                 "decision": "reject" if wrong else "chosen"}
        outcomes[(iid, "zh")] = dict(outcomes[(iid, "en")])
    rows = pm.summarize(outcomes, {}, 20, user_of)
    assert rows["ko"]["diff_vs_en"] == pytest.approx(-0.4)
    assert rows["ko"]["flip_rate"] == pytest.approx(0.4)
    assert rows["ko"]["p_mcnemar"] == pytest.approx(2 / 256)
    assert rows["ko"]["p_holm"] == pytest.approx(2 * 2 / 256)  # two comparisons (ko, zh)
    assert rows["zh"]["diff_vs_en"] == 0 and rows["zh"]["p_mcnemar"] == 1.0
    assert rows["mixed"]["acc"] is None


# --------------------------------------------------------------------------
# chrF
# --------------------------------------------------------------------------


def test_chrf_bounds():
    assert pm.chrf("the same text", "the same text") == pytest.approx(100.0)
    assert pm.chrf("abc", "xyz") == pytest.approx(0.0, abs=1e-9)
    assert 0 < pm.chrf("Rinse the rice twice.", "Wash the rice two times.") < 100


@pytest.mark.parametrize("hyp, ref", [
    ("The cat sat on the mat.", "The cat is on the mat."),
    ("Rinse the rice twice.", "Wash the rice two times."),
    ("a", "abcdefg"),
    ("Pengguna suka jawapan pendek.", "The user likes short answers."),
])
def test_chrf_matches_sacrebleu(hyp, ref):
    sacrebleu = pytest.importorskip("sacrebleu")
    assert pm.chrf(hyp, ref) == pytest.approx(sacrebleu.sentence_chrf(hyp, [ref]).score, abs=0.01)


# --------------------------------------------------------------------------
# Code-switched history
# --------------------------------------------------------------------------

TEXT = "First sentence here. Second one follows. Third is last.\n- a list item\n2+2=4"


def cs_caches(texts):
    segs = pm.segments_to_translate(texts)
    return {"en": {}, **{lang: {s: f"<{lang}>{s}" for s in segs} for lang in pm.NLLB_CODES}}


def test_codeswitch_is_deterministic_and_keeps_layout():
    caches = cs_caches([TEXT])
    a = pm.codeswitch_text(TEXT, "ko", caches, 0, "chosen")
    b = pm.codeswitch_text(TEXT, "ko", caches, 0, "chosen")
    assert a == b
    assert a.endswith("2+2=4") and "\n- " in a
    # Remove the tags: the English skeleton comes back unchanged.
    assert a.replace("<ko>", "") == TEXT


def test_codeswitch_rate_extremes():
    caches = cs_caches([TEXT])
    assert pm.codeswitch_text(TEXT, "zh", caches, 0, "query", rate=0.0) == TEXT
    full = pm.codeswitch_text(TEXT, "zh", caches, 0, "query", rate=1.0)
    assert full == pm.join_segments(pm.split_segments(TEXT), "ms", caches["zh"])


def test_codeswitch_mixes_about_half_of_the_segments():
    texts = [f"Sentence number {i} is here." for i in range(400)]
    caches = cs_caches(texts)
    switched = sum(pm.codeswitch_text(t, "ms", caches, 0, "query").startswith("<ms>") for t in texts)
    assert 150 < switched < 250


def test_cs_version_pairs_each_conversation_with_one_partner_language():
    its = [{"query": f"Question {i}. More text here.", "chosen": f"Answer {i}. Detail.", "reject": "No."}
           for i in range(6)]
    caches = cs_caches([it[k] for it in its for k in ("query", "chosen", "reject")])
    out = pm.version_interactions(its, "cs", caches)
    assert len(out) == len(its)
    for i, it in enumerate(out):
        tags = {t for t in ("<ko>", "<zh>", "<ms>") for f in it.values() if t in f}
        assert tags <= {f"<{pm.CS_PARTNERS[i % 3]}>"}
    assert "cs" in pm.VERSIONS


# --------------------------------------------------------------------------
# End to end: eval and handcheck on synthetic outputs
# --------------------------------------------------------------------------


def _fake_repo_eval():
    def parse(raw):
        return _safe_json(raw)

    def calculate_score(obj, checklist):
        res = obj.get("results", []) if isinstance(obj, dict) else []
        return float(sum(1 for r in res if r.get("answer") == "yes")) if res else None

    return SimpleNamespace(parse_output_safely=parse, calculate_score=calculate_score)


def test_eval_end_to_end_on_synthetic_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "OUT", str(tmp_path))
    monkeypatch.setattr(pm, "repo_eval", _fake_repo_eval)
    rng = random.Random(0)
    users, pairs = [], []
    for u in range(12):
        its = [{"query": f"User {u} asks thing {i}.", "chosen": f"Good answer {i}.", "reject": "Bad."}
               for i in range(3)]
        users.append({"user_id": f"u{u}", "header": "", "sep": "\n", "footer": "", "interactions": its})
        for _t in range(3):
            pairs.append({"instance_id": len(pairs) + 1, "user_id": f"u{u}", "query": "q",
                          "chosen": "c", "reject": "r"})
    json.dump(users, open(tmp_path / "users.json", "w"))
    json.dump(pairs, open(tmp_path / "pairs.json", "w"))
    texts = [it[k] for u in users for it in u["interactions"] for k in ("query", "chosen", "reject")]
    segs = pm.segments_to_translate(texts)
    for lang in pm.NLLB_CODES:
        json.dump({s: f"[{lang}] {s}" for s in segs}, open(tmp_path / f"trans_{lang}.shard0.json", "w"))
        json.dump({f"[{lang}] {s}": s if rng.random() < 0.7 else "something else" for s in segs},
                  open(tmp_path / f"back_{lang}.shard0.json", "w"))

    gp, ck, jp, jc, pw = [], [], [], [], []
    ck_ok = json.dumps({"checklist": [{"criterion": "short"}, {"criterion": "friendly"}]})
    for v in pm.VERSIONS:
        skill = 0.8 if v == "en" else 0.65
        for u in users:
            gp.append({"user_id": u["user_id"], "version": v, "output": "The user prefers short answers.",
                       "finish": "stop"})
        for pr in pairs:
            iid = pr["instance_id"]
            right = rng.random() < skill
            ck.append({"instance_id": iid, "version": v, "output": ck_ok})
            for rt in ("chosen", "reject"):
                win = (rt == "chosen") == right
                s = 8 if win else 4
                jp.append({"instance_id": iid, "version": v, "rt": rt,
                           "output": json.dumps({"reasoning": "x", "score": s}),
                           "dist": {str(k): (0.7 if k == s else 0.3 / 9) for k in range(1, 11)}})
                yes = "yes" if win else "no"
                jc.append({"instance_id": iid, "version": v, "rt": rt,
                           "output": json.dumps({"results": [{"answer": yes}, {"answer": "yes"}]})})
            pa = 0.9 if right else 0.2
            pb = 0.3 if right else 0.8
            pw.append({"instance_id": iid, "version": v, "rt": "AB", "dist": {"A": pa, "B": 1 - pa},
                       "output": json.dumps({"preferred": "A" if pa > 0.5 else "B"})})
            pw.append({"instance_id": iid, "version": v, "rt": "BA", "dist": {"A": pb, "B": 1 - pb},
                       "output": json.dumps({"preferred": "A" if pb > 0.5 else "B"})})
    for name, rows in [("gp", gp), ("checklist", ck), ("judge_plain", jp), ("judge_ck", jc),
                       ("judge_pair", pw)]:
        pm.append_jsonl(str(tmp_path / f"{name}.shard0.jsonl"), rows)

    pm.stage_eval(None)
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    for heading in ("## 1. Accuracy", "## 2. Change against English", "## 3. Robustness",
                    "## 4. Diagnostics", "## 5. Translation quality"):
        assert heading in md
    for label in pm.SETTINGS.values():
        assert label in md
    res = json.loads((tmp_path / "results.json").read_text())
    assert set(res["settings"]) == set(pm.SETTINGS)
    for k in pm.SETTINGS:
        assert res["settings"][k]["en"]["n"] == len(pairs)
    assert res["qe"]["n_users"] >= 6
    assert "Confirmatory test" in md
    for k in pm.SETTINGS:
        for v in pm.VERSIONS[1:]:
            r = res["settings"][k][v]
            # The exploratory family (25 tests) is never less strict than the per-setting family.
            assert r["p_holm_all"] >= r["p_holm"] - 1e-12
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["config"]["versions"] == pm.VERSIONS
    assert len(manifest["pcheck_ml_sha256"]) == 64

    pm.stage_handcheck(None)
    rows = (tmp_path / "handcheck.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("sample,lang")
    assert any(r.startswith("lowest_chrF") for r in rows)



def test_digits_are_one_token_decides_the_geval_readout():
    class Tok:
        def __init__(self, split):
            self.split = split

        def encode(self, text, add_special_tokens=True):
            return list(text) if self.split else [text]

    assert pm.digits_are_one_token(Tok(split=False))  # Llama 3: "10" is one token
    assert not pm.digits_are_one_token(Tok(split=True))  # Qwen2.5: "1", "0"


def test_global_holm_covers_every_setting_and_language():
    S = {"a": {"ko": {"p_mcnemar": 0.01}, "zh": {"p_mcnemar": 0.04}},
         "b": {"ko": {"p_mcnemar": 0.03}, "zh": {"p_mcnemar": None}}}
    pm.add_global_holm(S)
    assert S["a"]["ko"]["p_holm_all"] == pytest.approx(0.03)
    assert S["b"]["ko"]["p_holm_all"] == pytest.approx(0.06)
    assert S["a"]["zh"]["p_holm_all"] == pytest.approx(0.06)
    assert "p_holm_all" not in S["b"]["zh"]


def test_a_second_judge_writes_to_its_own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "JUDGE_TAG", "_qwen")
    monkeypatch.setattr(pm, "OUT", str(tmp_path))
    pm.append_jsonl(pm.p(f"judge{pm.JUDGE_TAG}_plain.shard0.jsonl"), [{"key": "x"}])
    assert (tmp_path / "judge_qwen_plain.shard0.jsonl").exists()

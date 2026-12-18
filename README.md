# P-Check multilingual test

Does a personalized LLM judge get less accurate when a user's past conversations are not in English?

This experiment tests [P-Check](https://arxiv.org/abs/2601.02986) (Seo and Lee, ACL 2026; [code](https://github.com/tommyEzreal/P-Check_)), which turns a user's chat history into a weighted checklist and uses it to judge which of two answers that user would prefer. The paper's benchmarks are mostly in English. Many real users write in more than one language, so this test keeps everything fixed except the language of the history: Korean, Chinese, Malay, or a mix of languages across conversations.

It needs no training and runs on Kaggle's free GPUs, so the whole test costs $0.

Version 2 adds the evaluation methods that current LLM-as-a-judge papers use, so a result from this test can be trusted and compared: probability-weighted (G-Eval) scores, a position-swapped pairwise judge, user-clustered confidence intervals with exact McNemar tests and Holm correction, round-trip translation-quality checks, a code-switched history condition and a run manifest. See [Methods added in v2](#methods-added-in-v2).

## Status

**The pipeline is built and tested without a GPU. The GPU run has not been done yet, so there are no results.** When it is done, the accuracy table and the hand-checked translation sample will go in `results/`, and this section will summarize them. Nothing in this repository should be read as a finding until then.

## Planned analysis

- Accuracy of choosing the user's preferred answer, for each of six history versions, in five judge settings (plain score, plain score read as a G-Eval expected value, P-Check checklist, pairwise with both orders, pairwise probability averaged over both orders).
- The paired difference from English for each version, with a 95% confidence interval that resamples users, an exact McNemar p-value and a Holm correction across the five comparisons in each setting.
- The decision flip rate: how often the judge's decision on the same pair changes when only the history language changes.
- Translation quality: round-trip chrF for every translated segment, a sensitivity check on the better-translated half of the users, and a hand check of a random sample plus the worst segments.

## Files

| File | What it is |
| --- | --- |
| `pcheck_multilingual_kaggle.ipynb` | The notebook. Upload it to Kaggle and run it. |
| `pcheck_ml.py` | The same pipeline code the notebook writes out. It's here so you can read it more easily. |
| `tests/` | CPU-only tests for the parts that need no model |

## How to run

1. Go to kaggle.com, then *Create → New Notebook → File → Import Notebook*, and pick the `.ipynb` file.
2. Under *Settings*, set *Accelerator* to **GPU T4 x2** and turn *Internet* on.
3. On Hugging Face, accept the Llama 3.2 3B Instruct and Llama 3.1 8B Instruct licenses. Make a read token.
4. In Kaggle, open *Add-ons → Secrets* and add the token with the name `HF_TOKEN`.
5. Click *Save Version → Save & Run All*. It takes roughly 3–5 hours, and you can close the browser while it runs.
6. When it finishes, open the version's *Output* tab and download `out/results.md` and `out/handcheck.csv`.

A 5-user smoke test runs first, so a setup problem shows up in about 20 minutes. If any stage fails, the error is in the log files next to `out/`.

## Design

- **Users:** 100 PRISM test users, picked at random with seed 42. That gives 377 chosen-vs-rejected test pairs and 1,039 past conversations.
- **History versions:**
  - English (the original)
  - Korean, Chinese and Malay, each translated with NLLB-200 (600M distilled)
  - Mixed: past conversation 1 is in English, 2 in Chinese, 3 in Malay, 4 in Korean, and so on. This is mixing between conversations.
  - Code-switched (new in v2): each conversation pairs English with one other language (Chinese, Malay, Korean in turn), and each sentence-level segment is in English or that language with probability 0.5. The choice is a fixed hash of the segment, so every run builds the same history. This is switching between sentences inside one conversation. It reuses the cached translations, so it adds no translation time. It is still not switching inside a sentence.
- **What stays in English:** the test question and both candidate answers. So any change in accuracy comes from the history language alone.
- **Same content in every version:** if a long history doesn't fit in the 16K-token context, the oldest conversations are dropped. The same ones are dropped in every language version.
- **Profile (GP):** the paper uses GPT-4o-mini. Here Llama-3.1-8B-Instruct (4-bit AWQ) writes it, using the repo's own prompt.
- **Checklist:** the paper uses its *trained* Llama-3.2-3B. Here the *base* model is used, with the repo's prompt plus a note on the JSON output format. Don't compare your accuracy with the paper's; compare the languages with each other.
- **Judge:** Llama-3.1-8B-Instruct (4-bit). It runs in three ways:
  - *Plain*: one 1–10 score per answer from the profile. This prompt is our own. The score is read two ways: the integer the model wrote, and the G-Eval expected score from the probabilities of the ten score tokens.
  - *Checklist*: the repo's per-criterion scoring prompt, with the repo's weights (Essential 1.0, Important 0.7, Optional 0.3).
  - *Pairwise* (new in v2): the judge sees both answers and picks A or B. Each pair is asked twice with the answers swapped. A pair counts as a win only if the chosen answer wins in both orders; the probability version averages P(chosen) over the two orders.
- **Settings:** greedy decoding (temperature 0) so runs repeat. The repo uses 1.0.
- **Metric:** a pair counts as correct when the chosen answer scores higher than the rejected one. Ties count as wrong, as in the repo's `eval.py`. Each accuracy comes with a 95% bootstrap confidence interval that resamples users, and each version also gets a paired difference against English with an exact McNemar test (Holm-corrected).
- **How small a drop it can detect:** with about 377 pairs and about 30% of pairs changing outcome between two languages, a difference against English needs to be roughly 8 points to be detected 80% of the time at the 5% level. `results.md` prints this figure from the real discordance rate after the run.

## Methods added in v2

| Problem in v1 | What v2 does | Source |
| --- | --- | --- |
| A 1–10 integer score gives many ties, and ties count as wrong. That adds noise unrelated to language. | Reads the probability of each score token and uses the expected score. Both readings are reported. | G-Eval, Liu et al., EMNLP 2023 ([arXiv 2303.16634](https://arxiv.org/abs/2303.16634)) |
| Scoring each answer alone cannot tell whether the judge prefers the right one when it sees both. | Adds a pairwise judge, asked in both orders, so position bias cancels out. Reports how often the two orders agree. | Zheng et al., NeurIPS 2023 ([arXiv 2306.05685](https://arxiv.org/abs/2306.05685)); Wang et al., ACL 2024 ([arXiv 2305.17926](https://arxiv.org/abs/2305.17926)) |
| Bootstrap resampled single pairs, but pairs from one user share one profile, so intervals were too narrow. | Cluster bootstrap over users. | Miller, 2024, "Adding Error Bars to Evals" ([arXiv 2411.00640](https://arxiv.org/abs/2411.00640)) |
| No significance test, and five languages tested at once. | Exact McNemar test for each paired comparison, Holm correction within each judge setting, and the decision flip rate. | McNemar 1947; Dietterich 1998; Holm 1979 |
| Translation quality was checked only by hand on 40 rows. | Every segment is translated back to English and scored with chrF. Results are re-run on the better-translated half of users, and the worst segments go into the hand check. | chrF, Popović, WMT 2015; round-trip QE, Moon et al., EAMT 2020 |
| Mixing languages only between conversations. | Adds a sentence-level code-switched version. | Winata et al., ACL Findings 2023 (code-switching survey) |
| Llama-3.1-8B writes each user's profile and also judges with it, which invites self-preference bias. | Optional second judge from another family (Qwen2.5-7B-Instruct AWQ) scores the same profiles; set `RUN_SECOND_JUDGE = True` in the notebook. Its files and `results_qwen.md` never overwrite the first judge's. The G-Eval readout is switched off automatically for tokenizers that split "10" into digits. | Panickssery et al., NeurIPS 2024 (self-preference) |
| Five judge settings × five languages are 25 tests; correcting within each setting alone is too lenient if any of them is read as a finding. | One confirmatory test is fixed in the code before the run (pairwise, P(chosen) averaged, Holm over its 5 languages). Every other column is labelled exploratory and Holm-corrected over all 25 tests. | Pre-registration practice; Holm 1979 |
| The pipeline could not resume after a run was killed mid-write. | Cut-off JSONL lines are skipped and regenerated; caches and results are written atomically. | engineering review, Dec 2026 |
| A result could not be traced to the exact code and libraries. | `manifest.json` records the code hash, library versions, models, settings and P-Check commit. | |

## Tests

The parts that need no model run on CPU and in CI on every push:

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

They check that the rebuilt prompts match the originals, that only the history is translated, that every language version keeps the same conversations, that ties count as wrong, and that the notebook embeds the same `pcheck_ml.py` as this repository.

The v2 tests (`tests/test_research_upgrades.py`) also check the G-Eval readout on fake token probabilities, that the swapped pairwise judge cancels a constant position bias, McNemar and Holm against known values, that the cluster bootstrap widens when pairs within a user agree, that chrF matches sacreBLEU, that the code-switched version is deterministic, and a full `eval` and `handcheck` run on synthetic model outputs.

## What was tested before delivery

Tested without a GPU:
- History parsing and rebuilding. The rebuilt prompts match the original GP prompts exactly for all 362 users.
- Translation segmenting and rejoining, sharding and resuming, and building every prompt.
- Scoring and the results table, using fake model outputs (45 tests in total).

Not tested, because no GPU was available while this was written:
- The vLLM install on Kaggle
- Model downloads
- NLLB speed and translation quality
- Real run times. v2 adds a back-translation pass and a pairwise judge, so expect roughly 5–7 hours instead of 3–5.
- Reading token log-probabilities from vLLM 0.8.3 on Kaggle (if they come back empty, the G-Eval and pairwise-probability columns are blank and the other settings still work)

The smoke test is there to catch these early.

## Limits

- The checklist writer is the untrained base Llama-3.2-3B, not the paper's trained model, so absolute accuracy is not comparable with the paper. Only the languages are compared with each other.
- Machine translation adds its own errors; the hand check is there to estimate how much.
- "Mixed" means each past conversation is in one language. "Code-switched" switches between sentences, not inside a sentence.
- Round-trip chrF also measures how well NLLB translates back into English, so it is a rough quality signal, not a replacement for the hand check. A learned quality-estimation model such as COMET-Kiwi would be stronger but needs a gated model and more GPU time.
- The pairwise prompt and the plain prompt are our own, not from the P-Check repository.

## Next steps

1. Run the test and publish the results, whatever direction they go.
2. If accuracy drops, try a low-cost fix: QLoRA fine-tuning of the 3B checklist model on mixed-language histories, compared with the English-only model.
3. Replace round-trip chrF with a learned quality-estimation model (COMET-Kiwi) if GPU time allows.
4. Extend to code-switching inside a sentence, building on work on English–Korean code-switching ([arXiv 2410.18436](https://arxiv.org/abs/2410.18436), EMNLP Findings 2025).

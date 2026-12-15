# CardShift-CN

**Paper update v1.1.0** · [First replies, lexical controls and exact label sensitivity](audit_v11/README.md). Run `python audit_v11/check.py --data ../CardShift-CN-data` after the quick start. The dataset and example browser stay at v1.0.0.

**Can a shopping assistant tell which of two requests the same product satisfies?** Change 黄 (yellow) to 白 (white) in a request about chicks. A tuned model names the correct color and still accepts both requests. Compare [CS0779 and CS0344](https://aresml-arch.github.io/CardShift-CN/#pairs/CS0779/CS0344) or inspect the [photograph](https://github.com/AresML-arch/CardShift-CN-data/blob/v1.0.0/images/c2/c29ec366509af68cdf5dd68a8c5f67791a31d7f312ec27aadf718dd6912761cb.jpg).

[Browse examples](https://aresml-arch.github.io/CardShift-CN/) · [Dataset](https://github.com/AresML-arch/CardShift-CN-data/tree/v1.0.0) · [Data statement](DATA.md) · [Scoring guide](#score-your-model) · [Apache-2.0](LICENSE)

| What you can check | Records | Evidence |
|---|---:|---|
| Recompute the historical tables, including Tuned | 3,383 | [Numeric archive](archive/) and [reference results](archive/expected.json) |
| Inspect the screened inputs | 3,280 plus 193 alternate phrasings | [2,168 images, requests and labels](https://github.com/AresML-arch/CardShift-CN-data/tree/v1.0.0) |
| Run the public prompt in three layouts | 3,473 inputs per model | [Scores](scores/) and [reports](reports/) for Qwen3.5-2B and InternVL3.5-8B |
| Check selection and prompt sensitivity | Same released IDs within each comparison | [Recalculation code](cardshift/audit.py) |

The tuned checkpoint is private. On the 749 historical same-card pairs, it solved 160 pairs from text and 516 with the image last. Restricting these archived scores to the 726 released pairs yields 151 and 499. The fresh runs use a neutral provider name and the two public checkpoints. All labels come from historical, model-assisted review.

## Quick start

Use Python 3.11 or 3.12. The historical check needs only NumPy and runs on CPU without downloading photographs.

```bash
git clone --depth 1 --branch v1.1.0 https://github.com/AresML-arch/CardShift-CN.git
cd CardShift-CN
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -s tests
```

For the complete check, keep the two repositories side by side. This verifies every data file, recomputes the historical tables, scores both new runs and replays the comparisons on identical IDs.

```bash
git clone --depth 1 --branch v1.0.0 https://github.com/AresML-arch/CardShift-CN-data.git ../CardShift-CN-data
python verify.py --data ../CardShift-CN-data
python -m cardshift score scores/qwen-base.jsonl --out qwen-check.json
```

ZIP downloads also work. Rename the extracted folders to `CardShift-CN` and `CardShift-CN-data`. If you use a different dataset directory, pass `--data PATH` to each command. Open `docs/index.html` in a browser to inspect images locally with the default folder names. The static viewer can also run online. It has no analytics, sign-in or submission step.

## Score your model

Read only [the input file and photos](https://github.com/AresML-arch/CardShift-CN-data/blob/v1.0.0/inputs.jsonl) during prediction. Write one JSON object per line with an input ID, mode and integer from 0 through 4. Use `null` for failure. IDs are independent of row order.

```jsonl
{"id":"CS0779","mode":"text","score":2}
{"id":"CS0779","mode":"image_last","score":4}
{"id":"CS0344","mode":"image_last","score":2}
{"id":"CS0344","mode":"image_first","score":null}
```

These four values illustrate the format. Missing outputs remain missing. We reject duplicates, unknown IDs, unknown modes and invalid scores. Score a prediction file or generate a CPU example.

```bash
python -m cardshift lexical --out outputs/overlap.jsonl
python -m cardshift score outputs/overlap.jsonl --out outputs/example.json
python -m cardshift score my_predictions.jsonl --out my_results.json
```

The example accepts any nonzero bigram overlap. Ranking reports also include the continuous lexical baseline used in the paper. See [DATA.md](DATA.md) for matched denominators, thresholding and intervals.

## Run a public model

Use a separate CUDA environment with vLLM 0.17.0. The experiments used H20 GPUs, BF16 and an 8,192-token context. The launcher binds to loopback. Preview the command with `--show`. Pinned revisions, processor settings and the historical training recipe are in [protocol.json](archive/protocol.json).

```bash
python -m pip install vllm==0.17.0
python serve.py qwen-base
```

After the server is ready, open a second terminal in the code folder. Omit `--ids` for all 3,473 inputs and choose a fresh output path for each run.

```bash
python -m cardshift predict --family qwen --model qwen-base --ids CS0779 CS0344 CS1380 CS0081 --out outputs/qwen-demo.jsonl
python -m cardshift score outputs/qwen-demo.jsonl --out outputs/qwen-demo.json
```

For InternVL, review the [pinned implementation](https://huggingface.co/OpenGVLab/InternVL3_5-8B/tree/9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79) before opting in to its code. Stop the previous server, then run `python serve.py internvl --allow-internvl-code`. Use `--family internvl --model internvl` in the second terminal. A verified local checkpoint directory can be passed to the server using `--path`.

For another local, OpenAI-compatible model, provide `--family custom --model NAME --endpoint http://127.0.0.1:8000/v1`. That mode omits model-specific token verification. The client stores raw responses in a local `.audit` file. Keep it private. It never sends the reference file. Greedy decoding can still vary across serving batches. The score replay checks exact recorded decisions.

## Reuse

Cite *CardShift-CN, evaluation data and protocol, v1.0.0 (2026)* and the version you used. See [NOTICE](NOTICE) and the [dataset notice](https://github.com/AresML-arch/CardShift-CN-data/blob/v1.0.0/NOTICE). The release includes evaluation code, prompts, screened data and numeric predictions. It omits the private training corpus, tuned weights and raw model replies. Third-party models and libraries retain their own licenses.

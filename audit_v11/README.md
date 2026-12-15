# CardShift-CN · First-response audit (v1.1.0)

The inputs and references stay at [data v1.0.0](https://github.com/AresML-arch/CardShift-CN-data/tree/v1.0.0). The analysis adds two controls to same-card evaluation. First, hold a request fixed and compare different products from its retrieval list. Second, rebuild all same-card pairs after each hypothetical reference change. The exact calculation counts one edit per record, including when the record affects several pairs.

## Reproduce the paper

Use Python 3.12. Run these commands from the repository root with the data directory beside it. The first two commands need only NumPy. The optional refit uses the pinned scientific Python packages.

```sh
python -m pip install -r requirements.txt
python audit_v11/check.py --data ../CardShift-CN-data
python -m pip install -r audit_v11/requirements.txt
python audit_v11/check.py --refit --data ../CardShift-CN-data
```

The quick check verifies file hashes, replays the first responses and runs the reference stress test, including 48 comparisons with exhaustive enumeration on small problems. The full check also refits all probes for the main random seed and five additional splits. The root-level v1.0.0 replay is separate. It uses first valid replies after retries and includes the additional request frames.

## What the files mean

* [Lexical probes](lexical.py) use only the 1,829 released single cards. Fold groups link identical product IDs, image paths or request strings transitively. For each of five test folds, the procedure fits its own character TF–IDF vocabulary and logistic classifier on the other four partitions. The two-channel probe concatenates independently encoded request and listing features. [OOF scores](inputs/oof.jsonl) are class-1 probabilities on the held-out partition. [Seed checks](inputs/probes.json) are descriptive. These models have supervised access to other evaluation labels. Keep them off zero-shot leaderboards.
* [First-reply metrics](metrics/report.json) cover 3,280 original inputs in three layouts. Each of the five files named by model and prompt has 9,840 rows. The two public full-prompt configurations reuse first replies from the earlier run, including initially invalid replies. The compact runs and the task-tuned full-prompt run are new. All use the same provider-neutral prompt within each length. The short prompt preserves the hard-condition threshold while compressing rules, examples and detail. Treat it as a joint intervention.
* Strict parsing demands the complete scoring JSON. The separate unfenced parser allows exactly one outer Markdown code fence using [the existing contract](../cardshift/contract.py). No retry replaces an invalid first reply. A null score fails the end-to-end metric and stays out of conditional accuracy. A comparison of parsed outputs uses their intersection. All differences are second arm minus first arm, in proportions.
* [Membership](inputs/split.json) separates the earlier diagnostic products and rows linked by identical requests, files or product identifiers from remaining products. The fixed compact prompt comes from the earlier 200-card diagnostic. This retrospective split isolates those products. The collection had previously been scored. It is not a newly collected human validation set.
* In [replay.py](replay.py), the nonpositive-margin subset contains pairs where the request-only probability for the positive is no greater than that for the negative. This is a diagnostic conditional on one classifier. Markers are literal strings, not semantic labels. A same-request comparison includes all positive-by-negative combinations of observed candidates, averages within a query and then across queries. Every observed candidate must have both valid scores. Complete lists are reported separately. The two tasks have different requests and denominators.
* [Stress results](metrics/stress.json) cover all within-card combinations of available original records. Group by product, photograph, listing and visual category, hold predictions fixed, enumerate binary flips or flips plus exclusions, and rebuild all opposite-label pairs. [The dynamic program](stress.py) minimizes the image-last minus text-only joint success count at each edit budget. The first nonpositive gap with a nonempty denominator is the exact minimum. These are worst-case sensitivity calculations, not estimates of label error. The archive row uses the original private-prompt scores. The other rows use unfenced first replies.
* [History](inputs/history.json) gives aggregate review and retrieval counts. Of 1,520 positions with candidate evidence, four had unresolved judgments, leaving 1,516 positions before deduplication. The provider's original collection database and historical annotations are private. The 811-item confirmation set and any new human returns are outside this release.

## Run an open checkpoint again

Start the server from the root as in [the main instructions](../README.md#run-a-public-model). For InternVL, review its pinned source and opt in before starting. In a second terminal use one command per prompt. Omit the limit for the complete original-input run. Use `--model internvl` with the InternVL server.

```sh
python audit_v11/first.py --model qwen-base --prompt full --limit 4 --out outputs/full.jsonl
python audit_v11/first.py --model qwen-base --prompt short --limit 4 --out outputs/short.jsonl
```

The client runs on loopback, uses the published image bytes, checks visual block placement and writes response traces to a local .audit file. Keep that file private. Serving batches and software versions can affect fresh responses. The archived task-tuned configuration is available for score replay only. No training examples, weights or private paths are included.

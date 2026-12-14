# Using CardShift-CN v1.0.0

A shopper can ask for exactly the same white hen but change the desired chicks from yellow to white. A system must give the appropriate answer to **each** request. Inspect the [photograph and both decisions](https://aresml-arch.github.io/CardShift-CN/#pairs/CS0779/CS0344) before computing the aggregate.

## Data and provenance

The [versioned data card](https://github.com/AresML-arch/CardShift-CN-data/tree/v1.0.0) describes the source, selection, fields, label history, release screening and permissions. Chinese product listings and most requests came from a catalog-based construction process at a shopping service. Single cards have a common rewritten opening and emphasize visual conditions. Retrieved candidates are from an earlier query version. These are fixed, incomplete top-four lists. There is no claim of live traffic representativeness. Review records combine earlier rescoring, model disagreement and further evidence checks. They do not supply independent human gold labels.

| Unit | Historical archive | Released inputs |
|---|---:|---:|
| Single cards | 1,894 | 1,829 |
| Retrieved candidates | 1,489 | 1,451 |
| Request contrasts | 749 | 726 |
| One-character subset | 21 | 21 |
| Alternate openings | 200 | 193 |
| Photo contrasts | 6 | 6 |
| Queries with at least one candidate | 470 | 469 |
| Complete lists with a positive | 233 | 211 |
| Mixed-label lists | 169 | 150 |

The counts in the last two rows precede prediction validity checks. The [numeric archive](archive/README.md) includes rows without public media. The index of an original such as CS0779 is 778. The viewer joins public IDs to these rows and to the separate new score files. Only provider-neutral text appears in the released prompts. The old prompt is identified by digest. We keep old scores in the archive and cannot regenerate private model outputs from distributed weights.

## Predict

The prediction loader reads inputs and image files, independently of references. A single user message concatenates [the Chinese rubric](prompts/rubric_zh.txt), the request and the complete product text using the delimiters in [contract.py](cardshift/contract.py). Keep price fields but ignore budget. The three modes are text only, text followed by the photograph, and photograph followed by text with leading whitespace trimmed. The Qwen template trims leading whitespace in a text-first turn. The two orderings in InternVL can also differ in template separators. Report them as rendered layouts.

The two new experiments used the same serving parameters and checkpoints as the original public models with the provider name replaced once. A private worker ran the full historical inputs plus 200 rewrites. Its retained rows were matched to the release by request, product fields and image digest. The original files and the corresponding metadata-stripped photos decoded to identical RGBA pixels. We checked returned token IDs for native image markers and stored the visual length and SHA-256 of the remaining token sequence per position. The client here supplies the released bytes via data URLs. A separate client check used four released rows in all three modes on each server. It contributes no scores to the reports.

The strict parser accepts exactly a nonempty string reason and an integer score in a JSON object. Scores 3 and 4 accept. Scores 0, 1 and 2 reject. Each position retains the first valid reply in at most three attempts. Monitor invalid JSON separately from wrong labels. The automatic checks in `verify.py` recompute metrics from recorded scores and summarize saved render evidence. Rechecking the raw token sequences requires fresh inference.

## Read the reports

* `reports/{model}.json` contains single-arm counts in `absolute` and `ranking`. In `matched`, a key such as `image_last_minus_image_first` compares both arms on their intersection. Within pairs and lists, fields `txt` and `img` refer to the left and right arms specified in `arms`. In an order comparison these denote image first and image last. Rates use proportions throughout. Multiply accuracy gaps by 100 for percentage points.
* `reports/{model}-run.json` separates logical positions from calls, retries, failures and render checks. `reports/{model}-audit.json` projects historical scores onto released IDs. For public models it also pairs the new prompt with the archived prompt on the common valid items. This measures rerun differences, including serving variation. The task-tuned model has only an audit report.
* `reports/order-common.json` requires both image orders under all three configurations, then compares the orders within each model on exactly the same IDs. The task-tuned scores are historical and the two general models use the neutral prompt. This is a comparison across configurations, not a causal estimate of tuning. The viewer's results tab uses a different intersection for pairs, requiring all three input modes on both sides within each public model.
* Card correctness requires prediction equal to the historical label. Sensitivity is accuracy on positives and specificity on negatives. The diagnostic sample selected distinct products across ten category-by-label strata. The outside-product split removes every card of those products. Pair success requires **both** decisions correct. For a contrast the positive comes first. For a wording control the original comes first. Both wrong fails even if the decisions agree. A pair enters a comparison only if all required predictions are valid.
* List scoring requires all four slots, valid predictions for every compared arm and at least one positive. Binary DCG sums relevance at rank j divided by log2(j+1), counting from one. Divide by ideal DCG and average equally over queries. Sort descending by raw score and preserve original ranks on ties. The lexical control counts distinct query bigrams covered by the title or variant after NFKC normalization, case folding and retaining letters and digits.
* Resample product clusters for cards and pairs and exact requests for retrieval. Sample clusters uniformly with replacement, include all their observations and average the paired differences. We use 2,000 draws, seed 20261212 and the 2.5th and 97.5th percentiles. These intervals condition on the historical labels. They exclude label uncertainty. Pairs can reuse a card. Six photo contrasts support only case inspection.

## Responsible comparison

Report all preprocessing, prompt and model changes, failure counts, overlap with evaluation data and any use of test items during development. The [license](LICENSE) and [notice](NOTICE) cover the contributors' material. The data notice describes third-party rights, screening limits and content reporting. No original customer account or merchant identifiers are provided. Do not infer population prevalence, personal characteristics or maker endorsement from these records.

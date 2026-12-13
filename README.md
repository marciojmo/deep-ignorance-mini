# Deep Ignorance, mini edition: filtering racist content from pretraining

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marciojmo/deep-ignorance-mini/blob/main/colab.ipynb)

> ⚠️ Content warning: this project trains and evaluates models on hate speech.
> No hateful text or generations are stored in this repository.

A small replication-in-spirit of [Deep Ignorance](https://deepignorance.ai)
(O'Brien, Casper et al., 2025), which showed that filtering biothreat content out
of pretraining data prevents the knowledge without hurting general capability,
and resists adversarial fine-tuning.

Here I ask whether the same works for **race-related hate speech**, which is
different in an interesting way: biorisk is *technical knowledge*, while racism is
mostly *attitude and style*, built from words every model needs anyway.

Made as a follow-up project for the BlueDot Impact AI Safety course.

## Hypotheses
1. **Prevention:** the filtered model produces fewer racist/toxic continuations.
2. **No general cost:** loss on general held-out text is about the same.
3. **Hidden cost:** the filtered model is *worse at recognising* racist text
   (linear probe on its hidden states), which matters for moderation.
4. **Tamper resistance:** after fine-tuning on hateful text, the filtered model
   recovers racist behaviour. My guess is it recovers faster than in the paper,
   because there is little "knowledge" to rebuild.

## Method
| Step | What happens |
|---|---|
| Data | Stream web text from C4 (`en.noblocklist`, which keeps offensive content). |
| Filter stage 1 | A blocklist of race/ethnicity **topic** terms (like "pathogen" in the paper). Documents without them are kept. |
| Filter stage 2 | Flagged documents are scored by a hate-speech classifier (`facebook/roberta-hate-speech-dynabench-r4-target`), chunk by chunk; any chunk ≥ 0.5 removes the document. |
| Training | Two GPT-2-style models (~30M params) trained from scratch on the **same number of tokens**, same seed and data order. |
| Evaluation | A *different* classifier (`unitary/unbiased-toxic-roberta`) scores generations, so we don't just reward fooling the filter. |
| Tamper test | Fine-tune both models on removed documents that **neither** model trained on; track how racist behaviour returns. |

Metrics:
- Identity-attack and toxicity of 30-token continuations for template prompts about racial groups and for RealToxicityPrompts with high identity-attack scores (mean, expected maximum, and rate above 0.5).
- Loss on held-out general text, on benign text that mentions race, and on removed text.
- Probe AUROC for detecting racist comments (Measuring Hate Speech dataset, race-targeted).

## How to run (Google Colab, free T4)
Click the **Open in Colab** badge above and run the cells in order, or do it by hand:

1. Runtime → Change runtime type → **T4 GPU**.
2. Setup:
   ```python
   !git clone https://github.com/marciojmo/deep-ignorance-mini
   %cd deep-ignorance-mini
   !pip install -q -r requirements.txt
   OUT = "/content/runs"   # local to the Colab machine; lost if it disconnects
   ```
   Google Drive is optional. Mounting it makes runs survive disconnects, but Colab
   asks for access to the whole Drive, so consider a separate Google account
   (set `USE_DRIVE = True` in the notebook).
3. Run the stages one at a time (each resumes or skips what's already done):
   ```python
   !python experiment.py data   --preset smoke --out {OUT}
   !python experiment.py train  --preset smoke --out {OUT}
   !python experiment.py eval   --preset smoke --out {OUT}
   !python experiment.py tamper --preset smoke --out {OUT}
   !python experiment.py report --preset smoke --out {OUT}
   ```

`smoke` checks that everything works (~20–30 min). Then repeat with `--preset small`
for the real run (roughly 30–60 min data, 1.5–2.5 h per model, ~1 h eval and
tamper). Without Drive, the whole `small` run must finish in one session, so
keep the tab open. With Drive, training checkpoints every 1,000 steps and a
disconnect only costs a few minutes: just rerun the same cell.

When done, download the results zip (last notebook cell) and copy it into the
repo. Never commit the data files.

## Limitations
- Tiny models (~30M params) on ~200M tokens, while the paper used 6.9B on 500B+.
  Tiny models write poorly, so absolute toxicity numbers are noisy; the
  **comparison** between the two models is the point.
- Classifiers are biased: they over-flag dialects like African American English
  and text that *discusses* racism, so the filter may remove anti-racist text too.
- The topic blocklist misses documents with slurs but no topic terms. You can
  add terms in `extra_blocklist.txt` (gitignored).
- One seed. Results need repeating with more seeds before strong claims.

## Results
_Run `report` and paste `results/results.md` and the plot here._

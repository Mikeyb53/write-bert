# The Write BERT

**A teacher-in-the-loop essay grading assistant for 7th-grade writing.**
Paste an argumentative or informative essay. The Write BERT suggests a score with how sure it is, finds the evidence for each item in a real teacher's rubric (quoted word for word, or marked missing), and drafts feedback the teacher edits. The teacher always makes the final call.

▶️ **[Watch the 3-minute demo](https://youtu.be/H4Gi4gXqbcc)** · 🧪 **[Try it on Hugging Face](https://huggingface.co/spaces/MikeyB52/write-bert)**

Built for CSCI 222 at Harvard Extension School, then rebuilt as a public demo.

## Why "teacher in the loop"

A middle school English teacher tried an early version and was clear: she can't hand grading to a machine. What saves her time is the work around the grade: finding the evidence for each rubric item (for example, "where is the counter-argument?") and writing the first draft of the feedback. So the tool is built around three outputs:

1. **A suggested score with a confidence level.** Close calls, very short or very long essays, and essay types the model saw less of are flagged "read this one closely."
2. **An evidence table**, one row per rubric item: Met, Partly met, or Missing, with a direct quote from the essay. Any quote that isn't word for word in the essay is thrown out, so the tool can't invent evidence.
3. **Draft feedback**, grouped by rubric section, in a box the teacher edits and copies.

## How it works

| Part | What it does |
|---|---|
| Scoring model | [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) fine-tuned as a regression model on the public [PERSUADE 2.0](https://github.com/scrosseye/persuade_corpus_2.0) corpus (about 15,600 essays, grades 6 to 12, holistic scores 1 to 6) This is the model the demo runs. |
| Confidence | Calibrated on held-out PERSUADE essays: the further the raw score is from a whole number, the less often the rounded score matches the human score. |
| Evidence and feedback | An open instruction-tuned LLM (Llama 3.1 8B Instruct by default, through Hugging Face Inference Providers), prompted item by item with the teacher's rubric. |
| Text cleaning | Repairs garbled characters (for example, text pasted from "fancy font" generators) before scoring. |
| App | Gradio, hosted on a Hugging Face ZeroGPU Space. |

## Results

On 1,560 held-out PERSUADE 2.0 essays:

| Measure | Result |
|---|---|
| Agreement with human scores (quadratic weighted kappa) | **0.856** |
| Average miss | 0.34 points on the 1 to 6 scale |
| Exact match | 67% |
| Within one point | 99% |

These numbers apply to the PERSUADE test essays only.

**A private experiment: learning one teacher's grading.** Separately, the model was fine-tuned again on an anonymized set of actual student essays to learn an individual teacher's grading preferences. In 5-fold cross-validation on those 499 essays, it ranked essays better than a word-count baseline (rank correlation 0.50 vs 0.46) and missed by 5.7 percentage points on average, against 6.5 for guessing the class average. The set is small and the grades are tightly bunched, so this is a modest result. That model is not used in the demo, and no student essays or scores are in this repository.

![The modeling approaches compared](docs/modeling_approaches.png)

## What's in this repository

```
app/                          the Hugging Face Space
  app.py                      Gradio app: score, confidence, evidence, feedback
  textclean.py                text repair
  rubric.json                 the rubric (used with the teacher's permission)
  samples/                    three practice essays written for this demo (not student work)
  requirements.txt
notebooks/
  write_bert_public_training.ipynb    train on PERSUADE 2.0 (Colab)
  calibrate_confidence.ipynb          build calibration.json for the confidence level
  upload_model_to_huggingface.ipynb   publish the trained model
docs/
  modeling_approaches.png             the modeling approaches compared
```

## Run it yourself

1. Open `notebooks/write_bert_public_training.ipynb` in Google Colab with a GPU and run it top to bottom (on a T4, set `MAX_LEN = 768`).
2. Run `calibrate_confidence.ipynb`, then `upload_model_to_huggingface.ipynb`.
3. Create a Gradio Space, upload the `app/` files plus `calibration.json`, and set `MODEL_ID`, `HF_TOKEN` (needs "Make calls to Inference Providers") and `COMMENTS=on` under Settings → Variables and secrets.

## Privacy

No student essays, student scores or model outputs on student work are in this repository or the demo. The sample essays were written for this demo.

## Next steps

- Upload a whole class set and export grades and feedback.
- Class-level analytics (which rubric items a class is missing most).

## Credits

PERSUADE 2.0: Crossley, S. A., et al. (2024), CC BY 4.0. ModernBERT: Answer.AI and LightOn. Rubric: used with the teacher's permission.

Michael Benning · ALM, Data Science and Artificial Intelligence, Harvard Extension School (May 2027)

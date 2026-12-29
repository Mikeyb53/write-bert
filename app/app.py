"""The Write BERT: a teacher-in-the-loop essay grading assistant (demo).

A teacher pastes an essay and gets:
  1. a suggested overall score (1 to 6) with how sure the model is, from a ModernBERT model
     fine-tuned on the public PERSUADE 2.0 essays;
  2. an evidence finder: for each item in the teacher's rubric, the sentence that meets it
     (quoted word for word) or a note that it is missing, plus a drafted comment to edit.
The teacher reviews everything and makes the final call.
"""
import json
import os
import re
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from textclean import clean_text   # fixes garbled characters and fancy-font letters

try:                      # on Hugging Face ZeroGPU hardware, borrow a GPU only while scoring
    import spaces
    gpu = spaces.GPU(duration=20)
except ImportError:       # anywhere else (CPU, your own computer) this does nothing
    def gpu(fn):
        return fn

HERE = Path(__file__).parent

# ---------- settings (override with Space "Variables and secrets") ----------
MODEL_ID       = os.getenv('MODEL_ID', str(HERE / 'model'))       # Hugging Face model repo or local folder
FEEDBACK_MODEL = os.getenv('FEEDBACK_MODEL', 'meta-llama/Llama-3.1-8B-Instruct')
HF_TOKEN       = os.getenv('HF_TOKEN')                             # reads a private model; also pays for comments
COMMENTS_ON    = os.getenv('COMMENTS', 'off').lower() == 'on'     # the evidence finder uses paid Hugging Face credits
DAILY_LIMIT    = int(os.getenv('DAILY_LIMIT', '100'))             # most evidence-finder runs per day (UTC); 0 = no limit
_usage = {'day': None, 'count': 0}


def _within_daily_limit() -> bool:
    """Counts evidence-finder runs so visitors can't spend unlimited credits. Resets each day and on restart."""
    import datetime
    today = datetime.datetime.now(datetime.timezone.utc).date()
    if _usage['day'] != today:
        _usage['day'], _usage['count'] = today, 0
    if DAILY_LIMIT and _usage['count'] >= DAILY_LIMIT:
        return False
    _usage['count'] += 1
    return True
RUBRIC_FILE    = os.getenv('RUBRIC_FILE', str(HERE / 'rubric.json'))
CALIBRATION_FILE = HERE / 'calibration.json'                       # made by calibrate_confidence.ipynb
MAX_WORDS      = 1500

# ---------- scoring model ----------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, token=HF_TOKEN).eval()
if torch.cuda.is_available():
    model.to('cuda')


def _read_settings():
    """Use the MAX_LEN the model was trained with (saved by the training notebook)."""
    for folder in (Path(MODEL_ID), Path(MODEL_ID).parent):
        f = folder / 'run_settings.json'
        if f.exists():
            return json.loads(f.read_text())
    return json.loads(os.getenv('RUN_SETTINGS', '{"max_len": 768}'))


SETTINGS = _read_settings()
MAX_LEN = int(SETTINGS.get('max_len', 768))                 # length used in training
SCORE_LEN = max(MAX_LEN, int(os.getenv('SCORE_LEN', 2048)))  # read whole essays: scored better on long essays in the pilot
RUBRIC = json.loads(Path(RUBRIC_FILE).read_text())

# How often expert raters agreed with the rounded score, by how close the raw score was to a whole number.
# calibration.json (measured on 1,560 held-out public essays) replaces these starting estimates.
CALIBRATION = {
    'source': 'estimate',
    'bins': [  # distance of the raw score from the nearest whole number -> share of exact matches
        {'max_distance': 0.15, 'exact': 0.75},
        {'max_distance': 0.30, 'exact': 0.65},
        {'max_distance': 0.50, 'exact': 0.50},
    ],
    'within_one': 0.99,
}
if CALIBRATION_FILE.exists():
    CALIBRATION = json.loads(CALIBRATION_FILE.read_text())


@gpu
def predict_score(text: str) -> float:
    enc = tokenizer(text, truncation=True, max_length=SCORE_LEN, return_tensors='pt').to(model.device)
    with torch.no_grad():
        raw = model(**enc).logits.squeeze().item()
    return float(np.clip(raw * 5 + 1, 1, 6))     # model was trained on (score - 1) / 5


def confidence(raw: float, essay: str, essay_type: str):
    """Returns (level, exact-match rate, list of reasons to read closely)."""
    distance = abs(raw - round(raw))
    exact = next((b['exact'] for b in CALIBRATION['bins'] if distance <= b['max_distance'] + 1e-9),
                 CALIBRATION['bins'][-1]['exact'])
    level = 'High' if exact >= 0.70 else 'Medium' if exact >= 0.55 else 'Low'
    reasons = []
    if distance > 0.30:
        reasons.append(f'it is a close call between {int(np.floor(raw))} and {int(np.ceil(raw))}')
    if essay_type != 'Argumentative':
        reasons.append('the score model learned from argumentative essays, so scores for other essay types are rougher')
    if len(tokenizer(essay)['input_ids']) > SCORE_LEN:
        reasons.append('the essay is longer than the model reads, so the end was not scored')
    if len(essay.split()) < 150:
        reasons.append('the essay is very short')
    if reasons and level == 'High':
        level = 'Medium'
    if len(reasons) >= 2:
        level = 'Low'
    return level, exact, reasons


# ---------- evidence finder ----------
def _normalize(s: str) -> str:
    return re.sub(r'[^a-z0-9 ]', '', re.sub(r'\s+', ' ', clean_text(s).lower())).strip()


def quote_is_real(quote: str, essay: str) -> bool:
    q = _normalize(quote)
    return len(q) >= 8 and q in _normalize(essay)


def build_prompt(essay: str, essay_type: str) -> str:
    items = RUBRIC['essay_types'][essay_type]
    lines = '\n'.join(f'{i + 1}. [{it["section"]}] {it["item"]}: {it["look_for"]}' for i, it in enumerate(items))
    return (
        f'You are helping a {RUBRIC["grade_band"]} English teacher check a student\'s {essay_type.lower()} essay '
        f'against her rubric. The teacher makes every final decision; your job is to find the evidence.\n\n'
        f'Rubric items:\n{lines}\n\n'
        f'Return a JSON list with exactly {len(items)} objects, one per rubric item, in the same order. Keys:\n'
        f'"n" (the item number), "status" (one of {json.dumps(RUBRIC["statuses"])}), '
        '"quote" (the ONE sentence from the essay that best shows the item, copied EXACTLY, or "" if missing), '
        '"comment" (one or two sentences written to the student: specific, encouraging, and saying how to improve '
        'if not fully met).\nReturn only the JSON list.\n\n'
        f'ESSAY:\n"""\n{essay}\n"""'
    )


def find_evidence(essay: str, essay_type: str):
    """Returns (rows, note). Each row: section, item, status, quote, comment."""
    items = RUBRIC['essay_types'][essay_type]
    if not (COMMENTS_ON and HF_TOKEN):
        return [], 'The evidence finder is turned off in this copy of the demo.'
    if not _within_daily_limit():
        return [], ('The evidence finder has reached its limit for today, so it can be tried again tomorrow. '
                    'The score above is unaffected.')
    from huggingface_hub import InferenceClient
    client = InferenceClient(model=FEEDBACK_MODEL, token=HF_TOKEN, timeout=120)
    try:
        out = client.chat_completion(messages=[{'role': 'user', 'content': build_prompt(essay, essay_type)}],
                                     max_tokens=2000, temperature=0.1)
        text = out.choices[0].message.content
        answers = json.loads(text[text.index('['): text.rindex(']') + 1])
    except Exception as e:  # network, permission, quota, or unparseable answer
        resp = getattr(e, 'response', None)
        code = getattr(resp, 'status_code', None)
        detail = re.sub(r'hf_[A-Za-z0-9]+', 'hf_***', str(e))[:300]   # never show a token
        hint = {401: 'The HF_TOKEN secret is missing, wrong, or lacks permission to call Inference Providers.',
                402: 'The Hugging Face account is out of credits.',
                403: 'Access was refused: check that the Llama license was accepted and approved, and that the token may call Inference Providers.',
                404: 'No provider is serving this model name right now; set a different FEEDBACK_MODEL.'}.get(code, '')
        return [], (f'The evidence finder could not run this time ({type(e).__name__}'
                    f'{", status " + str(code) if code else ""}). {hint} Details: {detail} The score above is unaffected.')
    by_n = {}
    for pos, a in enumerate(answers):
        if not isinstance(a, dict):
            continue
        try:
            by_n[int(a.get('n', pos + 1))] = a
        except (TypeError, ValueError):
            by_n[pos + 1] = a
    rows, dropped = [], 0
    for i, it in enumerate(items, start=1):
        a = by_n.get(i, {})
        status = a.get('status') if a.get('status') in RUBRIC['statuses'] else 'Not checked'
        quote = str(a.get('quote', '')).strip()
        if quote and not quote_is_real(quote, essay):
            quote, dropped = '', dropped + 1
        rows.append({'section': it['section'], 'item': it['item'], 'status': status,
                     'quote': quote, 'comment': str(a.get('comment', '')).strip()})
    note = (f'{dropped} quote(s) were removed because they did not appear word for word in the essay; '
            'please check those items yourself.') if dropped else ''
    return rows, note


# ---------- presentation ----------
ICONS = {'Met': '✅ Met', 'Partly met': '🟡 Partly met', 'Missing': '❌ Missing', 'Not checked': '⚪ Not checked'}


def score_card(raw: float, essay: str, essay_type: str) -> str:
    rounded = int(round(raw))
    label = RUBRIC['score_labels'].get(str(rounded), '')
    level, exact, reasons = confidence(raw, essay, essay_type)
    if abs(raw - rounded) <= 0.25:
        range_text = str(rounded)
    else:
        other = rounded + 1 if raw > rounded else rounded - 1
        range_text = f'{min(rounded, other)} to {max(rounded, other)}'
    md = (f'## Suggested score: {rounded} out of 6\n'
          f'*{label}*  \n'
          f'**How sure:** {level}. Likely range: **{range_text}** (model output {raw:.1f}). '
          f'On similar test essays, expert raters gave exactly this score about {exact:.0%} of the time, '
          f'and within one point about {CALIBRATION["within_one"]:.0%} of the time.\n')
    if reasons:
        md += '\n> **Read this one closely:** ' + '; '.join(reasons) + '.\n'
    md += '\n**You make the final call.**'
    return md


def evidence_table(rows) -> str:
    if not rows:
        return ''
    out = ['| Section | Rubric item | Found? | Evidence from the essay |', '|---|---|---|---|']
    for r in rows:
        q = f'"{r["quote"]}"' if r['quote'] else '—'
        out.append(f'| {r["section"]} | {r["item"]} | {ICONS.get(r["status"], r["status"])} | {q.replace("|", "/")} |')
    return '\n'.join(out)


def feedback_text(rows) -> str:
    lines, section = [], None
    for r in rows:
        if r['section'] != section:
            section = r['section']
            lines.append(f'\n{section.upper()}')
        lines.append(f'- {r["item"]}: {r["comment"] or "(no comment drafted; please review this item)"}')
    return '\n'.join(lines).strip()


def run(essay: str, essay_type: str):
    essay = clean_text(essay or '')
    words = len(essay.split())
    if words < 50:
        return 'Please paste an essay of at least 50 words.', '', '', ''
    if words > MAX_WORDS:
        return f'Please paste an essay under {MAX_WORDS} words (this one has {words}).', '', '', ''
    raw = predict_score(essay)
    rows, note = find_evidence(essay, essay_type)
    return score_card(raw, essay, essay_type), evidence_table(rows), feedback_text(rows), note


SAMPLES = {p.stem.replace('_', ' ').title(): p.read_text() for p in sorted((HERE / 'samples').glob('*.txt'))}


def load_sample(name):
    text = SAMPLES.get(name, '')
    kind = 'Informative' if text.lower().startswith('[informative]') else 'Argumentative'
    return re.sub(r'^\[\w+\]\s*', '', text), kind


with gr.Blocks(title='The Write BERT') as demo:
    gr.Markdown(
        '# The Write BERT\n'
        'A grading assistant for 7th-grade essays. Paste an essay to get a suggested score with how sure the model is, '
        'plus the evidence for each rubric item and draft comments you can edit. '
        '**It suggests; the teacher decides.**\n\n'
        'Please do not paste real student work that includes names or other personal details.'
    )
    with gr.Row():
        with gr.Column(scale=3):
            essay_type = gr.Radio(['Argumentative', 'Informative'], value='Argumentative', label='Essay type')
            essay_in = gr.Textbox(label='Essay', lines=18, placeholder='Paste an essay here...')
            with gr.Row():
                sample_pick = gr.Dropdown(choices=list(SAMPLES), label='Or try a sample essay', scale=2)
                go = gr.Button('Check this essay', variant='primary', scale=1)
        with gr.Column(scale=3):
            score_out = gr.Markdown()
            evidence_out = gr.Markdown()
            comments_out = gr.Textbox(label='Draft feedback for the student (edit freely, then copy)', lines=14,
                                      interactive=True, buttons=['copy'])
            note_out = gr.Markdown()
    gr.Markdown(
        'Score: ModernBERT-base fine-tuned on the PERSUADE 2.0 corpus (Crossley et al., 2024; CC BY 4.0). '
        'Evidence and comments: an open instruction-tuned LLM guided by a 7th-grade teacher\'s rubric; '
        'any quote that does not appear word for word in the essay is removed. Built by Michael Benning.'
    )
    sample_pick.change(load_sample, sample_pick, [essay_in, essay_type])
    go.click(run, [essay_in, essay_type], [score_out, evidence_out, comments_out, note_out])

if __name__ == '__main__':
    demo.launch()

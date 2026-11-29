"""Compare Fire checkpoints with identical unprimed greedy decoding."""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CHECKPOINTS = {
    'Base': 'base_model_33M.pt',
    'SFT': 'sft_model_33M.pt',
    'DPO v1': 'dpo_model_33M_v1.pt',
    'DPO v2': 'dpo_model_33M_v2.pt',
}

def normalize(text):
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    return ' '.join(t for t in text.split() if t not in {'a', 'an', 'the'})

def score(pred, refs):
    p = normalize(pred)
    em, f1 = 0, 0.0
    for ref in refs:
        r = normalize(ref)
        em = max(em, int(p == r))
        pt, rt = p.split(), r.split()
        overlap = sum((Counter(pt) & Counter(rt)).values())
        f1 = max(f1, 2 * overlap / (len(pt) + len(rt)) if pt and rt else 0.0)
    return em, f1

def summarize(rows):
    return dict(n=len(rows), exact_match_pct=round(100*statistics.mean(r['exact_match'] for r in rows), 2), token_f1_pct=round(100*statistics.mean(r['token_f1'] for r in rows), 2), mean_latency_ms=round(statistics.mean(r['latency_ms'] for r in rows), 2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100:
        parser.error('--limit must be between 1 and 100')
    data_path = ROOT / 'evaluation/heldout_qa.json'
    raw = data_path.read_bytes()
    samples = json.loads(raw)[:args.limit]
    # Smoke runs use a separate output so they cannot overwrite full results.
    output = ROOT / 'evaluation' / ('results.json' if args.limit == 100 else 'results_smoke.json')
    for filename in CHECKPOINTS.values():
        path = ROOT / 'checkpoints' / filename
        if not path.is_file() or path.stat().st_size < 1024:
            raise SystemExit(f'Missing real checkpoint: {path}. Run git lfs pull.')
    import torch
    from app.inference import StoryQAInference
    report = dict(dataset_sha256=hashlib.sha256(raw).hexdigest(), n=len(samples), temperature=0.0, max_tokens=50, prefix_priming=False, torch_version=str(torch.__version__), models={})
    for name, filename in CHECKPOINTS.items():
        print(f'\nLoading {name}: {filename}', flush=True)
        engine = StoryQAInference(checkpoint_path=str(ROOT/'checkpoints'/filename), tokenizer_path=str(ROOT/'tokenizer.json'))
        engine.generate('A bird sat on a branch.', 'What sat on a branch?', temperature=0.0, max_tokens=2)
        rows = []
        for i, sample in enumerate(samples, 1):
            answer, tokens, ms = engine.generate(sample['story'], sample['question'], temperature=0.0, max_tokens=50)
            em, f1 = score(answer, sample['answers'])
            rows.append(dict(**sample, prediction=answer, exact_match=em, token_f1=f1, tokens_generated=tokens, latency_ms=ms))
            if i % 10 == 0 or i == len(samples):
                print(f'{name}: {i}/{len(samples)}', flush=True)
        groups = defaultdict(list)
        for row in rows:
            groups[row['category']].append(row)
        report['models'][name] = dict(checkpoint=filename, device=engine.device, parameters=engine.model.num_params(), overall=summarize(rows), categories={k:summarize(v) for k,v in groups.items()}, predictions=rows)
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nCheckpoint | Exact match (%) | Token F1 (%) | Mean latency (ms)')
    for name, entry in report['models'].items():
        m = entry['overall']
        print(f"{name:8} | {m['exact_match_pct']:7.2f} | {m['token_f1_pct']:7.2f} | {m['mean_latency_ms']:10.2f}")
    print(f'\nSaved {output}')

if __name__ == '__main__':
    main()

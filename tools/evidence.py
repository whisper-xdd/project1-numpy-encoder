"""Generate the report's evidence tables and figures.

Run from the repository root after the staged checks pass:

    python tools/evidence.py

It writes results/stage_errors.csv, results/summary.json and two figures
under results/figures/. Reference arrays are read only for comparison; the
encoder never consumes them.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runtime import load_images, load_weights, image_records  # noqa: E402
from image_encoder import ImageEncoder  # noqa: E402

REFERENCE = ROOT / 'assets' / 'reference_outputs.npz'
RESULT_DIR = ROOT / 'results'
FIGURE_DIR = RESULT_DIR / 'figures'


def error_stats(actual, expected):
    """Return max/mean absolute error and the check's tolerance verdict."""
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    atol = 2e-6 if actual.shape == expected.shape and actual.ndim == 4 else (
        2e-5 if actual.ndim == 2 else 2e-4)
    ok = np.allclose(actual, expected, rtol=2e-4, atol=atol)
    return difference.max(), difference.mean(), bool(ok)


def stage_errors(encoder, images, reference):
    """Recompute each intermediate stage and compare it with the reference."""
    prepared = encoder.pre_norm(encoder.embed(images[:2]))
    stages = [
        ('patches', lambda: encoder.patchify(images[:2]), reference['patches'][:2]),
        ('tokens', lambda: encoder.embed(images[:2]), reference['input_tokens'][:2]),
        ('block0', lambda: encoder.blocks[0](prepared), reference['block0_tokens'][:2]),
        ('last_tokens', lambda: encoder.encode_tokens(images[:2]), reference['last_tokens'][:2]),
        ('output', lambda: encoder(images), reference['output_tokens']),
    ]
    rows = []
    for name, compute, expected in stages:
        start = time.perf_counter()
        actual = compute()
        elapsed = time.perf_counter() - start
        maximum, mean, ok = error_stats(actual, expected)
        rows.append({
            'stage': name,
            'shape': 'x'.join(str(v) for v in actual.shape),
            'max_abs': maximum,
            'mean_abs': mean,
            'seconds': elapsed,
            'pass': ok,
        })
        print(f'{name:12} {"PASS" if ok else "FAIL"} max={maximum:.3e} mean={mean:.3e} {elapsed:.2f}s')
    return rows


def similarity_evidence(tokens):
    """Unit-length, cosine matrix and top-1 self-retrieval."""
    gram = tokens @ tokens.T
    norms = np.sqrt((tokens * tokens).sum(axis=1))
    off_diagonal = gram[~np.eye(len(tokens), dtype=bool)]
    top1 = np.argmax(gram, axis=1)
    retrieval = float((top1 == np.arange(len(tokens))).mean())
    return {
        'norm_min': float(norms.min()),
        'norm_max': float(norms.max()),
        'cos_max_off_diagonal': float(off_diagonal.max()),
        'cos_mean_off_diagonal': float(off_diagonal.mean()),
        'top1_self_retrieval': retrieval,
        'gram': gram,
    }, top1


def mutation_tests(encoder, images, reference):
    """Probe the conventions the assignment warns about; record the symptom."""
    tokens_ref = reference['output_tokens']
    results = []

    # Probe 1: merge heads with a bare reshape (correct shape, wrong feature order).
    from image_encoder import MultiHeadAttention, TransformerBlock  # noqa: WPS433
    original_split = MultiHeadAttention.split_heads
    original_merge = MultiHeadAttention.__call__

    def merge_without_transpose(self, x, causal=False):
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2 * self.width])
        v = self.split_heads(qkv[:, :, 2 * self.width:])
        scores = (q @ k.transpose(0, 1, 3, 2)) * np.float32(1 / np.sqrt(self.head_dim))
        from helpers import attention_weights
        coefficients = attention_weights(scores)
        context = coefficients @ v
        merged = context.reshape(x.shape[0], x.shape[1], self.width)  # missing transpose
        return merged @ self.out_weight.T + self.out_bias

    MultiHeadAttention.__call__ = merge_without_transpose
    try:
        mutated = ImageEncoder(load_weights())(images[:2])
        maximum = float(np.abs(mutated - tokens_ref[:2]).max())
        results.append({'probe': '合并头时省略 transpose', 'symptom': 'shape 正确但数值错误',
                        'max_abs': maximum})
    finally:
        MultiHeadAttention.__call__ = original_merge
        MultiHeadAttention.split_heads = original_split

    # Probe 2: transpose q/k with k.T on a 4D array.
    def bad_qk(self, x, causal=False):
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2 * self.width])
        return (q @ k.T) * np.float32(1 / np.sqrt(self.head_dim))

    MultiHeadAttention.__call__ = bad_qk
    try:
        ImageEncoder(load_weights())(images[:2])
        results.append({'probe': 'k.T 用于 4 维数组', 'symptom': '未报错（异常）', 'max_abs': None})
    except Exception as exc:  # noqa: BLE001
        results.append({'probe': 'k.T 用于 4 维数组',
                        'symptom': f'{type(exc).__name__}: {str(exc)[:70]}', 'max_abs': None})
    finally:
        MultiHeadAttention.__call__ = original_merge

    # Probe 3: transpose the [768,512] output projection.
    original_call = ImageEncoder.__call__

    def transposed_projection(self, images):
        tokens = self.encode_tokens(images)
        from helpers import unit_vector
        output = self.post_norm(tokens[:, 0]) @ self.projection.T
        return unit_vector(output)

    ImageEncoder.__call__ = transposed_projection
    try:
        ImageEncoder(load_weights())(images[:2])
        results.append({'probe': '对 visual.proj 再做转置', 'symptom': '未报错（异常）', 'max_abs': None})
    except Exception as exc:  # noqa: BLE001
        results.append({'probe': '对 visual.proj 再做转置',
                        'symptom': f'{type(exc).__name__}: {str(exc)[:70]}', 'max_abs': None})
    finally:
        ImageEncoder.__call__ = original_call

    for row in results:
        print(f"probe: {row['probe']} -> {row['symptom']} max_abs={row['max_abs']}")
    return results


def plot_stage_errors(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = [r['stage'] for r in rows]
    maxima = [max(r['max_abs'], 1e-12) for r in rows]
    means = [max(r['mean_abs'], 1e-12) for r in rows]
    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    axis.bar(positions - 0.2, maxima, width=0.38, label='max |error|', color='#2f6fb2')
    axis.bar(positions + 0.2, means, width=0.38, label='mean |error|', color='#8fb8de')
    axis.set_yscale('log')
    axis.axhline(2e-5, color='#c0392b', linestyle='--', linewidth=1, label='output tolerance 2e-5')
    axis.set_xticks(positions)
    axis.set_xticklabels(names, fontsize=8)
    axis.set_ylabel('absolute error (log scale)')
    axis.set_title('Per-stage deviation from the FP32 reference', fontsize=10)
    axis.legend(fontsize=7, loc='lower right')
    axis.grid(axis='y', alpha=0.3, linewidth=0.6)
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / 'stage_errors.png')
    plt.close(figure)


def plot_similarity(gram, ids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(4.6, 4.0), dpi=200)
    image = axis.imshow(gram, cmap='Blues', vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(ids)))
    axis.set_yticks(range(len(ids)))
    axis.set_xticklabels([str(i) for i in ids], fontsize=7, rotation=90)
    axis.set_yticklabels([str(i) for i in ids], fontsize=7)
    axis.set_title('Cosine similarity of output tokens', fontsize=9)
    axis.set_xlabel('image id', fontsize=8)
    axis.set_ylabel('image id', fontsize=8)
    figure.colorbar(image, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / 'similarity.png')
    plt.close(figure)


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    weights = load_weights()
    encoder = ImageEncoder(weights)
    images = load_images()
    ids = [r['id'] for r in image_records()]

    with np.load(REFERENCE, allow_pickle=False) as reference:
        rows = stage_errors(encoder, images, reference)
        start = time.perf_counter()
        tokens = encoder(images)
        batch_seconds = time.perf_counter() - start

        norms_and_gram, top1 = similarity_evidence(tokens)
        probes = mutation_tests(encoder, images, reference)

    np.savez_compressed(RESULT_DIR / 'output_tokens.npz',
                        ids=np.asarray(ids), output_tokens=tokens)
    (RESULT_DIR / 'stage_errors.csv').write_text(
        'stage,shape,max_abs,mean_abs,seconds,pass\n'
        + '\n'.join(f"{r['stage']},{r['shape']},{r['max_abs']:.6e},{r['mean_abs']:.6e},"
                    f"{r['seconds']:.3f},{r['pass']}" for r in rows) + '\n',
        encoding='utf-8')
    summary = {
        'stages': [{k: v for k, v in r.items()} for r in rows],
        'batch_of_10_seconds': batch_seconds,
        'seconds_per_image': batch_seconds / len(images),
        'top1_self_retrieval': norms_and_gram['top1_self_retrieval'],
        'top1_map': {ids[i]: ids[j] for i, j in enumerate(top1)},
        'norms': [norms_and_gram['norm_min'], norms_and_gram['norm_max']],
        'cos_max_off_diagonal': norms_and_gram['cos_max_off_diagonal'],
        'cos_mean_off_diagonal': norms_and_gram['cos_mean_off_diagonal'],
        'probes': probes,
    }
    (RESULT_DIR / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    plot_stage_errors(rows)
    plot_similarity(norms_and_gram['gram'], ids)
    print('evidence written to results/')


if __name__ == '__main__':
    main()

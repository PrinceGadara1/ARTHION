# Retrieval Benchmark Report (Step 2.4-S4)

- **Generated (IST)**: 2026-12-17T14:29:53+05:30
- **Corpus articles**: 42
- **Evaluated queries**: 30 (skipped empty rows: 10)

## Results Grid (k=10, no `as_of` filter)

| Chunk Size | Overlap | Text Mode | Chunks | Recall@1 | Recall@5 | Recall@10 | MRR | Median Latency (ms) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 16 | `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 78.7 |
| 128 | 16 | `headline+summary` | 42 | 0.533 | 0.700 | 0.783 | 0.638 | 80.9 |
| 256 | 32 | `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 83.1 |
| 256 | 32 | `headline+summary` | 42 | 0.533 | 0.700 | 0.783 | 0.638 | 79.1 |
| 512 | 50 | `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 80.8 |
| 512 | 50 | `headline+summary` | 42 | 0.533 | 0.700 | 0.783 | 0.638 | 84.0 |

## Recommendation

- **Winning config**: **`size=512, overlap=50, text_mode=headline+summary`** (MRR=0.638, Recall@1=0.533, Recall@5=0.700, Recall@10=0.783, based on 30 queries).

> **Noise note**: With 30 queries (~25-40), metric differences under roughly `0.08` are within sampling noise and are not statistically significant. Settings in `config/settings.py` are not auto-modified — update them manually after reviewing this report.

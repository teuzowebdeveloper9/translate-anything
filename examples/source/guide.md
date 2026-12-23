# Shipping your first model

Every machine learning project starts with a question, not with a model. Before writing code, **define how you will measure success** and read the [evaluation guide](https://example.com/eval).

> [!TIP]
> Start with a simple baseline. It is surprisingly hard to beat.

## Checklist

1. Collect a small, *representative* dataset.
2. Run `python train.py --epochs 3` and check the logs.
3. Compare the results with the baseline.

| Metric | What it tells you |
|--------|-------------------|
| Latency | How long users wait for an answer |
| Accuracy | How often the answer is correct |

```python
# this comment stays in English
print("hello world")
```

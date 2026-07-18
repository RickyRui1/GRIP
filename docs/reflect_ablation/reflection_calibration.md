# Reflection Probability Calibration

- Records: `30`
- REL accuracy: `0.67`
- SUP accuracy: `0.53`

| Gold SUP | N | P(SUP_FULL) | P(SUP_PARTIAL) | P(SUP_NONE) | SUP Acc |
| --- | --- | --- | --- | --- | --- |
| [SUP_FULL] | 10.00 | 0.32 | 0.52 | 0.16 | 0.00 |
| [SUP_PARTIAL] | 10.00 | 0.30 | 0.53 | 0.17 | 1.00 |
| [SUP_NONE] | 10.00 | 0.08 | 0.44 | 0.48 | 0.60 |

SUP 概率区分度较弱，不适合直接做 runtime rerank；当前更适合作为训练/生成 scaffold。

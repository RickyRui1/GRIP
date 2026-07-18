# Self-RAG Mechanism Diagnostics

## Summary Metrics

| setting | mode | em | f1 | avg_score | ans_hit_at_3 | avg_retrievals | forced | first_f1_at_3 | second_f1_at_3 | second_added_support_rate | second_n | oracle_action_accuracy | oracle_full_stop | oracle_full_overretrieve | oracle_need_retrieve | oracle_premature_answer | ctx_answer_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | direct | 12.00 | 20.08 | 17.39 | 0.00 | 0.00 | 0.00 | - | - | - | 0.00 | - | - | - | - | - | - |
| SingleRAG | single_rag | 28.00 | 42.24 | 37.50 | 56.00 | 1.00 | 0.00 | 47.60 | - | - | 0.00 | - | - | - | - | - | - |
| A0 main | grip | 40.00 | 48.71 | 45.81 | 69.00 | 1.30 | 0.00 | 47.20 | 18.67 | 46.67 | 30.00 | 66.92 | 87.01 | 12.99 | 37.74 | 62.26 | 35.00 |
| A5 normal | grip | 43.00 | 56.13 | 51.76 | 75.00 | 1.80 | 8.00 | 44.40 | 21.67 | 54.17 | 72.00 | 70.93 | 71.43 | 28.57 | 70.27 | 29.73 | 38.00 |
| A5 no-reflect prompt | grip | 37.00 | 49.91 | 45.61 | 79.00 | 2.99 | 100.00 | 44.40 | 19.20 | 47.00 | 100.00 | 39.00 | 0.00 | 99.18 | 100.00 | 0.00 | 48.00 |

## Counterfactual Prompt Conclusion

A5 normal 比 no-reflect prompt 高 `6.15` AvgScore，说明 inference-time reflect prompt/token scaffold 参与了推理行为。

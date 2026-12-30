# Mémorisation (classes rares, ratio 4, moyenne sur graines)

| regime      | variant   |   dcr_median_syn |   dcr_median_ref |   dcr_ratio_median |   near_dup_rate_syn |   near_dup_rate_ref |   dcr_zero_rate_syn |   exact_in_reduced_train |   exact_in_full_train |   exact_in_test |   internal_dup_rate |
|:------------|:----------|-----------------:|-----------------:|-------------------:|--------------------:|--------------------:|--------------------:|-------------------------:|----------------------:|----------------:|--------------------:|
| reduced_N50 | smote     |           0.0259 |           0.0849 |             0.3052 |              0.0917 |              0.1003 |              0.0000 |                   0.0000 |                0.0000 |          0.0000 |              0.0000 |
| reduced_N50 | C         |           0.3169 |           0.0849 |             3.7316 |              0.0000 |              0.1003 |              0.0000 |                   0.0000 |                0.0000 |          0.0000 |              0.0000 |
| reduced_N50 | Cconv     |           0.4014 |           0.0849 |             4.7270 |              0.0000 |              0.1003 |              0.0000 |                   0.0000 |                0.0000 |          0.0000 |              0.0000 |

Seuils de quasi-doublon (validation) : {'reduced_N50': {'tau': 0.00017557948522153313, 'quantile': 0.05, 'n_val_rare': 72}}

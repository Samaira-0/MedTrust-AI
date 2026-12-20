# M4.6 Reliability Findings: Frozen-Policy Abstention & Subgroup Analysis

- **Git Revision:** `69a618d106bcf71f83c906f59480f0a6cffe3b81`
- **Test-Set Access Statement:** Zero held-out test images or labels (`n = 3,864`) were accessed.

## 1. Fixed-Policy Shift Results (`cov_80` & `cov_90`)
| condition                        | policy   |   observed_coverage |   baseline_error_rate |   accepted_error_rate |
|:---------------------------------|:---------|--------------------:|----------------------:|----------------------:|
| brightness__mild                 | cov_90   |            0.891813 |              0.145224 |             0.107104  |
| brightness__mild                 | cov_80   |            0.796621 |              0.145224 |             0.088907  |
| brightness__mild                 | cov_70   |            0.693307 |              0.145224 |             0.0763824 |
| brightness__moderate             | cov_90   |            0.884665 |              0.151397 |             0.112376  |
| brightness__moderate             | cov_80   |            0.765757 |              0.151397 |             0.0920662 |
| brightness__moderate             | cov_70   |            0.653671 |              0.151397 |             0.0775348 |
| brightness__severe               | cov_90   |            0.852827 |              0.155621 |             0.118857  |
| brightness__severe               | cov_80   |            0.707277 |              0.155621 |             0.0937069 |
| brightness__severe               | cov_70   |            0.568876 |              0.155621 |             0.066819  |
| clean                            | cov_90   |            0.899935 |              0.1436   |             0.107581  |
| clean                            | cov_80   |            0.800195 |              0.1436   |             0.088916  |
| clean                            | cov_70   |            0.70013  |              0.1436   |             0.0742459 |
| contrast__mild                   | cov_90   |            0.897661 |              0.145874 |             0.108216  |
| contrast__mild                   | cov_80   |            0.787199 |              0.145874 |             0.0879076 |
| contrast__mild                   | cov_70   |            0.689734 |              0.145874 |             0.0730099 |
| contrast__moderate               | cov_90   |            0.88564  |              0.149773 |             0.10785   |
| contrast__moderate               | cov_80   |            0.774529 |              0.149773 |             0.0855705 |
| contrast__moderate               | cov_70   |            0.667641 |              0.149773 |             0.0690998 |
| contrast__severe                 | cov_90   |            0.869396 |              0.152047 |             0.114723  |
| contrast__severe                 | cov_80   |            0.726446 |              0.152047 |             0.0796064 |
| contrast__severe                 | cov_70   |            0.59974  |              0.152047 |             0.056338  |
| gaussian_blur__mild              | cov_90   |            0.874594 |              0.151072 |             0.114042  |
| gaussian_blur__mild              | cov_80   |            0.749838 |              0.151072 |             0.0883882 |
| gaussian_blur__mild              | cov_70   |            0.635153 |              0.151072 |             0.0721228 |
| gaussian_blur__moderate          | cov_90   |            0.806043 |              0.17024  |             0.124547  |
| gaussian_blur__moderate          | cov_80   |            0.62833  |              0.17024  |             0.0879007 |
| gaussian_blur__moderate          | cov_70   |            0.468161 |              0.17024  |             0.0638446 |
| gaussian_blur__severe            | cov_90   |            0.691683 |              0.291423 |             0.209958  |
| gaussian_blur__severe            | cov_80   |            0.480182 |              0.291423 |             0.145467  |
| gaussian_blur__severe            | cov_70   |            0.331384 |              0.291423 |             0.0882353 |
| gaussian_noise__mild             | cov_90   |            0.856725 |              0.15627  |             0.118316  |
| gaussian_noise__mild             | cov_80   |            0.71345  |              0.15627  |             0.0883424 |
| gaussian_noise__mild             | cov_70   |            0.580247 |              0.15627  |             0.0582307 |
| gaussian_noise__moderate         | cov_90   |            0.776803 |              0.192982 |             0.127143  |
| gaussian_noise__moderate         | cov_80   |            0.569201 |              0.192982 |             0.076484  |
| gaussian_noise__moderate         | cov_70   |            0.378168 |              0.192982 |             0.0498282 |
| gaussian_noise__severe           | cov_90   |            0.609812 |              0.25731  |             0.149174  |
| gaussian_noise__severe           | cov_80   |            0.319363 |              0.25731  |             0.08647   |
| gaussian_noise__severe           | cov_70   |            0.133528 |              0.25731  |             0.053528  |
| resolution_degradation__mild     | cov_90   |            0.867122 |              0.147823 |             0.110528  |
| resolution_degradation__mild     | cov_80   |            0.738467 |              0.147823 |             0.0871095 |
| resolution_degradation__mild     | cov_70   |            0.618908 |              0.147823 |             0.0650919 |
| resolution_degradation__moderate | cov_90   |            0.825536 |              0.164392 |             0.118064  |
| resolution_degradation__moderate | cov_80   |            0.667966 |              0.164392 |             0.0904669 |
| resolution_degradation__moderate | cov_70   |            0.515919 |              0.164392 |             0.0617128 |
| resolution_degradation__severe   | cov_90   |            0.709877 |              0.24204  |             0.168879  |
| resolution_degradation__severe   | cov_80   |            0.501949 |              0.24204  |             0.122977  |
| resolution_degradation__severe   | cov_70   |            0.337232 |              0.24204  |             0.0703276 |

## 2. Subgroup Reliability Breakdown
| policy   | subgroup_axis           | subgroup_value           |   n_images |   n_unique_patients | sparse_stratum_flag   |   baseline_accuracy |   baseline_error_rate |   n_accepted |   observed_coverage |   accepted_error_rate |
|:---------|:------------------------|:-------------------------|-----------:|--------------------:|:----------------------|--------------------:|----------------------:|-------------:|--------------------:|----------------------:|
| cov_90   | View Position (AP/PA)   | AP                       |       1180 |                 630 | False                 |            0.844068 |             0.155932  |         1045 |            0.885593 |             0.121531  |
| cov_90   | View Position (AP/PA)   | PA                       |       1898 |                1318 | False                 |            0.864067 |             0.135933  |         1726 |            0.909378 |             0.099073  |
| cov_90   | Sex                     | F                        |       1401 |                 748 | False                 |            0.860814 |             0.139186  |         1270 |            0.906495 |             0.109449  |
| cov_90   | Sex                     | M                        |       1677 |                 912 | False                 |            0.852713 |             0.147287  |         1501 |            0.895051 |             0.105929  |
| cov_90   | Age Band                | 30-49                    |       1055 |                 593 | False                 |            0.873934 |             0.126066  |          979 |            0.927962 |             0.101124  |
| cov_90   | Age Band                | 50-69                    |       1295 |                 677 | False                 |            0.84556  |             0.15444   |         1151 |            0.888803 |             0.115552  |
| cov_90   | Age Band                | 70+                      |        254 |                 128 | False                 |            0.811024 |             0.188976  |          213 |            0.838583 |             0.131455  |
| cov_90   | Age Band                | <30                      |        474 |                 285 | False                 |            0.871308 |             0.128692  |          428 |            0.902954 |             0.088785  |
| cov_90   | Effusion Co-Label Group | Effusion + Comorbidities |       1078 |                 559 | False                 |            0.900742 |             0.0992579 |          975 |            0.904453 |             0.0584615 |
| cov_90   | Effusion Co-Label Group | Isolated Effusion        |        461 |                 301 | False                 |            0.86551  |             0.13449   |          429 |            0.930586 |             0.102564  |
| cov_90   | Effusion Co-Label Group | No Finding               |       1539 |                1186 | False                 |            0.822612 |             0.177388  |         1367 |            0.888239 |             0.144111  |
| cov_80   | View Position (AP/PA)   | AP                       |       1180 |                 630 | False                 |            0.844068 |             0.155932  |          922 |            0.781356 |             0.101952  |
| cov_80   | View Position (AP/PA)   | PA                       |       1898 |                1318 | False                 |            0.864067 |             0.135933  |         1541 |            0.811907 |             0.0811162 |
| cov_80   | Sex                     | F                        |       1401 |                 748 | False                 |            0.860814 |             0.139186  |         1136 |            0.810849 |             0.0897887 |
| cov_80   | Sex                     | M                        |       1677 |                 912 | False                 |            0.852713 |             0.147287  |         1327 |            0.791294 |             0.0881688 |
| cov_80   | Age Band                | 30-49                    |       1055 |                 593 | False                 |            0.873934 |             0.126066  |          866 |            0.820853 |             0.0808314 |
| cov_80   | Age Band                | 50-69                    |       1295 |                 677 | False                 |            0.84556  |             0.15444   |         1014 |            0.783012 |             0.0976331 |
| cov_80   | Age Band                | 70+                      |        254 |                 128 | False                 |            0.811024 |             0.188976  |          185 |            0.728346 |             0.108108  |
| cov_80   | Age Band                | <30                      |        474 |                 285 | False                 |            0.871308 |             0.128692  |          398 |            0.839662 |             0.0753769 |
| cov_80   | Effusion Co-Label Group | Effusion + Comorbidities |       1078 |                 559 | False                 |            0.900742 |             0.0992579 |          888 |            0.823748 |             0.0416667 |
| cov_80   | Effusion Co-Label Group | Isolated Effusion        |        461 |                 301 | False                 |            0.86551  |             0.13449   |          392 |            0.850325 |             0.0918367 |
| cov_80   | Effusion Co-Label Group | No Finding               |       1539 |                1186 | False                 |            0.822612 |             0.177388  |         1183 |            0.768681 |             0.123415  |

## 3. Anonymized Qualitative Error Cases (`cov_80`)
| case_type                          | image_id         |   y_true |   y_pred |   uncertainty_score | accepted_cov80   |
|:-----------------------------------|:-----------------|---------:|---------:|--------------------:|:-----------------|
| Correctly_Rejected_Error           | 00027427_015.png |        0 |        1 |           0.693147  | False            |
| Correctly_Rejected_Error           | 00022402_002.png |        0 |        1 |           0.693143  | False            |
| Correctly_Rejected_Error           | 00028846_005.png |        1 |        0 |           0.693136  | False            |
| High_Confidence_Silent_Failure     | 00004517_002.png |        0 |        1 |           0.036074  | True             |
| High_Confidence_Silent_Failure     | 00022599_004.png |        0 |        1 |           0.0655348 | True             |
| High_Confidence_Silent_Failure     | 00006315_006.png |        1 |        0 |           0.0820091 | True             |
| Unnecessary_Rejection_Correct_Pred | 00000038_000.png |        1 |        1 |           0.693143  | False            |
| Unnecessary_Rejection_Correct_Pred | 00020540_003.png |        0 |        0 |           0.693131  | False            |
| Unnecessary_Rejection_Correct_Pred | 00021321_006.png |        1 |        1 |           0.693131  | False            |
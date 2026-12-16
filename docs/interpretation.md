# M4.4 Interpretation: Frozen-Threshold Abstention vs. Retrospective Risk–Coverage

## 1. Frozen-Policy Transfer Across Conditions (`cov_80`)
The table below summarizes how the clean-frozen 80%-coverage threshold transfers without retuning:

| condition                        |   n_accepted |   n_rejected |   observed_coverage |   baseline_error_rate |   accepted_error_rate |   retrospective_aurc |
|:---------------------------------|-------------:|-------------:|--------------------:|----------------------:|----------------------:|---------------------:|
| brightness__mild                 |         2452 |          626 |            0.796621 |              0.145224 |             0.088907  |            0.0561704 |
| brightness__moderate             |         2357 |          721 |            0.765757 |              0.151397 |             0.0920662 |            0.0596097 |
| brightness__severe               |         2177 |          901 |            0.707277 |              0.155621 |             0.0937069 |            0.0641397 |
| clean                            |         2463 |          615 |            0.800195 |              0.1436   |             0.088916  |            0.0543258 |
| contrast__mild                   |         2423 |          655 |            0.787199 |              0.145874 |             0.0879076 |            0.0539443 |
| contrast__moderate               |         2384 |          694 |            0.774529 |              0.149773 |             0.0855705 |            0.0536158 |
| contrast__severe                 |         2236 |          842 |            0.726446 |              0.152047 |             0.0796064 |            0.0562578 |
| gaussian_blur__mild              |         2308 |          770 |            0.749838 |              0.151072 |             0.0883882 |            0.0585584 |
| gaussian_blur__moderate          |         1934 |         1144 |            0.62833  |              0.17024  |             0.0879007 |            0.0722425 |
| gaussian_blur__severe            |         1478 |         1600 |            0.480182 |              0.291423 |             0.145467  |            0.144288  |
| gaussian_noise__mild             |         2196 |          882 |            0.71345  |              0.15627  |             0.0883424 |            0.0622329 |
| gaussian_noise__moderate         |         1752 |         1326 |            0.569201 |              0.192982 |             0.076484  |            0.0776537 |
| gaussian_noise__severe           |          983 |         2095 |            0.319363 |              0.25731  |             0.08647   |            0.132717  |
| resolution_degradation__mild     |         2273 |          805 |            0.738467 |              0.147823 |             0.0871095 |            0.0565357 |
| resolution_degradation__moderate |         2056 |         1022 |            0.667966 |              0.164392 |             0.0904669 |            0.0657285 |
| resolution_degradation__severe   |         1545 |         1533 |            0.501949 |              0.24204  |             0.122977  |            0.118161  |

## 2. Methodological Distinction
- **Retrospective Risk–Coverage Curves** re-rank samples *within* each shifted dataset, measuring theoretical ranking capability (AURC).
- **Frozen-Threshold Evaluation** fixes the uncertainty cutoff strictly on clean development validation data. Under severe shifts (e.g., Gaussian blur or noise), uncertainty scores shift upward, causing **coverage drift** (rejecting more scans than the nominal 20% budget) while keeping accepted-case error lower than the no-rejection baseline.
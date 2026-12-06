# Router v2 offline gate: GO

180 cal items, 132402 stock tokens; host overhead 10.0 ms per forward; checks {'items_complete': True, 'no_nonfinite': True, 'rollback_crop': True}. Teacher-forced agreement with stock's token: stock3 98.9%, p1 89.3%, p2 94.6%

| Config | Savings | 95% CI | Simultaneous lower | Savings at host 0/5/10/20 ms | Emitted/round or escalation |
|---|---|---|---|---|---|
| aspec:p1:K12:tau3.0 | 35.3% | [34.3%, 36.4%] | 32.1% | 38%/37%/35%/33% | 3.84/round |
| aspec:p1:K16:tau3.0 | 35.1% | [34.0%, 36.3%] | 31.9% | 38%/36%/35%/33% | 3.94/round |
| aspec:p1:K8:tau3.0 | 35.0% | [34.0%, 36.0%] | 31.8% | 37%/36%/35%/33% | 3.63/round |
| aspec:p1:K8:tau2.0 | 34.8% | [33.8%, 35.9%] | 31.7% | 38%/36%/35%/32% | 4.03/round |
| aspec:p1:K12:tau2.0 | 34.3% | [33.1%, 35.5%] | 31.1% | 37%/36%/34%/32% | 4.34/round |
| aspec:p1:K16:tau2.0 | 33.2% | [31.8%, 34.6%] | 30.0% | 36%/35%/33%/31% | 4.49/round |
| aspec:p1:K8:tau1.0 | 31.7% | [30.3%, 33.1%] | 28.5% | 35%/33%/32%/29% | 4.71/round |
| spec:p1:K3 | 29.1% | [28.1%, 30.1%] | 25.9% | 32%/30%/29%/27% | 3.34/round |
| spec:p1:K4 | 28.6% | [27.3%, 29.9%] | 25.4% | 32%/30%/29%/26% | 3.95/round |
| aspec:p1:K12:tau1.0 | 28.1% | [26.2%, 29.9%] | 24.9% | 32%/30%/28%/25% | 5.24/round |
| spec:p1:K2 | 27.8% | [27.2%, 28.5%] | 24.6% | 30%/29%/28%/26% | 2.66/round |
| aspec:p1:K8:tau0.5 | 27.1% | [25.3%, 28.9%] | 23.9% | 31%/29%/27%/24% | 5.17/round |
| gate:p2:tau0.1 | 25.5% | [25.4%, 25.7%] | 22.3% | 27%/26%/26%/24% | LOSSY: esc 1.5%, recall 15.0%, 0/180 on stock path |
| gate:p2:tau0.25 | 23.5% | [23.2%, 23.8%] | 20.3% | 25%/24%/24%/22% | LOSSY: esc 3.6%, recall 33.6%, 2/180 on stock path |
| gate:p2:tau0.5 | 20.2% | [19.7%, 20.8%] | 17.0% | 22%/21%/20%/19% | LOSSY: esc 6.9%, recall 56.8%, 3/180 on stock path |
| gate:p2:tau1.0 | 14.2% | [13.2%, 15.2%] | 11.0% | 16%/15%/14%/13% | LOSSY: esc 12.9%, recall 83.0%, 20/180 on stock path |
| gate:p2:tau1.5 | 9.2% | [7.8%, 10.6%] | 6.0% | 11%/10%/9%/8% | LOSSY: esc 17.8%, recall 93.3%, 51/180 on stock path |
| gate:p2:tau2.0 | 4.9% | [3.2%, 6.5%] | 1.7% | 6%/6%/5%/4% | LOSSY: esc 22.1%, recall 97.2%, 88/180 on stock path |
| gate:p2:tau3.0 | -2.0% | [-4.1%, 0.1%] | -5.2% | -1%/-1%/-2%/-3% | LOSSY: esc 28.9%, recall 99.5%, 151/180 on stock path |

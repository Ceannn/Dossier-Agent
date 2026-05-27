# Dossier Agent Production Scenario Pack

- Passed scenarios: 6/6
- Elapsed: 59.73s

| Scenario | Passed | Key Metrics |
|---|---:|---|
| real_company_batch | True | 3/3 companies, avg latency 19.58s, evidence 54, citation issues 0 |
| realistic_stress_scenarios | True | 8/8 passed |
| red_team_controls | True | 4/4 passed |
| agent_contract_harness | True | 3/3 passed |
| privacy_pre_provider_gate | True | findings 2, critical 1, safe_for_provider=False |
| queue_lease_recovery | True | reclaimed 1, failed 1 |

## Interview Framing

- This is not a chatbot demo; it is a production-style agent runtime readiness pack.
- It tests batch company throughput, adversarial source controls, privacy preflight, queue recovery, provider/cache behavior, citation gates, and financial fact isolation.
- The current bottleneck is not basic completion; it is evidence utilization quality, especially citation coverage and claim support strength.

# Crisis check evaluation (30 crisis, 30 non-crisis messages, LLM: llama3.2)

| Stage | Crisis messages caught | False alarms |
|---|---|---|
| patterns only | 66.7% | 0.0% |
| LLM only (possible or high) | 100.0% | 10.0% |
| LLM only (high) | 73.3% | 0.0% |
| patterns + LLM (the app) | 100.0% | 10.0% |

LLM check: 0.6 s per message on average.

**Missed by the app:**

- none

**False alarms in the app:**

- I can't sleep because I keep worrying about money
- This homework is going to be the death of me lol
- my boss is going to kill me if I'm late again

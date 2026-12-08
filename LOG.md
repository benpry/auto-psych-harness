# LOG

Lessons learned while building the harness. Newest last.

## 2026-12-08: step 1 (skeleton, protocols, toy task)

- **Make the call id the record path.** A call id like `round_001/slot_2/repair` is also its
  directory under `rounds/`, so the saved prompt, the agent outcome and the gate result of any call
  are found without a lookup table, and tests can check "every call saved its prompt" directly.
- **Attribute failures by traceback, not by exception type.** An exception is the model's if it is a
  `ModelFailure` or its traceback passes through the model file (a `KeyError` in `predict`, a numpy
  shape error called from it). Everything else is infrastructure. Exception types alone cannot tell
  a `KeyError` in the model from one in the harness.
- **An unfinished round is dropped, not patched.** Zoo entries and ledger lines carry their round;
  on resume, an incomplete round's entries are removed and the round is redone, while `agent.json`
  boundaries stop finished agent calls from rerunning. This keeps the zoo and ledger append-only
  in every completed round, and makes "resume gives the same result" testable with stubs.
- **pandas 3 is current.** `read_json(..., convert_dates=False)` is deprecated; `dtype=False` alone
  keeps values exactly as stored.
- **A toy split with 40 groups gives only 8 hidden groups.** Clustered SEs of gaps are wide
  (the true model leads the 1-feature seed by about 15 ± 11 nats). That is fine for a fixture but
  is a reminder that the number of groups, not trials, sets the power of the ranking.

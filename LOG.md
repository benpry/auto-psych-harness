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

## 2026-12-08: step 1 review fixes

- **Hide held-out responses from model code by process, not by API.** Passing hidden `ModelData`
  (with `y`) to a fitter that runs model code let an adversarial model walk the stack to `y` and
  score −2e-10. The fix is a process boundary: model code runs in a worker started by a fork
  server (a fresh interpreter, so it inherits none of the harness's memory). The worker gets
  visible rows and held-out contexts only, and the harness scores the returned predictions.
  `tests/models/adversary.py` (stack, `gc`, globals) is the regression test.
- **Never unpickle what model code can touch.** The model controls the worker, so its result is
  read as JSON with a shape check. An unpickled result could run code in the harness.
- **A fork server costs little.** With numpy, pandas and scipy preloaded, a worker job adds
  ~50 ms. The suite went from 3 s to 11 s for about 60 worker jobs.
- **Rejection reasons are an output channel.** "17 held-out log-likelihoods are not finite" tells
  an agent how many held-out responses are 0. Reasons that reach agents are generic, and details
  stay in harness-only records.
- **Prove a test can fail.** Two mutations (admitting untrusted fits, not dropping an unfinished
  round's zoo entries) passed the whole suite. For a test of existing behavior, apply the mutation
  and watch the test fail before trusting it. A resume test only tests resume if the stopped round
  had already changed state.
- **Judge duplicates trial by trial.** Per-group sums can hide differences that cancel within a
  group.
- **Hash each group into its split.** Permuting the sorted group list moves every group when one
  is added, which breaks a growing dataset's lockbox. Hashing the id with the seed keeps existing
  assignments, at the cost of fractions that are met only on average.
- **When every seed fails alike, blame the task.** Seeds are trusted code, so a shared exception
  type (a context missing a column) is more likely the task's bug than four models' bugs.

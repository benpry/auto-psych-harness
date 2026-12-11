# The number game

Each participant sees a few example numbers between 1 and 100, produced by a hidden computer
program, and is asked about other numbers between 1 and 100: would the program also produce this
number? The examples on a trial are its *set* (one to four numbers, shown in the order given); the
number asked about is the *target*. The participant answers yes or no. There is no correct answer
and no feedback.

Every participant answers about many (set, target) pairs, and the same set is asked about with
many targets. The data are Bigelow & Piantadosi's (2016) online replication: 606 participants,
450 answers each, over 255 example sets.

## The data

Each row is one answer:

| Column           | Meaning                                                                   |
| ---------------- | ------------------------------------------------------------------------- |
| `number_set`     | the example numbers, comma-separated in the order shown ("16,8,64")       |
| `target`         | the number asked about, 1-100                                             |
| `rating`         | 1 if the participant answered yes (the program would produce it), else 0  |
| `participant_id` | the participant                                                           |
| `trial_index`    | the answer's position in that participant's session (0-449)               |

Held-out data are whole example sets: a model is scored on sets it was not fitted to.

## What a model reads

`context` is a dict with one entry per trial in each of two arrays: `number_set` (the strings
above) and `target` (integers 1-100).

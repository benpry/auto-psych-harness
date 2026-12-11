# RefBank: listener choices in iterated reference games

RefBank pools many iterated reference-game experiments. In each game a
**describer** sees a set of images (often abstract tangrams) with one marked as
the **target**, and describes it in free text (typed or spoken and
transcribed). One or more **matchers** see the same images, usually in a
different order, read or hear the description, may reply, and then select the
image they think is meant. The same images come back as targets over several
**repetitions** (`rep_num`), so partners can form shorthand conventions for
them. Depending on the experiment, matchers may or may not learn after each
trial whether they were right.

**What to predict:** which option each matcher selected (`choice_index`, the
0-based position of the chosen image in the trial's `option_set`), as a
probability vector over that trial's options.

**What a model can read,** per trial (lists of equal length in the context):

- `option_set`: the image ids shown (ids name images; they carry no meaning
  about what the image looks like); the number of options varies across trials;
- `messages`: the trial's chat, in the order it was recorded, each
  `{"role": "describer" or "matcher", "text": ...}`. Unless the task was built
  to filter by time stamp, this includes chat sent after the matcher's
  selection, which can carry feedback about the outcome;
- `rep_num` (1 = first time through the images), `trial_num` (order in the
  game), `room_num` (some games run several rooms in parallel, sharing trial
  numbers), `game_id`, `player_id` (the matcher);
- `history`: every earlier trial of the game, in every room, oldest first,
  each with its `trial_num`, `room_num`, `describer`, `rep_num`, `target`,
  all its `messages` (including chat after the choice), and `choices` (each
  matcher's `player_id` and the `choice_id` they selected, or `None` when the
  choice is unknown: timed out, unrecorded, or an excluded trial).

The current trial's target (the image the describer was describing) is not
given: like the matcher, a model has to infer it from the messages and the
game's history.

Several matchers on one trial are separate rows that share their messages.

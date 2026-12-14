# RefBank: what describers say in iterated reference games

RefBank pools many iterated reference-game experiments. In each game a
**describer** sees a set of images (often abstract tangrams) with one marked as
the **target**, and describes it in free text (typed or spoken and
transcribed) so that one or more **matchers** can pick it out. Matchers may
reply, then select an image. The same images come back as targets over
several **repetitions** (`rep_num`), so partners can form shorthand
conventions for them: descriptions usually shorten, and often settle on the
same words, sometimes repeated word for word.

**What to predict:** what the describer says on each trial, as a
distribution over its sentence embedding (`utterance_embedding`): all the
describer's messages of the trial, joined in order, embedded as one text by
a pretrained sentence encoder (768 dimensions for the default
`all-mpnet-base-v2`; `D` below is the length of `population_mean[i]`). The
vectors have unit length. Return a continuous distribution with
`batch_shape == (n,)` and `event_shape == (D,)`, for example
`Independent(Normal(loc, scale), 1)` with `loc` of shape `(n, D)`.

**What a model can read,** per trial (in the context, one entry per trial):

- `target`: the image being described; `option_set`: the image ids shown
  (ids name images; they carry no meaning about what the image looks like);
- `rep_num` (1 = first time through the images), `trial_num` (order in the
  game), `room_num` (some games run several rooms in parallel, sharing trial
  numbers), `game_id`, `describer` (who describes this trial);
- `population_mean` (an `(n, D)` array): the mean embedding of what
  describers in other training games (never the current game, and never any
  held-out split) said about this target, or about all images in those games
  when the target has no such description; `population_count`: how many
  descriptions of the target that mean pools;
- `history`: every earlier trial of the game, in every room, oldest first,
  each with its `trial_num`, `room_num`, `describer`, `rep_num`, `target`,
  `option_set`, all its `messages` (each `{"role": "describer" or "matcher",
  "text": ...}`), `choices` (each matcher's `player_id`, the `choice_id`
  they selected and whether it was `correct`; `None` when unknown), and
  `utterance_embedding` (that trial's embedding, or `None` for a trial that
  is not predicted, such as an excluded one).

Nothing from the current trial's messages or outcome is in the context.

**Scale.** Exact repeats of an earlier description have exactly the earlier
embedding. The run sets a minimum `Normal` scale, so a model cannot put a
point mass on a repeat. The run's prompt states that minimum.

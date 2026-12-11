# RefBank: how long describers' messages are in iterated reference games

RefBank pools many iterated reference-game experiments. In each game a
**describer** sees a set of images (often abstract tangrams) with one marked as
the **target**, and describes it in free text (typed or spoken and
transcribed) so that one or more **matchers** can pick it out. The same images
come back as targets over several **repetitions** (`rep_num`), so partners can
form shorthand conventions for them.

**What to predict:** the number of words in the describer's messages on each
trial (`message_length`: whitespace-separated words, leaving out messages
marked irrelevant), as the mean of a negative binomial count.

**What a model can read,** per trial (lists of equal length in the context):

- `rep_num` (1 = first time through the images), `trial_num` (order in the
  game), `room_num` (some games run several rooms in parallel), `game_id`;
- `n_options`: how many images were shown; `target`: the image id being
  described (ids name images; they carry no meaning about what it looks like);
- `history`: the game's earlier trials in every room, oldest first, each with
  its `trial_num`, `room_num`, `rep_num`, `target` and `message_length`.

The current trial's messages and choices are not in the context.

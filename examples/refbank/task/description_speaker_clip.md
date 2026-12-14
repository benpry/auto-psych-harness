**Image embeddings.** This run also gives each context:

- `image_embeddings`: image id -> the image's embedding from a pretrained
  CLIP image encoder (a unit vector), for the images in the trials' option
  sets and the reference images below, those that have an image file;
  images without one are absent;
- `reference_means`: image id -> the mean utterance embedding over the
  training (visible or reference) games for that image, for every image in
  them that has an image embedding (the same for every trial). Under the
  default visible-split mode (`reference_fraction=0.0`), `reference_means`
  pools across all visible games (including the current game), so models
  should use `population_mean` / `population_count` (which are
  leave-one-game-out on visible trials) for the current target and restrict
  `reference_means` to other images (`k != target`). Image and utterance
  embeddings come from different models and live in different spaces.

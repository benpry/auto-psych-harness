**Image embeddings.** This run also gives each context:

- `image_embeddings`: image id -> the image's embedding from a pretrained
  CLIP image encoder (a unit vector), for the images in the trials' option
  sets and the reference images below, those that have an image file;
  images without one are absent;
- `reference_means`: image id -> the mean utterance embedding over the
  training (visible or reference) games for that image, for every image in
  them that has an image embedding (the same for every trial). Image and
  utterance embeddings come from different models and live in different
  spaces.

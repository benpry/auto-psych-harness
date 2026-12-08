<!-- One section per role; the engine picks the section named by the slot's role. -->
## explore

Propose a new model that explains the data in a way no model in the zoo does. Look at the data
first, and check the hypotheses already tried so you do not repeat them. $lens

## refine_best

Improve the best model so far, `$target` (in `zoo/$target.py`). Find where it misfits the
visible data and change the theory to fix that, rather than adding parameters that only fit noise.

## refine_other

Improve `$target` (in `zoo/$target.py`), which is not the best model but may capture something
the best one misses. Find where it misfits the visible data and change the theory to fix that.

## repair

Your previous attempt at this assignment was rejected. Your previous file, if you wrote one, is
in your workspace as `$model_filename`. Fix the problem and run the self-check before you finish.

The reason it was rejected:

    $reason

The original assignment follows.

$original

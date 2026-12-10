# Future Work

## Evaluate the sampling area

The [old soft matcher](soft-matching-old.md) averages pixels near each module's estimated
center, avoiding edges where a placement error can mix neighboring black and
white modules into gray. This leaves less image data in each average, but should
reduce contamination from adjacent modules.

The size of that averaging area hasn't been evaluated separately. Compare
smaller central areas with larger areas and whole-module averages on matched
images, varying placement error, module pitch, blur, and occlusion. Measure
placement accuracy, evidence on visible modules, and decoding success separately.
The current examples show sensitivity to placement; they do not establish which
sampling area works best.

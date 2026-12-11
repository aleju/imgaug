- Fixed `BlendAlphaMask` and derived augmenters (e.g.
  `BlendAlphaElementwise`, `BlendAlphaSimplexNoise`) crashing with
  `ValueError: cannot convert float NaN to integer` when augmenting
  keypoints with non-finite coordinates. #849

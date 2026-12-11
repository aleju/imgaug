- Fixed `MultiplyAndAddToBrightness`, `MultiplyBrightness` and
  `AddToBrightness` not being reproducible when `seed` was set, as their
  internally created child augmenters used the global RNG. #804

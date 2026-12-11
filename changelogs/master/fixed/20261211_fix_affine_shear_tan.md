- Fixed `Affine` (and `ShearX`, `ShearY`, `pillike.Affine`) using `tanh`
  instead of `tan` to compute the shear matrix, which caused shear angles
  to be applied too weakly (e.g. `45` degrees resulted in roughly
  `33` degrees). #789

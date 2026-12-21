# References & Theory

## Key References

- **Bammer, R., Markl, M., Barnett, A., Acar, B., Alley, M. T., Pelc, N. J., Glover, G. H., & Moseley, M. E. (2003).** Analysis and generalized correction of the effect of spatial gradient field distortions in diffusion-weighted imaging. *Magnetic Resonance in Medicine*, 50(3), 560–569.
- **Glasser, M. F., Sotiropoulos, S. N., Wilson, J. A., Coalson, T. S., Fischl, B., Andersson, J. L., Xu, J., Jbabdi, S., Webster, M., Polimeni, J. R., Van Essen, D. C., & Jenkinson, M. (2013).** The minimal preprocessing pipelines for the Human Connectome Project. *NeuroImage*, 80, 105–124.
- **Jovicich, J., Czanner, S., Greve, D., Haley, E., van der Kouwe, A., Gollub, R., Kennedy, D., Schmitt, F., Brown, G., MacFall, J., Fischl, B., & Dale, A. (2006).** Reliability in multi-site structural MRI studies: effects of gradient non-linearity correction on phantom and human data. *NeuroImage*, 30(2), 436–443.

## Upstream Projects & Code Acknowledgements

- [gradunwarp (HCP)](https://github.com/Washington-University/gradunwarp) — foundation for spherical harmonic gradient nonlinearity correction.
- [mrtrix3-pyio](https://github.com/dchristiaens/mrtrix3-pyio) — Python I/O support for MRtrix `.mif` files.
- [compute_spatial_btable.py](https://gist.github.com/tetsuyacht/6a4b59d9daccb4f62efa77f29be3c1f0/revisions) — voxelwise B-matrix estimation builds upon the work of `tetsuyacht` and `mpaquette`.

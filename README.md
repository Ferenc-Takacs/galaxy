# Empirical Verification of the Curvature-Dependent Cosmological Operator Across 383 SDSS MaNGA Galaxies


This repository contains the complete Python analysis pipeline, extracted radial velocity profiles, and cosmological structure-growth simulations accompanying the study:

> **Empirical Verification of the Curvature-Dependent Cosmological Operator $\Lambda(K, C^2) = \frac{1}{2}\sqrt{K} + \sqrt{C^2}$ Across 383 SDSS MaNGA Spiral and Elliptical Galaxies**  
> *Ferenc Takács (2026)*

---

## 1. Theoretical Overview

In this framework, the static cosmological constant $\Lambda$ in Einstein's field equations is replaced by a dynamic, locally covariant geometric invariant operator built from the Kretschmann scalar ($K = R_{\alpha\beta\gamma\delta}R^{\alpha\beta\gamma\delta}$) and the Weyl conformal invariant ($C^2 = C_{\alpha\beta\gamma\delta}C^{\alpha\beta\gamma\delta}$):

$$R_{\mu\nu} - \frac{1}{2} R g_{\mu\nu} + \left(\frac{1}{2}\sqrt{K} + \sqrt{C^2}\right) g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}$$

In the weak-field Painlevé–Gullstrand river-model representation outside an inner baryonic core transition radius $R_{\mathrm{ref}}$, the effective circular velocity profile is given by:

$$V_{K+W}^2(r) = V_{\mathrm{Kep}}^2(r) + \alpha_K \frac{G M_{\mathrm{bar}}(r)}{r} \ln\!\left(\frac{r}{R_{\mathrm{ref}}}\right) + \beta_W V_{\mathrm{rot}}(r) V_{\mathrm{Kep}}(r) \ln\!\left(\frac{r}{R_{\mathrm{ref}}}\right)$$

using unified global coupling parameters $\alpha_K = 0.800$ and $\beta_W = 0.400$, with morphology-dependent core transition radii ($R_{\mathrm{ref}} = 0.15\,R_{\max}$ for disk spirals and $R_{\mathrm{ref}} = 0.10\,R_{\max}$ for early-type ellipticals).

---

## 2. Summary of Key Results (383 SDSS DR17 MaNGA Galaxies)

| Morphological Sample | $N$ | Observed $V/V_{\mathrm{Kep}}$ | Model $V_{K+W}/V_{\mathrm{Kep}}$ | Pearson $R$ | Mean Rel. Error (Bias) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Spiral Galaxies** ($1 \le T \le 8$) | 220 | $2.017$ | $1.931$ | $0.8764$ | $15.1\%$ ($+0.1\%$) |
| **Elliptical Galaxies** ($T \le -3$) | 163 | $1.551$ | $1.724$ | $0.6097$ | $21.3\%$ ($+16.0\%$) |
| **Combined Full Sample** | **383** | **$1.819$** | **$1.843$** | **$0.8525$** | **$17.7\%$ ($+6.9\%$)** |

* **Cosmic Web Structure Formation (`zeldo2.py`):** Integrating the linearized perturbation growth equation from recombination ($z = 1100$, $\delta_{1100} = 1.5 \times 10^{-5}$) to $z = 0$ demonstrates that anisotropic Weyl tidal shear ($G_{\mathrm{eff}}/G \approx 6.16$ on megaparsec filament scales) drives pure baryonic matter across the non-linear collapse threshold ($\delta = 1$) at $z = 1.6$ and reaches $\delta(0) = 3.40$ today without dark matter halos.

---

## 3. Repository Structure

* `galaxy.py` – Core SDSS DR17 MaNGA FITS map extractor and 8-annulus kinematic profile calculator (`H-alpha` gas rotation & stellar velocity dispersion).
* `optimalizalo.py` – Global parameter optimizer verifying $\alpha_K = 0.800$ and $\beta_W = 0.400$ across the morphological sample.
* `statisztika.py` – Statistical evaluation script generating outer-zone anomaly metrics and `model_statistics_en/hu` plots.
* `radialis_elemzes.py` – Radial profile evolution analyzer across annuli 1–8 and $R_{\mathrm{ref}}$ scaling tests (`radial_profiles_en/hu`).
* `minta-kereso.py` – Case-study selector and plotter for representative spiral, giant elliptical, and quasi-Keplerian elliptical galaxies (`case_studies_en/hu`).
* `zeldo2.py` – RK4 cosmological perturbation integrator and Zel'dovich anisotropic filament collapse simulation (`cosmic_web_growth2_en/hu`).
* `osszesitett_sebesseg_profilok.csv` – Processed 8-annulus kinematic and baryonic mass profiles for the analyzed MaNGA galaxies.
* `verification_en.pdf` / `verification_hu.pdf` – Full manuscript drafts in English and Hungarian (including step-by-step mathematical derivations in Appendix A).

---

## 4. Citation & Related Works

If you use this code or dataset, please cite the Zenodo archive and the foundational papers:

1. **Software & Dataset:** Takács, F. (2026). *Ferenc-Takacs/galaxy: Empirical Verification on SDSS MaNGA Data*. Zenodo. https://doi.org/10.5281/zenodo.24366220
2. **Foundational Field Equations:** Takács, F. (2026). *A Version of Einstein's Equations Valid for the Entire Universe*. International Journal of Astronomy and Astrophysics, **16(3)**, 235–253. https://doi.org10.4236/ijaa.2026.163015
3. **Quantum & Subatomic Extension:** Takács, F. (2026). *ToE; Derivation of Quantum Phenomena from the Theory of Spacetime Geometry; Metric Tension in a Subatomic Environment*. Journal of Modern Physics, **17(10)**, 1245–1281. https://doi.org10.4236/jmp.2026.1710055

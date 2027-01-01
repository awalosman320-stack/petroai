# PETROAI equations reference

Generated from the calculator registry - do not edit by hand. Every equation is implemented as a tested Python function (see `tests/validation`).

## Drilling

### Hydrostatic pressure

Pressure of a static mud column: P = 0.052 x MW x TVD.

$$ P_h = 0.052 \, \rho_m \, D_{TVD} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Mud weight | `mud_weight_ppg` | ppg | 0.1 to 25.0 |
| True vertical depth | `tvd_ft` | ft | 0.0 to 50000.0 |

**Result unit:** psi

**Assumptions:** Static, incompressible mud column; Uniform mud density

**Reference:** Applied Drilling Engineering (Bourgoyne et al., 1986), Ch. 4

### Equivalent circulating density

Effective mud density while circulating, including annular friction.

$$ ECD = \rho_m + \frac{\Delta P_{ann}}{0.052 \, D_{TVD}} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Mud weight | `mud_weight_ppg` | ppg | 0.1 to 25.0 |
| Annular pressure loss | `annular_pressure_loss_psi` | psi | 0.0 to - |
| True vertical depth | `tvd_ft` | ft | 1.0 to 50000.0 |

**Result unit:** ppg

**Assumptions:** Annular pressure loss measured or modelled separately

**Reference:** Applied Drilling Engineering (Bourgoyne et al., 1986), Ch. 4

### Mechanical specific energy

Energy to remove a unit volume of rock (Teale). Tracks drilling efficiency.

$$ MSE = \frac{4\,WOB}{\pi d_b^2} + \frac{480\,T\,N}{d_b^2\,ROP} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Weight on bit | `wob_lbf` | lbf | 0.0 to - |
| Bit diameter | `bit_diameter_in` | in | 1.0 to 36.0 |
| Torque | `torque_ftlbf` | ft*lbf | 0.0 to - |
| Rotary speed | `rpm` | rpm | 0.0 to 400.0 |
| Rate of penetration | `rop_ft_hr` | ft/hr | 0.01 to - |

**Result unit:** psi

**Assumptions:** Surface torque and WOB used; downhole values may differ; Efficiency not applied (efficiency-adjusted MSE is lower)

**Reference:** Teale (1965)

### d-exponent

Normalised drillability (Jorden and Shirley); a falling trend in shale suggests rising pore pressure.

$$ d = \frac{\log_{10}\left(\frac{R}{60N}\right)}{\log_{10}\left(\frac{12W}{10^6 D}\right)} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Rate of penetration | `rop_ft_hr` | ft/hr | 0.01 to - |
| Rotary speed | `rpm` | rpm | 1.0 to - |
| Weight on bit | `wob_lbf` | lbf | 1.0 to - |
| Bit diameter | `bit_diameter_in` | in | 1.0 to 36.0 |

**Result unit:** dimensionless

**Assumptions:** Same bit type and hydraulics across compared intervals

**Reference:** Jorden and Shirley (1966); Applied Drilling Engineering (Bourgoyne et al., 1986), Ch. 6

### Corrected d-exponent

d-exponent corrected for mud weight (Rehm and McClendon).

$$ d_c = d \, \frac{\rho_{n}}{ECD} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| d-exponent | `d` | dimensionless | 0.01 to - |
| Normal pore pressure gradient | `normal_gradient_ppg` | ppg | 7.0 to 12.0 |
| ECD | `ecd_ppg` | ppg | 1.0 to 25.0 |

**Result unit:** dimensionless

**Assumptions:** A decreasing dc trend in shale suggests rising pore pressure; it is an indicator, not a measurement

**Reference:** Rehm and McClendon (1971)

## Pressure

### Pressure gradient and EMW

Pressure gradient and equivalent mud weight for a pressure at depth.

$$ G = \frac{P}{D_{TVD}}, \qquad EMW = \frac{P}{0.052\,D_{TVD}} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Pressure | `pressure_psi` | psi | 0.0 to - |
| True vertical depth | `tvd_ft` | ft | 1.0 to - |

**Result unit:** psi/ft

**Reference:** Applied Drilling Engineering (Bourgoyne et al., 1986), Ch. 6

### Eaton pore pressure

Pore pressure gradient from a log's departure from its normal compaction trend.

$$ P_p = S - (S - P_n)\left(\text{observed / normal}\right)^{1.2} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Overburden gradient | `overburden_gradient` | psi/ft | 0.5 to 1.3 |
| Normal pore pressure gradient | `normal_gradient` | psi/ft | 0.4 to 0.55 |
| Observed log value | `observed` | log unit | 1e-06 to - |
| Normal trend value | `normal_trend` | log unit | 1e-06 to - |
| Log type | `method` | - | choice: resistivity, sonic, dc_exponent |

**Result unit:** psi/ft

**Assumptions:** Shale-only data points; Normal compaction trend correctly picked; Exponent is a regional default; calibrate against measured pressures

**Reference:** Eaton (1975), SPE 5544

## Rock properties

### Porosity from density log

Porosity from bulk density with matrix and fluid densities.

$$ \phi = \frac{\rho_{ma} - \rho_b}{\rho_{ma} - \rho_f} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Bulk density | `bulk_density` | g/cm3 | 1.0 to 3.2 |
| Matrix density | `matrix_density` | g/cm3 | 2.0 to 3.2 |
| Fluid density | `fluid_density` | g/cm3 | 0.5 to 1.3 |

**Result unit:** fraction

**Assumptions:** Clean formation (no shale correction); Matrix 2.65 sandstone, 2.71 limestone, 2.87 dolomite g/cm3

**Reference:** Ahmed (2019), Ch. 4

### Core permeability (Darcy)

Absolute permeability from a steady-state core flood, in Darcy units.

$$ k = \frac{q\,\mu\,L}{A\,\Delta P} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Flow rate | `flow_rate_cc_s` | cm3/s | 1e-06 to - |
| Viscosity | `viscosity_cp` | cP | 0.01 to - |
| Core length | `length_cm` | cm | 0.1 to - |
| Cross-sectional area | `area_cm2` | cm2 | 0.01 to - |
| Pressure drop | `pressure_drop_atm` | atm | 1e-06 to - |

**Result unit:** md

**Assumptions:** Single-phase, incompressible, laminar flow; Core 100% saturated with the flowing fluid; No Klinkenberg (gas slippage) correction

**Reference:** Darcy (1856); Ahmed (2019), Ch. 4

### Water saturation (Archie)

Water saturation of a clean formation from resistivity logs.

$$ S_w = \left(\frac{a\,R_w}{\phi^m\,R_t}\right)^{1/n} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| True resistivity Rt | `rt` | ohm-m | 0.01 to - |
| Water resistivity Rw | `rw` | ohm-m | 0.001 to - |
| Porosity | `porosity` | fraction | 0.01 to 0.5 |
| Tortuosity a | `a` | - | 0.3 to 2.0 |
| Cementation m | `m` | - | 1.0 to 3.5 |
| Saturation n | `n` | - | 1.0 to 3.5 |

**Result unit:** fraction

**Assumptions:** Clean (shale-free) formation; a, m, n defaults are for consolidated sandstone; calibrate with core data

**Reference:** Archie (1942)

### Oil in place (volumetric)

Original oil in place: N = 7758 A h phi (1 - Sw) / Bo.

$$ N = \frac{7758\,A\,h\,\phi\,(1 - S_{wi})}{B_{oi}} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Area | `area_acres` | acres | 0.1 to - |
| Net pay | `thickness_ft` | ft | 0.1 to - |
| Porosity | `porosity` | fraction | 0.01 to 0.5 |
| Water saturation | `water_saturation` | fraction | 0.0 to 0.99 |
| Boi | `bo_rb_stb` | rb/STB | 1.0 to 3.0 |

**Result unit:** STB

**Assumptions:** Average properties represent the whole volume; 1 acre-ft = 7,758 bbl

**Reference:** Craft and Hawkins (2015), Ch. 2

## Reservoir flow

### Linear flow (Darcy)

Steady linear flow through porous media.

$$ q = \frac{0.001127\,k\,A\,\Delta p}{\mu\,B\,L} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Permeability | `k_md` | md | 0.0001 to - |
| Flow area | `area_ft2` | ft2 | 0.01 to - |
| Pressure drop | `dp_psi` | psi | 0.0 to - |
| Viscosity | `mu_cp` | cP | 0.01 to - |
| Length | `length_ft` | ft | 0.01 to - |
| FVF | `b_rb_stb` | rb/STB | 1.0 to 3.0 |

**Result unit:** STB/d

**Assumptions:** Steady-state, single-phase, incompressible, horizontal flow

**Reference:** Ahmed, Reservoir Engineering Handbook (2019), Ch. 6

### Radial inflow (steady state)

Oil rate into a well with constant pressure at the drainage boundary.

$$ q = \frac{0.00708\,k\,h\,(p_e - p_{wf})}{\mu\,B\,\left[\ln(r_e/r_w) + S\right]} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Permeability | `k_md` | md | 0.0001 to - |
| Net pay | `h_ft` | ft | 0.1 to - |
| Boundary pressure pe | `pe_psi` | psi | 1.0 to - |
| Flowing pressure pwf | `pwf_psi` | psi | 0.0 to - |
| Oil viscosity | `mu_cp` | cP | 0.01 to - |
| Bo | `b_rb_stb` | rb/STB | 1.0 to 3.0 |
| Drainage radius | `re_ft` | ft | 1.0 to - |
| Wellbore radius | `rw_ft` | ft | 0.01 to 3.0 |
| Skin | `skin` | - | -6.0 to 200.0 |

**Result unit:** STB/d

**Assumptions:** Steady state (constant pressure at re); Single-phase oil above bubble point; Homogeneous, isotropic, fully penetrating well

**Reference:** Ahmed, Reservoir Engineering Handbook (2019), Ch. 6

### Radial inflow (pseudo-steady state)

Oil rate and productivity index in a bounded, depleting drainage area.

$$ q = \frac{0.00708\,k\,h\,(\bar{p} - p_{wf})}{\mu\,B\,\left[\ln(r_e/r_w) - 0.75 + S\right]} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Permeability | `k_md` | md | 0.0001 to - |
| Net pay | `h_ft` | ft | 0.1 to - |
| Average reservoir pressure | `p_avg_psi` | psi | 1.0 to - |
| Flowing pressure pwf | `pwf_psi` | psi | 0.0 to - |
| Oil viscosity | `mu_cp` | cP | 0.01 to - |
| Bo | `b_rb_stb` | rb/STB | 1.0 to 3.0 |
| Drainage radius | `re_ft` | ft | 1.0 to - |
| Wellbore radius | `rw_ft` | ft | 0.01 to 3.0 |
| Skin | `skin` | - | -6.0 to 200.0 |

**Result unit:** STB/d

**Assumptions:** Pseudo-steady state: boundaries felt, pressure declining uniformly; Circular drainage area, well at centre; Single-phase oil

**Reference:** Ahmed, Reservoir Engineering Handbook (2019), Ch. 6

### Productivity index

J = q / (p_avg - pwf) and straight-line absolute open flow.

$$ J = \frac{q_o}{\bar{p} - p_{wf}} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Oil rate | `rate_stb_d` | STB/d | 0.01 to - |
| Average reservoir pressure | `p_avg_psi` | psi | 1.0 to - |
| Flowing pressure | `pwf_psi` | psi | 0.0 to - |

**Result unit:** STB/d/psi

**Assumptions:** Straight-line IPR: valid above the bubble point only

**Reference:** Ahmed, Reservoir Engineering Handbook (2019), Ch. 6

### Skin pressure drop

Extra pressure drop near the wellbore caused by damage (S > 0).

$$ \Delta p_{skin} = \frac{141.2\,q\,\mu\,B}{k\,h}\,S $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Rate | `rate_stb_d` | STB/d | - to - |
| Viscosity | `mu_cp` | cP | 0.01 to - |
| FVF | `b_rb_stb` | rb/STB | 1.0 to 3.0 |
| Permeability | `k_md` | md | 0.0001 to - |
| Net pay | `h_ft` | ft | 0.1 to - |
| Skin | `skin` | - | -6.0 to 200.0 |

**Result unit:** psi

**Assumptions:** Positive skin = damage, negative = stimulation

**Reference:** Hawkins (1956); Ahmed, Reservoir Engineering Handbook (2019), Ch. 6

### Transient pressure (line source)

Pressure at radius r and time t around a well producing at constant rate (radial diffusivity, Ei solution).

$$ p(r,t) = p_i + \frac{70.6\,q\,\mu\,B}{k\,h}\,\mathrm{Ei}\!\left(-\frac{948\,\phi\,\mu\,c_t\,r^2}{k\,t}\right) $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Initial pressure | `pi_psi` | psi | 1.0 to - |
| Rate | `q_stb_d` | STB/d | 0.01 to - |
| Bo | `b_rb_stb` | rb/STB | 1.0 to 3.0 |
| Viscosity | `mu_cp` | cP | 0.01 to - |
| Permeability | `k_md` | md | 0.0001 to - |
| Net pay | `h_ft` | ft | 0.1 to - |
| Porosity | `phi` | fraction | 0.01 to 0.45 |
| Total compressibility | `ct_per_psi` | 1/psi | 1e-08 to 0.001 |
| Radius | `r_ft` | ft | 0.01 to - |
| Time | `t_hr` | hr | 0.0001 to - |
| Wellbore radius | `rw_ft` | ft | 0.01 to 3.0 |

**Result unit:** psi

**Assumptions:** Infinite-acting, homogeneous reservoir; constant rate; slightly compressible single-phase fluid; Skin not included in Ei solution

**Reference:** Lee, Well Testing (1982), Ch. 1; Ahmed, Reservoir Engineering Handbook (2019), Ch. 6

## Fluid properties

### Bubble-point pressure (Standing)

Bubble point from solution GOR, oil and gas gravity and temperature.

$$ p_b = 18.2\left[\left(\frac{R_s}{\gamma_g}\right)^{0.83}10^{a} - 1.4\right],\quad a = 0.00091\,T - 0.0125\,API $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Solution GOR | `rs_scf_stb` | scf/STB | 1.0 to - |
| Oil gravity | `api` | deg API | 5.0 to 70.0 |
| Temperature | `temperature_f` | deg F | 40.0 to 400.0 |
| Gas gravity | `gas_gravity` | air = 1 | 0.55 to 1.5 |

**Result unit:** psia

**Assumptions:** California crude data base; typical accuracy about 5-10 %

**Reference:** Standing (1947); Ahmed (2019), Ch. 2

### Oil PVT (Bo, Rs, viscosity)

Oil formation volume factor, solution GOR and viscosity at a pressure.

$$ B_o = 0.9759 + 0.00012\left[R_s\left(\frac{\gamma_g}{\gamma_o}\right)^{0.5} + 1.25\,T\right]^{1.2} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Pressure | `pressure_psia` | psia | 14.7 to - |
| Oil gravity | `api` | deg API | 5.0 to 70.0 |
| Temperature | `temperature_f` | deg F | 40.0 to 400.0 |
| Gas gravity | `gas_gravity` | air = 1 | 0.55 to 1.5 |
| Solution GOR at bubble point | `rsb_scf_stb` | scf/STB | 1.0 to - |

**Result unit:** rb/STB

**Assumptions:** Above pb: Bo = Bob exp(co (pb - p)) with co = 1e-5 1/psi

**Reference:** Standing (1947); Beggs and Robinson (1975); Vazquez and Beggs (1980)

### Gas formation volume factor

Bg = 0.02827 z T / p.

$$ B_g = 0.02827\,\frac{z\,T}{p} $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Gas deviation factor z | `z` | - | 0.2 to 2.0 |
| Temperature | `temperature_f` | deg F | -40.0 to 500.0 |
| Pressure | `pressure_psia` | psia | 14.7 to - |

**Result unit:** ft3/scf

**Assumptions:** Standard conditions 14.7 psia and 60 deg F

**Reference:** Ahmed (2019), Ch. 2

## Production

### Maximum rate from a well test (Vogel / composite IPR)

q_max and productivity from one test point; set pb >= pr for a saturated reservoir.

$$ q_o = q_b + \frac{J\,p_b}{1.8}\left[1 - 0.2\frac{p_{wf}}{p_b} - 0.8\left(\frac{p_{wf}}{p_b}\right)^2\right],\quad q_b = J(\bar{p}_r - p_b) $$

| Input | Symbol | Unit (field) | Valid range |
| --- | --- | --- | --- |
| Average reservoir pressure | `pr_psi` | psi | 1.0 to - |
| Test oil rate | `q_test` | STB/d | 0.01 to - |
| Test flowing pressure | `pwf_test` | psi | 0.0 to - |
| Bubble-point pressure | `pb_psi` | psi | 0.0 to - |

**Result unit:** STB/d

**Assumptions:** Straight-line IPR above pb, Vogel below pb

**Reference:** Vogel (1968); Brown (1984)

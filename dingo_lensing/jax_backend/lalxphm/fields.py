"""Struct fields that the JAX evaluator reads from LAL's IMRPhenomXPHM setup.

Each entry is (kind, field, dtype, count). `kind` names the LAL struct:

  wf       IMRPhenomXWaveformStruct          (22 mode / global)
  prec     IMRPhenomXPrecessionStruct
  amp22    IMRPhenomXAmpCoefficients         (22 mode)
  phase22  IMRPhenomXPhaseCoefficients       (22 mode)
  hmwf     IMRPhenomXHMWaveformStruct        (per higher mode)
  hmamp    IMRPhenomXHMAmpCoefficients       (per higher mode)
  hmphase  IMRPhenomXHMPhaseCoefficients     (per higher mode)
  hmamp22, hmphase22: the mode-local 22 coefficient structs (same C types as
           amp22/phase22) that SpheroidalToSpherical uses for the (3,2) mode.

build.py turns this list into fields_table.h (offsetof/sizeof), and the
loader checks every size against dtype*count, so a header/binary mismatch
fails loudly instead of reading garbage.
"""

KINDS = ("wf", "prec", "amp22", "phase22", "hmwf", "hmamp", "hmphase")
C_TYPES = {
    "wf": "IMRPhenomXWaveformStruct",
    "prec": "IMRPhenomXPrecessionStruct",
    "amp22": "IMRPhenomXAmpCoefficients",
    "phase22": "IMRPhenomXPhaseCoefficients",
    "hmwf": "IMRPhenomXHMWaveformStruct",
    "hmamp": "IMRPhenomXHMAmpCoefficients",
    "hmphase": "IMRPhenomXHMPhaseCoefficients",
}


def _many(kind, names, dtype="f8"):
    return [(kind, n, dtype, 1) for n in names.split()]


FIELDS = (
    # ---- waveform struct ----
    _many("wf", "eta M_sec f_max_prime fMin deltaF amp0 ampNorm fRING fDAMP q chi1L chi2L Mtot MfRef phi0")
    + _many(
        "wf",
        "IMRPhenomXInspiralPhaseVersion IMRPhenomXIntermediatePhaseVersion IMRPhenomXRingdownPhaseVersion "
        "IMRPhenomXInspiralAmpVersion IMRPhenomXIntermediateAmpVersion IMRPhenomXRingdownAmpVersion "
        "APPLY_PNR_DEVIATIONS IMRPhenomXReturnCoPrec PhenomXOnlyReturnPhase IMRPhenomXPNRForceXHMAlignment",
        "i4",
    )
    # ---- 22 phase ----
    + _many(
        "phase22",
        "phi_minus2 phi_minus1 phi0 phi1 phi2 phi3 phi4 phi5 phi6 phi7 phi8 phi9 "
        "phi5L phi6L phi8L phi9L sigma1 sigma2 sigma3 sigma4 sigma5 phiNorm "
        "b0 b1 b2 b3 b4 cLGR c0 c1 c2 c4ov3 cLovfda C1Int C2Int C1MRD C2MRD fPhaseMatchIN fPhaseMatchIM",
    )
    # ---- 22 amplitude ----
    + _many(
        "amp22",
        "pnInitial pnOneThird pnTwoThirds pnThreeThirds pnFourThirds pnFiveThirds pnSixThirds "
        "rho1 rho2 rho3 delta0 delta1 delta2 delta3 delta4 delta5 gammaR gammaD13 gammaD2 "
        "gamma1 gamma2 gamma3 fAmpMatchIN fAmpRDMin",
    )
    # ---- precession (MSA + NNLO + twist-up) ----
    + _many(
        "prec",
        "eta eta2 eta3 eta4 inveta inveta2 inveta3 inveta4 sqrt_inveta c1 c1_over_eta SAv2 SAv invSAv invSAv2 "
        "S1_norm_2 S2_norm_2 S_0_norm_2 qq delta_qq Seff dotS1Ln dotS2Ln psi0 psi1 psi2 g0 "
        "Omegaz0_coeff Omegaz1_coeff Omegaz2_coeff Omegaz3_coeff Omegaz4_coeff Omegaz5_coeff phiz_0 "
        "Omegazeta0_coeff Omegazeta1_coeff Omegazeta2_coeff Omegazeta3_coeff Omegazeta4_coeff Omegazeta5_coeff zeta_0 "
        "alpha_offset alpha_offset_1 alpha_offset_3 alpha_offset_4 "
        "epsilon_offset epsilon_offset_1 epsilon_offset_3 epsilon_offset_4 "
        "sqrt2 sqrt5 sqrt6 sqrt7 sqrt10 sqrt14 sqrt15 sqrt30 sqrt70 PolarizationSymmetry zeta_polarization "
        "alpha1 alpha2 alpha3 alpha4L alpha5 epsilon1 epsilon2 epsilon3 epsilon4L epsilon5 "
        "L0 L1 L2 L3 L4 L5 L6 L7 L8 L8L Sperp SL",
    )
    + [("prec", "constants_L", "f8", 5)]
    + _many(
        "prec",
        "Y2m2 Y2m1 Y20 Y21 Y22 Y3m3 Y3m2 Y3m1 Y30 Y31 Y32 Y33 "
        "Y4m4 Y4m3 Y4m2 Y4m1 Y40 Y41 Y42 Y43 Y44",
        "c16",
    )
    + _many(
        "prec",
        "IMRPhenomXPrecVersion MBandPrecVersion IMRPhenomXPNRUseTunedAngles IMRPhenomXAntisymmetricWaveform "
        "precessing_tag",
        "i4",
    )
    # ---- higher-mode waveform struct ----
    + _many("hmwf", "fRING fDAMP timeshift phaseshift phiref22 ampNorm fPhaseRDflat fAmpRDfalloff")
    + _many(
        "hmwf",
        "IMRPhenomXHMReleaseVersion IMRPhenomXHMRingdownAmpVersion IMRPhenomXHMRingdownPhaseVersion "
        "IMRPhenomXHMInspiralAmpFreqsVersion modeTag MixingOn AmpEMR Ampzero useFAmpPN ell emm",
        "i4",
    )
    + [("hmwf", "mixingCoeffs", "c8", 4)]
    # ---- higher-mode amplitude ----
    + _many(
        "hmamp",
        "fAmpMatchIN fAmpMatchInt12 fAmpMatchIM fRDAux PNdominant PNdominantlm ampNorm PNglobalfactor "
        "rho1 rho2 rho3 delta0 delta1 delta2 delta3 delta4 delta5 alpha0 alpha1 alpha2 alpha3 alpha4 "
        "fcutInsp_seven_thirds fcutInsp_eight_thirds fcutInsp_three "
        "xdot5 xdot6 xdot65 xdot7 xdot75 xdot8 xdot8Log xdot85 log2pi_two_thirds PNTDfactor",
    )
    + _many(
        "hmamp",
        "pnInitial pnOneThird pnTwoThirds pnThreeThirds pnFourThirds pnFiveThirds pnSixThirds "
        "x05 x1 x15 x25 x2 x3",
        "c16",
    )
    + [
        ("hmamp", "InspiralCoefficient", "f8", 3),
        ("hmamp", "InterCoefficient", "f8", 8),
        ("hmamp", "RDCoefficient", "f8", 6),
        ("hmamp", "RDAuxCoefficient", "f8", 4),
        ("hmamp", "PNdominantlmpower", "u2", 1),
        ("hmamp", "nCoefficientsInter", "u2", 1),
        ("hmamp", "nCoefficientsRDAux", "u2", 1),
        ("hmamp", "InspRescaleFactor", "u2", 1),
        ("hmamp", "RDRescaleFactor", "u2", 1),
        ("hmamp", "InterAmpPolOrder", "i4", 1),
    ]
    # ---- higher-mode phase ----
    + _many(
        "hmphase",
        "fPhaseMatchIN fPhaseMatchIM deltaphiLM alpha0 alpha2 alphaL phi0_S alpha0_S alpha2_S alpha4_S alphaL_S "
        "c0 c1 c2 c3 c4 cL CRD C1RD CINSP C1INSP",
    )
    + [
        ("hmphase", "phi", "f8", 13),
        ("hmphase", "phiL", "f8", 13),
        ("hmphase", "RDCoefficient", "f8", 11),
    ]
)

# The (3,2) mode's SpheroidalToSpherical evaluates the 22 phase and ringdown
# amplitude from its own mode-local copies; they reuse the 22 field lists.
HM22_FIELDS = [(k, n, d, c) for (k, n, d, c) in FIELDS if k in ("amp22", "phase22")]

DTYPE_SIZE = {"f8": 8, "i4": 4, "u2": 2, "c16": 16, "c8": 8}

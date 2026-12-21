"""Per-frequency IMRPhenomXPHM evaluation in JAX, mirroring LALSimulation.

The per-sample coefficients come from LAL itself (lalsetup.XPHMSetup), so the
ill-conditioned setup (collocation solves, finite-difference phase derivatives
of the (3,2) mode, MSA initialisation) is bit-identical to LAL. This module
ports only the per-frequency code paths of XLALSimIMRPhenomXPHM (uniform
grid, no multibanding), keeping LAL's operation order:

  IMRPhenomXASGenerateFD loop                 -> mode_22
  IMRPhenomXHMGenerateFDOneMode loop          -> mode_hm
  IMRPhenomXPHMTwistUp (+ MSA / NNLO angles)  -> twist
  IMRPhenomXPHM_hplushcross (sum, zeta rot.)  -> xphm_polarizations

Only the model versions selected by LAL's defaults are implemented; supported()
rejects anything else.
"""
import numpy as np

import jax
import jax.numpy as jnp

LAL_PI = np.pi
LAL_TWOPI = 2.0 * np.pi
FALSE_ZERO = 1.0e-15
GSL_DBL_EPSILON = 2.2204460492503131e-16

HM_MODES = ((2, 1), (3, 2), (3, 3), (4, 4))  # shim order; LAL sums 21, 22, 32, 33, 44


# ----------------------------------------------------------------------------
# checks on the setup
# ----------------------------------------------------------------------------
def supported(C):
    """Raise if a sample uses a code path this module does not implement."""
    ex = C["extras"]
    bad = []

    def need(key, ok, values):
        v = np.asarray(C[key])
        if not np.all(ok(v)):
            bad.append(f"{key} in {np.unique(v)} (supported: {values})")

    if np.any(ex[:, 0] != 0):
        bad.append(f"LAL setup failed for samples {np.nonzero(ex[:, 0])[0][:10]}")
    need("wf.IMRPhenomXInspiralPhaseVersion", lambda v: v == 104, "104")
    need("wf.IMRPhenomXIntermediatePhaseVersion", lambda v: (v == 104) | (v == 105), "104, 105")
    need("wf.IMRPhenomXRingdownPhaseVersion", lambda v: v == 105, "105")
    need("wf.IMRPhenomXInspiralAmpVersion", lambda v: v == 103, "103")
    need("wf.IMRPhenomXIntermediateAmpVersion", lambda v: (v == 104) | (v == 105) | (v == 1043), "104, 105")
    need("wf.IMRPhenomXRingdownAmpVersion", lambda v: v == 103, "103")
    for k in ("APPLY_PNR_DEVIATIONS", "IMRPhenomXReturnCoPrec", "PhenomXOnlyReturnPhase"):
        need("wf." + k, lambda v: v == 0, "0")
    need("prec.IMRPhenomXPrecVersion", lambda v: np.isin(v, (102, 222, 223)), "102 (fallback), 222, 223")
    need("prec.MBandPrecVersion", lambda v: v == 0, "0")
    need("prec.IMRPhenomXPNRUseTunedAngles", lambda v: v == 0, "0")
    need("prec.IMRPhenomXAntisymmetricWaveform", lambda v: v == 0, "0")
    need("hmwf.IMRPhenomXHMReleaseVersion", lambda v: v != 122019, "!= 122019")
    need("hmwf.IMRPhenomXHMRingdownAmpVersion", lambda v: (v == 1) | (v == 2), "1, 2")
    need("hmwf.IMRPhenomXHMInspiralAmpFreqsVersion", lambda v: v != 122018, "!= 122018")
    need("hmwf.useFAmpPN", lambda v: v == 0, "0")
    mixing = np.asarray(C["hmwf.MixingOn"])
    active = ex[:, 6:10] > 0
    if np.any(active[:, 1] & (mixing[:, 1] != 1)) or np.any(active[:, [0, 2, 3]] & (mixing[:, [0, 2, 3]] != 0)):
        bad.append("mode mixing must be on for (3,2) only")
    if bad:
        raise NotImplementedError("IMRPhenomXPHM setup outside the JAX port: " + "; ".join(bad))


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _cexp_i(x):
    """cexp(I*x) for real x."""
    return jax.lax.complex(jnp.cos(x), jnp.sin(x))


def _rc(r, z):
    """real * complex, component-wise as C does for double * double complex."""
    return jax.lax.complex(r * jnp.real(z), r * jnp.imag(z))


def powers(x):
    """IMRPhenomX_Initialize_Powers."""
    sixth = jnp.power(x, 1.0 / 6.0)
    p = {}
    p["one_sixth"] = sixth
    p["m_one_sixth"] = 1.0 / sixth
    p["m_one"] = 1.0 / x
    p["itself"] = x
    p["one_third"] = sixth * sixth
    p["m_one_third"] = 1.0 / p["one_third"]
    p["two_thirds"] = p["one_third"] * p["one_third"]
    p["m_two_thirds"] = 1.0 / p["two_thirds"]
    p["four_thirds"] = p["two_thirds"] * p["two_thirds"]
    p["m_four_thirds"] = 1.0 / p["four_thirds"]
    p["five_thirds"] = p["four_thirds"] * p["one_third"]
    p["m_five_thirds"] = 1.0 / p["five_thirds"]
    p["seven_thirds"] = p["four_thirds"] * x
    p["m_seven_thirds"] = 1.0 / p["seven_thirds"]
    p["eight_thirds"] = p["seven_thirds"] * p["one_third"]
    p["m_eight_thirds"] = 1.0 / p["eight_thirds"]
    p["two"] = x * x
    p["three"] = p["two"] * x
    p["four"] = p["three"] * x
    p["five"] = p["four"] * x
    p["m_two"] = 1.0 / p["two"]
    p["m_three"] = 1.0 / p["three"]
    p["m_four"] = 1.0 / p["four"]
    p["m_five"] = 1.0 / p["five"]
    p["seven_sixths"] = p["one_sixth"] * p["itself"]
    p["m_seven_sixths"] = p["m_one_sixth"] * p["m_one"]
    p["log"] = jnp.log(x)
    p["sqrt"] = p["one_sixth"] * p["one_sixth"] * p["one_sixth"]
    return p


# ----------------------------------------------------------------------------
# 22 mode (IMRPhenomX)
# ----------------------------------------------------------------------------
def _phase22_insp(Mf, p, P):
    phasing = 0.0
    phasing = phasing + P["phi_minus2"] / p["two_thirds"]
    phasing = phasing + P["phi_minus1"] / p["one_third"]
    phasing = phasing + P["phi0"]
    phasing = phasing + P["phi1"] * p["one_third"]
    phasing = phasing + P["phi2"] * p["two_thirds"]
    phasing = phasing + P["phi3"] * Mf
    phasing = phasing + P["phi4"] * p["four_thirds"]
    phasing = phasing + P["phi5"] * p["five_thirds"]
    phasing = phasing + P["phi5L"] * p["five_thirds"] * p["log"]
    phasing = phasing + P["phi6"] * p["two"]
    phasing = phasing + P["phi6L"] * p["two"] * p["log"]
    phasing = phasing + P["phi7"] * p["seven_thirds"]
    phasing = phasing + P["phi8"] * p["eight_thirds"]
    phasing = phasing + P["phi8L"] * p["eight_thirds"] * p["log"]
    phasing = phasing + P["phi9"] * p["three"]
    phasing = phasing + P["phi9L"] * p["three"] * p["log"]
    phasing = phasing + (
        P["sigma1"] * p["eight_thirds"]
        + P["sigma2"] * p["three"]
        + P["sigma3"] * p["one_third"] * p["three"]
        + P["sigma4"] * p["two_thirds"] * p["three"]
        + P["sigma5"] * p["itself"] * p["three"]
    )
    phasing = phasing * P["phiNorm"] * p["m_five_thirds"]
    return phasing


def _phase22_int(f, p, W, P):
    invff1, invff2, invff3, logfv = p["m_one"], p["m_two"], p["m_three"], p["log"]
    frd, fda = W["fRING"], W["fDAMP"]
    cL = P["cLGR"]
    atan_term = (2.0 * cL * jnp.arctan((f - frd) / (2.0 * fda))) / fda
    v104 = P["b0"] * f + P["b1"] * logfv - P["b2"] * invff1 - (P["b4"] * invff3 / 3.0) + atan_term
    v105 = (
        P["b0"] * f + P["b1"] * logfv - P["b2"] * invff1 - P["b3"] * invff2 / 2.0 - (P["b4"] * invff3 / 3.0)
        + atan_term
    )
    return jnp.where(W["IMRPhenomXIntermediatePhaseVersion"] == 104, v104, v105)


def _phase22_rd(ff, p, W, P):
    invf, invf3, f2o3 = p["m_one"], p["m_three"], p["two_thirds"]
    frd, fda = W["fRING"], W["fDAMP"]
    return (
        P["c0"] * ff + 1.5 * P["c1"] * f2o3 - P["c2"] * invf - P["c4ov3"] * invf3
        + (P["cLovfda"] * jnp.arctan((ff - frd) / fda))
    )


def phase22_lal(ff, p, W, P):
    """IMRPhenomX_Phase_22 (StepFuncBool boundaries: >=)."""
    ins = _phase22_insp(ff, p, P)
    rd = _phase22_rd(ff, p, W, P) + P["C1MRD"] + (P["C2MRD"] * ff)
    it = _phase22_int(ff, p, W, P) + P["C1Int"] + (P["C2Int"] * ff)
    return jnp.where(ff < P["fPhaseMatchIN"], ins, jnp.where(ff >= P["fPhaseMatchIM"], rd, it))


def _amp22_insp(Mf, p, A):
    return (
        A["pnInitial"]
        + p["one_third"] * A["pnOneThird"]
        + p["two_thirds"] * A["pnTwoThirds"]
        + Mf * A["pnThreeThirds"]
        + Mf
        * (
            +p["one_third"] * A["pnFourThirds"]
            + p["two_thirds"] * A["pnFiveThirds"]
            + Mf * A["pnSixThirds"]
            + Mf * (+p["one_third"] * A["rho1"] + p["two_thirds"] * A["rho2"] + Mf * A["rho3"])
        )
    )


def _amp22_int(ff, p, W, A):
    a0, a1, a2, a3, a4, a5 = (A[f"delta{i}"] for i in range(6))
    p104 = a0 + ff * (a1 + ff * (a2 + ff * (a3 + ff * a4)))
    p105 = a0 + ff * (a1 + ff * (a2 + ff * (a3 + ff * (a4 + ff * a5))))
    poly = jnp.where(W["IMRPhenomXIntermediateAmpVersion"] == 105, p105, p104)
    return p["seven_sixths"] / poly


def _amp22_rd(ff, W, A):
    dfr = ff - W["fRING"]
    return jnp.exp(-dfr * A["gammaR"]) * (A["gammaD13"]) / (dfr * dfr + A["gammaD2"])


def mode_22(Mf, p, W, A, P, linb, phifRef, Amp0):
    """IMRPhenomXASGenerateFD loop body (lina = 0, no tides)."""
    C1IM, C2IM, C1RD, C2RD = P["C1Int"], P["C2Int"], P["C1MRD"], P["C2MRD"]
    phi = jnp.where(
        Mf < P["fPhaseMatchIN"],
        _phase22_insp(Mf, p, P),
        jnp.where(
            Mf > P["fPhaseMatchIM"],
            _phase22_rd(Mf, p, W, P) + C1RD + (C2RD * Mf),
            _phase22_int(Mf, p, W, P) + C1IM + (C2IM * Mf),
        ),
    )
    inveta = 1.0 / W["eta"]
    phi = phi * inveta
    phi = phi + (linb * Mf + 0.0 + phifRef)
    amp = jnp.where(
        Mf < A["fAmpMatchIN"],
        _amp22_insp(Mf, p, A),
        jnp.where(Mf > A["fAmpRDMin"], _amp22_rd(Mf, W, A), _amp22_int(Mf, p, W, A)),
    )
    return _rc(Amp0 * p["m_seven_sixths"] * amp, _cexp_i(phi))


# ----------------------------------------------------------------------------
# higher modes (IMRPhenomXHM)
# ----------------------------------------------------------------------------
def _rescale(p, A, which):
    """RescaleFactor."""
    lmfac = {
        1: p["one_third"],
        2: p["two_thirds"],
        3: p["itself"],
        4: p["four_thirds"],
    }
    f2 = 0.0
    for k, v in lmfac.items():
        f2 = jnp.where(A["PNdominantlmpower"] == k, A["PNdominant"] * p["m_seven_sixths"] * A["PNdominantlm"] * v, f2)
    return jnp.where(which == 0, 1.0, jnp.where(which == 1, A["ampNorm"] * p["m_seven_sixths"], f2))


def _hm_pnamp(p, H, A):
    z = (
        A["pnInitial"]
        + _rc(p["one_third"], A["pnOneThird"])
        + _rc(p["two_thirds"], A["pnTwoThirds"])
        + _rc(p["itself"], A["pnThreeThirds"])
        + _rc(p["four_thirds"], A["pnFourThirds"])
        + _rc(p["five_thirds"], A["pnFiveThirds"])
        + _rc(p["two"], A["pnSixThirds"])
    )
    pnAmp = jnp.abs(z)
    r0 = pnAmp * (A["PNglobalfactor"] * p["m_seven_sixths"] * H["ampNorm"])
    r1 = pnAmp * A["PNglobalfactor"]
    irf = A["InspRescaleFactor"]
    return jnp.where(irf == 0, r0, jnp.where(irf == 1, r1, pnAmp))


def _hm_amp_insp(p, H, A):
    InspAmp = _hm_pnamp(p, H, A)
    IC = A["InspiralCoefficient"]
    pseudo = (
        p["seven_thirds"] / A["fcutInsp_seven_thirds"] * IC[0]
        + p["eight_thirds"] / A["fcutInsp_eight_thirds"] * IC[1]
        + p["three"] / A["fcutInsp_three"] * IC[2]
    )
    pseudo = pseudo * (p["m_seven_sixths"] * A["PNdominant"])
    InspAmp = InspAmp + pseudo
    irf = A["InspRescaleFactor"]
    return jnp.where(irf != 0, InspAmp / _rescale(p, A, irf), InspAmp)


def _poly_masked(coefs, n, x):
    result = 0.0
    fpower = 1.0
    for i in range(coefs.shape[0]):
        result = jnp.where(i < n, result + (coefs[i] * fpower), result)
        fpower = fpower * x
    return result


def _hm_amp_int(p, H, A):
    return _poly_masked(A["InterCoefficient"], A["nCoefficientsInter"], p["itself"]) * p["m_seven_sixths"]


def _hm_amp_rd(p, H, A):
    ff = p["itself"]
    frd, fda = H["fRING"], H["fDAMP"]
    dfr = ff - frd
    RC = A["RDCoefficient"]
    aux = _poly_masked(A["RDAuxCoefficient"], A["nCoefficientsRDAux"], ff)
    falloff = RC[3] * jnp.exp(-RC[4] * (ff - H["fAmpRDfalloff"]))
    dfd = fda * RC[2]
    lor = RC[0] * fda / (jnp.exp(RC[1] / dfd * dfr) * (dfr * dfr + dfd * dfd))
    amp = jnp.where(
        (A["nCoefficientsRDAux"] > 0) & (ff < A["fRDAux"]),
        aux,
        jnp.where((H["fAmpRDfalloff"] > 0) & (ff >= H["fAmpRDfalloff"]), falloff, lor),
    )
    rrf = A["RDRescaleFactor"]
    return jnp.where(rrf != 0, amp / _rescale(p, A, rrf), amp)


def _hm_phase_insp(Mf, p, P):
    fr = (
        p["m_five_thirds"], p["m_four_thirds"], p["m_one"], p["m_two_thirds"], p["m_one_third"], 1.0,
        p["one_third"], p["two_thirds"], Mf, p["four_thirds"], p["five_thirds"], p["two"], p["seven_thirds"],
    )
    logMf = p["log"]
    philm = 0.0
    for i in range(13):
        philm = philm + (P["phi"][i] + P["phiL"][i] * (logMf)) * fr[i]
    return philm


def _hm_phase_int(ff, p, H, P, is32):
    invf, invf2, invf3, logfv = p["m_one"], p["m_two"], p["m_three"], p["log"]
    fda, frd = H["fDAMP"], H["fRING"]
    at = (P["cL"]) * jnp.arctan((ff - frd) / fda)
    if is32:
        return (
            P["c0"] * ff + (P["c1"]) * logfv - (P["c2"]) * invf - 1.0 / 3.0 * (P["c4"]) * invf3
            - 0.5 * P["c3"] * invf2 + at
        )
    return P["c0"] * ff + (P["c1"]) * logfv - (P["c2"]) * invf - 1.0 / 3.0 * (P["c4"]) * invf3 + at


def _hm_phase_rd(ff, p, H, P, is32):
    invf = p["m_one"]
    frd, fda = H["fRING"], H["fDAMP"]
    if not is32:
        return P["alpha0"] * ff - frd * frd * (P["alpha2"]) * invf + (P["alphaL"]) * jnp.arctan((ff - frd) / fda)
    invf3 = p["m_three"]
    v19 = (
        P["phi0_S"] + P["alpha0_S"] * ff - (P["alpha2_S"]) * invf - 1.0 / 3.0 * (P["alpha4_S"]) * invf3
        + (P["alphaL_S"]) * jnp.arctan((ff - frd) / fda)
    )
    R = P["RDCoefficient"]
    flat = P["phi0_S"] + R[7] + R[5] * ff - 0.25 * R[6] * p["m_four"]
    ans = (
        P["phi0_S"] + R[0] * ff + R[1] * p["log"] - R[2] * invf - 1 / 3.0 * R[3] * invf3
        + R[4] * jnp.arctan((ff - frd) / fda)
    )
    other = jnp.where((H["fPhaseRDflat"] > 0) & (ff >= H["fPhaseRDflat"]), flat, ans)
    return jnp.where(H["IMRPhenomXHMRingdownPhaseVersion"] == 122019, v19, other)


def _spheroidal_to_spherical(p, W, H, A, P, A22, P22):
    """SpheroidalToSpherical for the (3,2) mode."""
    Mf = p["itself"]
    fDA = W["fDAMP"]
    gammaD13 = fDA * A22["gamma1"] * A22["gamma3"]
    gammaR = A22["gamma2"] / (A22["gamma3"] * fDA)
    gammaD2 = (fDA * A22["gamma3"]) * (fDA * A22["gamma3"])
    dfr = Mf - W["fRING"]
    amp22 = jnp.exp(-dfr * gammaR) * (gammaD13) / (dfr * dfr + gammaD2)
    phi22 = 1.0 / W["eta"] * phase22_lal(Mf, p, W, P22) + H["timeshift"] * Mf + H["phaseshift"] + H["phiref22"]
    wf22R = _rc(amp22, _cexp_i(phi22))
    wf22R = jnp.where(
        H["IMRPhenomXHMRingdownAmpVersion"] != 0, _rc(H["ampNorm"] * p["m_seven_sixths"], wf22R), wf22R
    )
    amplm = _hm_amp_rd(p, H, A)
    philm = _hm_phase_rd(Mf, p, H, P, True)
    mix = H["mixingCoeffs"].astype(jnp.complex128)
    return jnp.conj(mix[2]) * wf22R + _rc(amplm, jnp.conj(mix[3])) * _cexp_i(philm)


def mode_hm(Mf, p, W, H, A, P, A22, P22, Amp0, is32):
    """IMRPhenomXHMGenerateFDOneMode loop body for one (non-zero) mode."""
    if is32:
        s2s = _spheroidal_to_spherical(p, W, H, A, P, A22, P22)
        amp_rd = jnp.abs(s2s)
        phi_rd = jnp.arctan2(jnp.imag(s2s), jnp.real(s2s))
    else:
        amp_rd = _hm_amp_rd(p, H, A)
        phi_rd = _hm_phase_rd(Mf, p, H, P, False)
    amp = jnp.where(
        Mf < A["fAmpMatchIN"],
        _hm_amp_insp(p, H, A),
        jnp.where(Mf >= A["fAmpMatchIM"], amp_rd, _hm_amp_int(p, H, A)),
    )
    amp = jnp.where(amp < 0, FALSE_ZERO, amp)

    ins = _hm_phase_insp(Mf, p, P) + P["C1INSP"] * Mf + P["CINSP"] + P["deltaphiLM"]
    rd = phi_rd + P["C1RD"] * Mf + P["CRD"] + P["deltaphiLM"]
    it = _hm_phase_int(Mf, p, H, P, is32) + P["deltaphiLM"]
    phi = jnp.where(Mf < P["fPhaseMatchIN"], ins, jnp.where(Mf >= P["fPhaseMatchIM"], rd, it))
    return _rc(Amp0 * amp, _cexp_i(phi))


# ----------------------------------------------------------------------------
# precession angles
# ----------------------------------------------------------------------------
def _gsl_hypot(x, y):
    xabs, yabs = jnp.abs(x), jnp.abs(y)
    mn, mx = jnp.minimum(xabs, yabs), jnp.maximum(xabs, yabs)
    u = mn / jnp.where(mx == 0, 1.0, mx)
    return jnp.where(mn == 0, mx, mx * jnp.sqrt(1.0 + u * u))


def gsl_elljac_sn(u, m):
    """sn of gsl_sf_elljac_e (GSL 2.8 algorithm, descending Landen/AGM)."""
    N = 16
    mu = [jnp.ones_like(m)]
    nu = [jnp.sqrt(1.0 - m)]
    n_final = jnp.zeros(jnp.shape(m), jnp.int32)
    running = jnp.ones(jnp.shape(m), bool)
    for n in range(N - 1):
        cont = running & (jnp.abs(mu[n] - nu[n]) > 4.0 * GSL_DBL_EPSILON * jnp.abs(mu[n] + nu[n]))
        mu.append(0.5 * (mu[n] + nu[n]))
        nu.append(jnp.sqrt(mu[n] * nu[n]))
        n_final = n_final + cont.astype(jnp.int32)
        running = cont
    mu = jnp.stack(mu)
    nu = jnp.stack(nu)
    mu_n = jnp.take_along_axis(mu, n_final[None], axis=0)[0]
    sin_umu = jnp.sin(u * mu_n)
    cos_umu = jnp.cos(u * mu_n)
    branch_a = jnp.abs(sin_umu) < jnp.abs(cos_umu)
    t = jnp.where(branch_a, sin_umu / cos_umu, cos_umu / sin_umu)
    c = mu_n * t
    d = jnp.ones_like(c)
    for idx in range(N - 1, 0, -1):
        act = idx <= n_final
        c_new = d * c
        r = (c * c) / mu[idx]
        d_new = (r + nu[idx - 1]) / (r + mu[idx - 1])
        c = jnp.where(act, c_new, c)
        d = jnp.where(act, d_new, d)
    sqrt1m = jnp.sqrt(1.0 - m)
    sign = lambda x: jnp.where(x >= 0, 1.0, -1.0)  # noqa: E731  GSL_SIGN
    dn_a = sqrt1m / d
    cn_a = dn_a * sign(cos_umu) / _gsl_hypot(1.0, c)
    sn_a = cn_a * c / sqrt1m
    sn_b = sign(sin_umu) / _gsl_hypot(1.0, c)
    sn = jnp.where(branch_a, sn_a, sn_b)
    sn = jnp.where(jnp.abs(m) < 2.0 * GSL_DBL_EPSILON, jnp.sin(u), sn)
    sn = jnp.where(jnp.abs(m - 1.0) < 2.0 * GSL_DBL_EPSILON, jnp.tanh(u), sn)
    sn = jnp.where(jnp.abs(m) > 1.0, 0.0, sn)
    return sn


def _jnorm(LNorm, R):
    JNorm2 = LNorm * LNorm + (2.0 * LNorm * R["c1_over_eta"]) + R["SAv2"]
    return jnp.sqrt(JNorm2)


def _roots_msa(LNorm, JNorm, R):
    JNorm2 = JNorm * JNorm
    LNorm2 = LNorm * LNorm
    S1Norm2, S2Norm2 = R["S1_norm_2"], R["S2_norm_2"]
    q, eta, delta, Seff = R["qq"], R["eta"], R["delta_qq"], R["Seff"]
    J2mL2 = JNorm2 - LNorm2
    J2mL2Sq = J2mL2 * J2mL2
    deltaSq = delta * delta
    B = (LNorm2 + S1Norm2) * q + 2.0 * LNorm * Seff - 2.0 * JNorm2 - S1Norm2 - S2Norm2 + (LNorm2 + S2Norm2) / q
    Cc = (
        J2mL2Sq - 2.0 * LNorm * Seff * J2mL2 - 2.0 * ((1.0 - q) / q) * LNorm2 * (S1Norm2 - q * S2Norm2)
        + 4.0 * eta * LNorm2 * Seff * Seff - 2.0 * delta * (S1Norm2 - S2Norm2) * Seff * LNorm
        + 2.0 * ((1.0 - q) / q) * (q * S1Norm2 - S2Norm2) * JNorm2
    )
    D = (
        ((1.0 - q) / q) * (S2Norm2 - q * S1Norm2) * J2mL2Sq
        + deltaSq * (S1Norm2 - S2Norm2) * (S1Norm2 - S2Norm2) * LNorm2 / eta
        + 2.0 * delta * LNorm * Seff * (S1Norm2 - S2Norm2) * J2mL2
    )
    S0Norm2 = R["S_0_norm_2"]
    B2 = B * B
    B3 = B2 * B
    BC = B * Cc
    p = Cc - B2 / 3
    qc = (2.0 / 27.0) * B3 - BC / 3.0 + D
    sqrtarg = jnp.sqrt(-p / 3.0)
    acosarg = 1.5 * qc / p / sqrtarg
    acosarg = jnp.where(acosarg < -1, -1.0, acosarg)
    acosarg = jnp.where(acosarg > 1, 1.0, acosarg)
    theta = jnp.arccos(acosarg) / 3.0
    cos_theta = jnp.cos(theta)
    d1, d2 = R["dotS1Ln"], R["dotS2Ln"]
    degenerate = (
        jnp.isnan(theta) | jnp.isnan(sqrtarg) | (d1 == 1) | (d2 == 1) | (d1 == -1) | (d2 == -1)
        | (S1Norm2 == 0) | (S2Norm2 == 0)
    )
    tmp1 = 2.0 * sqrtarg * jnp.cos(theta - 2.0 * LAL_TWOPI / 3.0) - B / 3.0
    tmp2 = 2.0 * sqrtarg * jnp.cos(theta - LAL_TWOPI / 3.0) - B / 3.0
    tmp3 = 2.0 * sqrtarg * cos_theta - B / 3.0
    tmp4 = jnp.fmax(jnp.fmax(tmp1, tmp2), tmp3)
    tmp5 = jnp.fmin(jnp.fmin(tmp1, tmp2), tmp3)
    tmp6 = jnp.where(
        ((tmp4 - tmp3) > 0.0) & ((tmp5 - tmp3) < 0.0),
        tmp3,
        jnp.where(((tmp4 - tmp1) > 0.0) & ((tmp5 - tmp1) < 0.0), tmp1, tmp2),
    )
    tmp4 = jnp.abs(tmp4)
    tmp6 = jnp.abs(tmp6)
    S32 = jnp.where(degenerate, 0.0, tmp5)
    Smi2 = jnp.where(degenerate, S0Norm2, tmp6)
    Spl2 = jnp.where(degenerate, S0Norm2 + 1e-9, tmp4)
    return S32, Smi2, Spl2


def _msa_corrections(v, LNorm, JNorm, R, S32, Smi2, Spl2, Spl, pflag):
    v2 = v * v
    v3 = v * v2
    v4 = v2 * v2
    v6 = v3 * v3
    JNorm2 = JNorm * JNorm
    Seff = R["Seff"]
    eta, eta3, inveta, inveta2 = R["eta"], R["eta3"], R["inveta"], R["inveta2"]
    # IMRPhenomX_Return_Constants_c_MSA (PrecVersion != 220)
    c0 = JNorm * (
        0.75 * (1.0 - Seff * v) * v2
        * (
            eta3 + 4.0 * eta3 * Seff * v
            - 2.0 * eta * (JNorm2 - Spl2 + 2.0 * (R["S1_norm_2"] - R["S2_norm_2"]) * R["delta_qq"]) * v2
            - 4.0 * eta * Seff * (JNorm2 - Spl2) * v3 + (JNorm2 - Spl2) * (JNorm2 - Spl2) * v4 * inveta
        )
    )
    c2 = JNorm * (-1.5 * eta * (Spl2 - Smi2) * (1.0 + 2.0 * Seff * v - (JNorm2 - Spl2) * v2 * inveta2) * (1.0 - Seff * v) * v4)
    c4 = JNorm * (0.75 * inveta * (Spl2 - Smi2) * (Spl2 - Smi2) * (1.0 - Seff * v) * v6)
    # IMRPhenomX_Return_Constants_d_MSA
    LNorm2 = LNorm * LNorm
    d0 = -(JNorm2 - (LNorm + Spl) * (LNorm + Spl)) * ((JNorm2 - (LNorm - Spl) * (LNorm - Spl)))
    d2 = -2.0 * (Spl2 - Smi2) * (JNorm2 + LNorm2 - Spl2)
    d4 = -(Spl2 - Smi2) * (Spl2 - Smi2)

    two_d0 = 2.0 * d0
    sd = jnp.sqrt(jnp.abs(d2 * d2 - 4.0 * d0 * d4))
    A_theta_L = 0.5 * ((JNorm / LNorm) + (LNorm / JNorm) - (Spl2 / (JNorm * LNorm)))
    B_theta_L = 0.5 * (Spl2 - Smi2) / (JNorm * LNorm)
    nc_num = 2.0 * (d0 + d2 + d4)
    nc_denom = two_d0 + d2 + sd
    nc = nc_num / nc_denom
    nd = nc_denom / two_d0
    sqrt_nc = jnp.sqrt(jnp.abs(nc))
    sqrt_nd = jnp.sqrt(jnp.abs(nd))
    psi = (-0.75 * R["g0"] * R["delta_qq"] * (1.0 + R["psi1"] * v + R["psi2"] * v2) / (v2 * v)) + R["psi0"]
    A_coeff = -1.5 * (v2 * v2 * v2) * (1.0 - v * Seff) * R["sqrt_inveta"]
    psi_dot = 0.5 * A_coeff * jnp.sqrt(Spl2 - S32)
    tan_psi = jnp.tan(psi)
    atan_psi = jnp.arctan(tan_psi)
    C1 = -0.5 * (c0 / d0 - 2.0 * (c0 + c2 + c4) / nc_num)
    C2num = c0 * (-2.0 * d0 * d4 + d2 * d2 + d2 * d4) - c2 * d0 * (d2 + 2.0 * d4) + c4 * d0 * (two_d0 + d2)
    C2den = 2.0 * d0 * sd * (d0 + d2 + d4)
    C2 = C2num / C2den
    Cphi = C1 + C2
    Dphi = C1 - C2
    # 222/223 forms of Eq. 67 (pflag 102 never reaches this function)
    cphi_222 = (
        jnp.abs(
            (c4 * d0 * ((2 * d0 + d2) + sd) - c2 * d0 * ((d2 + 2.0 * d4) - sd) - c0 * ((2 * d0 * d4) - (d2 + d4) * (d2 - sd)))
            / (C2den)
        )
        * (sqrt_nc / (nc - 1.0) * (atan_psi - jnp.arctan(sqrt_nc * tan_psi)))
        / psi_dot
    )
    dphi_222 = (
        jnp.abs(
            (-c4 * d0 * ((2 * d0 + d2) - sd) + c2 * d0 * ((d2 + 2.0 * d4) + sd) - c0 * (-(2 * d0 * d4) + (d2 + d4) * (d2 + sd)))
        )
        / (C2den)
        * (sqrt_nd / (nd - 1.0) * (atan_psi - jnp.arctan(sqrt_nd * tan_psi)))
        / psi_dot
    )
    cphi_term = jnp.where(nc == 1.0, 0.0, cphi_222)
    dphi_term = jnp.where(nd == 1.0, 0.0, dphi_222)
    x = cphi_term + dphi_term
    y = A_theta_L * x + 2.0 * B_theta_L * d0 * (cphi_term / (sd - d2) - dphi_term / (sd + d2))
    x = jnp.where(jnp.isnan(x), 0.0, x)
    y = jnp.where(jnp.isnan(y), 0.0, y)
    return x, y


def _phiz_msa(v, JNorm, R):
    invv = 1.0 / v
    invv2 = invv * invv
    eta = R["eta"]
    LNewt = eta / v
    c1 = R["c1"]
    c12 = c1 * c1
    SAv2, SAv, invSAv, invSAv2 = R["SAv2"], R["SAv"], R["invSAv"], R["invSAv2"]
    eta2, eta4 = R["eta2"], R["eta4"]
    inveta, inveta2, inveta3, inveta4 = R["inveta"], R["inveta2"], R["inveta3"], R["inveta4"]
    log1 = jnp.log(jnp.abs(c1 + JNorm * eta + eta * LNewt))
    log2 = jnp.log(jnp.abs(c1 + JNorm * SAv * v + SAv2 * v))
    phiz_0 = (JNorm * inveta4) * (0.5 * c12 - c1 * eta2 * invv / 6.0 - SAv2 * eta2 / 3.0 - eta4 * invv2 / 3.0) - (
        c1 * 0.5 * inveta
    ) * (c12 * inveta4 - SAv2 * inveta2) * log1
    phiz_1 = -0.5 * JNorm * inveta2 * (c1 + eta * LNewt) + 0.5 * inveta3 * (c12 - eta2 * SAv2) * log1
    phiz_2 = -JNorm + SAv * log2 - c1 * log1 * inveta
    phiz_3 = JNorm * v - eta * log1 + c1 * log2 * invSAv
    phiz_4 = (0.5 * JNorm * invSAv2 * v) * (c1 + v * SAv2) - (0.5 * invSAv2 * invSAv) * (c12 - eta2 * SAv2) * log2
    phiz_5 = -JNorm * v * ((0.5 * c12 * invSAv2 * invSAv2) - (c1 * v * invSAv2 / 6.0) - v * v / 3.0 - eta2 * invSAv2 / 3.0) + (
        0.5 * c1 * invSAv2 * invSAv2 * invSAv
    ) * (c12 - eta2 * SAv2) * log2
    out = (
        phiz_0 * R["Omegaz0_coeff"]
        + phiz_1 * R["Omegaz1_coeff"]
        + phiz_2 * R["Omegaz2_coeff"]
        + phiz_3 * R["Omegaz3_coeff"]
        + phiz_4 * R["Omegaz4_coeff"]
        + phiz_5 * R["Omegaz5_coeff"]
        + R["phiz_0"]
    )
    return jnp.where(jnp.isnan(out), 0.0, out)


def _zeta_msa(v, R):
    invv = 1.0 / v
    invv2 = invv * invv
    invv3 = invv * invv2
    v2 = v * v
    logv = jnp.log(v)
    out = (
        R["eta"]
        * (
            R["Omegazeta0_coeff"] * invv3
            + R["Omegazeta1_coeff"] * invv2
            + R["Omegazeta2_coeff"] * invv
            + R["Omegazeta3_coeff"] * logv
            + R["Omegazeta4_coeff"] * v
            + R["Omegazeta5_coeff"] * v2
        )
        + R["zeta_0"]
    )
    return jnp.where(jnp.isnan(out), 0.0, out)


def msa_angles(v, W, R):
    """IMRPhenomX_Return_phi_zeta_costhetaL_MSA for PrecVersion 222/223."""
    L_norm = W["eta"] / v
    J_norm = _jnorm(L_norm, R)
    v2 = v * v
    cL = R["constants_L"]
    L_norm3PN = L_norm * (1.0 + v2 * (cL[0] + v * cL[1] + v2 * (cL[2] + v * cL[3] + v2 * (cL[4]))))
    J_norm3PN = _jnorm(L_norm3PN, R)
    S32, Smi2, Spl2 = _roots_msa(L_norm, J_norm, R)
    Spl = jnp.sqrt(Spl2)
    # IMRPhenomX_Return_SNorm_MSA
    small = jnp.abs(Smi2 - Spl2) < 1.0e-5
    m = (Smi2 - Spl2) / (S32 - Spl2)
    psi = R["psi0"] - 0.75 * R["g0"] * R["delta_qq"] * (1.0 + R["psi1"] * v + R["psi2"] * v2) / (v2 * v)
    sn = jnp.where(small, 0.0, gsl_elljac_sn(psi, jnp.where(small, 0.5, m)))
    SNorm = jnp.sqrt(Spl2 + (Smi2 - Spl2) * sn * sn)
    do_msa = jnp.abs(Smi2 - Spl2) > 1.0e-5
    phiz_MSA, zeta_MSA = _msa_corrections(v, L_norm, J_norm, R, S32, Smi2, Spl2, Spl, None)
    phiz_MSA = jnp.where(do_msa, phiz_MSA, 0.0)
    zeta_MSA = jnp.where(do_msa, zeta_MSA, 0.0)
    phiz = _phiz_msa(v, J_norm, R)
    zeta = _zeta_msa(v, R)
    costh = 0.5 * (J_norm3PN * J_norm3PN + L_norm3PN * L_norm3PN - SNorm * SNorm) / (L_norm3PN * J_norm3PN)
    costh = jnp.where(costh > 1.0, 1.0, costh)
    costh = jnp.where(costh < -1.0, -1.0, costh)
    return phiz + phiz_MSA, zeta + zeta_MSA, costh


def _lpn_ansatz(v, LNorm, R):
    x = v * v
    x2 = x * x
    x3 = x * x2
    x4 = x * x3
    sqx = jnp.sqrt(x)
    return LNorm * (
        R["L0"] + R["L1"] * sqx + R["L2"] * x + R["L3"] * (x * sqx) + R["L4"] * x2 + R["L5"] * (x2 * sqx)
        + R["L6"] * x3 + R["L7"] * (x3 * sqx) + R["L8"] * x4 + R["L8L"] * x4 * jnp.log(x)
    )


def _offsets(R, mprime):
    key = {1: "_1", 2: "", 3: "_3", 4: "_4"}[mprime]
    return R["alpha_offset" + key], R["epsilon_offset" + key]


def euler_angles(Mf, W, R, mprime):
    """(alpha, epsilon, cos(beta/2), sin(beta/2)) as in IMRPhenomXPHMTwistUp."""
    a_off, e_off = _offsets(R, mprime)
    # MSA (222, 223)
    v = jnp.cbrt(LAL_PI * Mf * (2.0 / mprime))
    ax, ay, az = msa_angles(v, W, R)
    alpha_msa = ax - a_off
    eps_msa = ay - e_off
    cbh_msa = jnp.sqrt(jnp.abs(1.0 + az) / 2.0)
    sbh_msa = jnp.sqrt(jnp.abs(1.0 - az) / 2.0)
    # NNLO (101-104; reached through the 223 -> 102 fallback)
    omega = LAL_PI * Mf * 2.0 / mprime
    logomega = jnp.log(omega)
    omega_cbrt = jnp.cbrt(omega)
    omega_cbrt2 = omega_cbrt * omega_cbrt
    alpha_nnlo = (
        R["alpha1"] / omega + R["alpha2"] / omega_cbrt2 + R["alpha3"] / omega_cbrt + R["alpha4L"] * logomega
        + R["alpha5"] * omega_cbrt - a_off
    )
    eps_nnlo = (
        R["epsilon1"] / omega + R["epsilon2"] / omega_cbrt2 + R["epsilon3"] / omega_cbrt
        + R["epsilon4L"] * logomega + R["epsilon5"] * omega_cbrt - e_off
    )
    L = _lpn_ansatz(omega_cbrt, W["eta"] / omega_cbrt, R)
    s = R["Sperp"] / (L + R["SL"])
    s2 = s * s
    cos_beta = jnp.copysign(1.0, L + R["SL"]) / jnp.sqrt(1.0 + s2)
    cbh_nnlo = jnp.sqrt(jnp.abs(1.0 + cos_beta) / 2.0)
    sbh_nnlo = jnp.sqrt(jnp.abs(1.0 - cos_beta) / 2.0)
    is_msa = R["IMRPhenomXPrecVersion"] >= 200
    sel = lambda a, b: jnp.where(is_msa, a, b)  # noqa: E731
    return sel(alpha_msa, alpha_nnlo), sel(eps_msa, eps_nnlo), sel(cbh_msa, cbh_nnlo), sel(sbh_msa, sbh_nnlo)


# ----------------------------------------------------------------------------
# twist-up
# ----------------------------------------------------------------------------
def _wigner(l, mprime, c, s, R):
    """Wigner-d rows (d^l_{m,mprime}, d^l_{m,-mprime}) for m = -l..l, as in TwistUp."""
    cb = [None, c]
    sb = [None, s]
    for k in range(2, 9):
        cb.append(c * cb[-1])
        sb.append(s * sb[-1])
    C, S = cb, sb
    sq = lambda n: R["sqrt" + n]  # noqa: E731
    if (l, mprime) == (2, 2):
        d = [S[4], 2.0 * C[1] * S[3], sq("6") * S[2] * C[2], 2.0 * C[3] * S[1], C[4]]
        dm = [d[4], -d[3], d[2], -d[1], d[0]]
    elif (l, mprime) == (2, 1):
        d = [
            2.0 * C[1] * S[3], 3.0 * C[2] * S[2] - S[4], sq("6") * (C[3] * S[1] - C[1] * S[3]),
            C[2] * (C[2] - 3.0 * S[2]), -2.0 * C[3] * S[1],
        ]
        dm = [-d[4], d[3], -d[2], d[1], -d[0]]
    elif (l, mprime) == (3, 3):
        d = [
            S[6], sq("6") * C[1] * S[5], sq("15") * C[2] * S[4], 2.0 * sq("5") * C[3] * S[3],
            sq("15") * C[4] * S[2], sq("6") * C[5] * S[1], C[6],
        ]
        dm = [d[6], -d[5], d[4], -d[3], d[2], -d[1], d[0]]
    elif (l, mprime) == (3, 2):
        d = [
            sq("6") * C[1] * S[5], S[4] * (5.0 * C[2] - S[2]), sq("10") * S[3] * (2.0 * C[3] - C[1] * S[2]),
            sq("30") * C[2] * (C[2] - S[2]) * S[2], sq("10") * C[3] * (C[2] * S[1] - 2.0 * S[3]),
            C[4] * (C[2] - 5.0 * S[2]), -1.0 * sq("6") * C[5] * S[1],
        ]
        dm = [-d[6], d[5], -d[4], d[3], -d[2], d[1], -d[0]]
    elif (l, mprime) == (4, 4):
        d = [
            S[8], 2.0 * sq("2") * C[1] * S[7], 2.0 * sq("7") * C[2] * S[6], 2.0 * sq("14") * C[3] * S[5],
            sq("70") * C[4] * S[4], 2.0 * sq("14") * C[5] * S[3], 2.0 * sq("7") * C[6] * S[2],
            2.0 * sq("2") * C[7] * S[1], C[8],
        ]
        dm = [d[8], -d[7], d[6], -d[5], d[4], -d[3], d[2], -d[1], d[0]]
    else:
        raise ValueError((l, mprime))
    return d, dm


_YNAMES = {
    2: ("Y2m2", "Y2m1", "Y20", "Y21", "Y22"),
    3: ("Y3m3", "Y3m2", "Y3m1", "Y30", "Y31", "Y32", "Y33"),
    4: ("Y4m4", "Y4m3", "Y4m2", "Y4m1", "Y40", "Y41", "Y42", "Y43", "Y44"),
}
# hp_sum += A_m + sgn_p * Astar_m ; hc_sum += I (A_m + sgn_c * Astar_m)
_SIGNS = {(2, 2): (+1, -1), (2, 1): (+1, -1), (3, 3): (-1, +1), (3, 2): (-1, +1), (4, 4): (+1, -1)}


def twist(Mf, hlm, W, R, l, mprime, angles):
    """IMRPhenomXPHMTwistUp for one (l, mprime) mode: returns (hplus, hcross)."""
    alpha, epsilon, cBetah, sBetah = angles
    cexp_i_alpha = _cexp_i(alpha)
    d, dm = _wigner(l, mprime, cBetah, sBetah, R)
    # LAL: cexp_2i = e*e, cexp_3i = e*e2, cexp_4i = e*e3; cexp_mi = 1/e, cexp_m2i = mi*mi, cexp_m3i = mi*m2i, ...
    e1 = cexp_i_alpha
    pos = [e1]
    for _ in range(1, l):
        pos.append(e1 * pos[-1])
    mi = 1.0 / e1
    neg = [mi]
    for _ in range(1, l):
        neg.append(mi * neg[-1])
    ea = neg[::-1] + [jnp.ones_like(e1)] + pos  # index m + l
    Y = [R[n] for n in _YNAMES[l]]
    sp, sc = _SIGNS[(l, mprime)]
    psym = R["PolarizationSymmetry"] if (l, mprime) == (2, 2) else 1.0
    hp_sum = 0.0 + 0.0j
    hc_sum = 0.0 + 0.0j
    for m in range(-l, l + 1):
        A = ea[-m + l] * dm[m + l] * Y[m + l]
        Astar = ea[m + l] * d[m + l] * jnp.conj(Y[m + l])
        if (l, mprime) == (2, 2):
            hp_sum = hp_sum + (A + psym * Astar)
            hc_sum = hc_sum + 1j * (A - psym * Astar)
        elif sp > 0:
            hp_sum = hp_sum + (A + Astar)
            hc_sum = hc_sum + 1j * (A - Astar)
        else:
            hp_sum = hp_sum + (A - Astar)
            hc_sum = hc_sum + 1j * (A + Astar)
    eps_phase = _cexp_i(-1.0 * mprime * epsilon) * hlm / 2.0
    return eps_phase * hp_sum, eps_phase * hc_sum


# ----------------------------------------------------------------------------
# full polarizations for one sample
# ----------------------------------------------------------------------------
def _sub(C, kind, j=None):
    pre = kind + "."
    out = {k[len(pre):]: v for k, v in C.items() if k.startswith(pre)}
    if j is not None:
        out = {k: v[j] for k, v in out.items()}
    return out


def xphm_polarizations(C, freqs, modes=((2, 1), (2, 2), (3, 2), (3, 3), (4, 4))):
    """hp, hc of XLALSimIMRPhenomXPHM on the uniform grid freqs = k * deltaF (k = 0..N-1).

    C: per-sample setup fields (scalars / small arrays), as produced by
    lalsetup.XPHMSetup.fields for one sample plus 'extras'.
    """
    W = _sub(C, "wf")
    R = _sub(C, "prec")
    A22 = _sub(C, "amp22")
    P22 = _sub(C, "phase22")
    ex = C["extras"]
    N = freqs.shape[0]
    k = jnp.arange(N)
    Mf = W["M_sec"] * freqs
    inside = (k >= ex[4]) & (k < ex[5]) & (Mf <= (W["f_max_prime"] * W["M_sec"]))
    Mf_safe = jnp.where(inside, Mf, 0.01)  # masked bins: any valid point, zeroed below
    p = powers(Mf_safe)

    ang = {mp: euler_angles(Mf_safe, W, R, mp) for mp in (1, 2, 3, 4)}

    h22 = mode_22(Mf_safe, p, W, A22, P22, ex[1], ex[2], ex[3])
    hp, hc = twist(Mf_safe, h22, W, R, 2, 2, ang[2])
    contribs = {(2, 2): (hp, hc)}
    for j, (l, m) in enumerate(HM_MODES):
        H = _sub(C, "hmwf", j)
        A = _sub(C, "hmamp", j)
        P = _sub(C, "hmphase", j)
        A22m = _sub(C, "hmamp22", j)
        P22m = _sub(C, "hmphase22", j)
        hlm = mode_hm(Mf_safe, p, W, H, A, P, A22m, P22m, ex[10 + j], is32=(l, m) == (3, 2))
        hpl, hcl = twist(Mf_safe, hlm, W, R, l, m, ang[m])
        active = ex[6 + j] > 0
        contribs[(l, m)] = (jnp.where(active, hpl, 0.0), jnp.where(active, hcl, 0.0))

    hp_tot = jnp.zeros(N, jnp.complex128)
    hc_tot = jnp.zeros(N, jnp.complex128)
    for lm in modes:
        hp_tot = hp_tot + jnp.where(inside, contribs[lm][0], 0.0)
        hc_tot = hc_tot + jnp.where(inside, contribs[lm][1], 0.0)

    zeta = R["zeta_polarization"]
    cosPolFac = jnp.cos(2.0 * zeta)
    sinPolFac = jnp.sin(2.0 * zeta)
    rot = jnp.abs(zeta) > 0.0
    hp_r = _rc(cosPolFac, hp_tot) + _rc(sinPolFac, hc_tot)
    hc_r = _rc(cosPolFac, hc_tot) - _rc(sinPolFac, hp_tot)
    hp_out = jnp.where(rot & (k >= ex[4]), hp_r, hp_tot)
    hc_out = jnp.where(rot & (k >= ex[4]), hc_r, hc_tot)
    return hp_out, hc_out

/*
 * Bit-exact IMRPhenomXPHM setup through the installed LALSimulation binary.
 *
 * Calls LAL's own exported setup functions in the order XLALSimIMRPhenomXPHM
 * (uniform grid, no multibanding) uses them and returns the resulting structs as
 * raw bytes. Python reads named fields at offsets taken from the generated
 * table in fields_table.h (offsetof on the LAL internal headers of the same
 * release). The per-frequency evaluation then runs in JAX.
 *
 * Compiled by build.py against the internal headers of the exact lalsuite
 * release that is installed, linked to the wheel's liblalsimulation/liblal.
 * LALSuite is GPL-2.0-or-later; this file only calls into it.
 */
#include <stddef.h>
#include <string.h>
#include <complex.h>
#include <math.h>

#include <lal/LALStdlib.h>
#include <lal/LALDict.h>
#include <lal/LALConstants.h>
#include <lal/LALSimInspiral.h>
#include <lal/LALSimInspiralWaveformParams.h>
#include <lal/Date.h>

#include <lal/LALSimIMR.h>
#include "LALSimIMRPhenomX_internals.h"
#include "LALSimIMRPhenomXHM_internals.h"
#include "LALSimIMRPhenomXHM_structs.h"
#include "LALSimIMRPhenomX_precession.h"

/* Exported by liblalsimulation but not declared in the headers we include. */
LALDict *IMRPhenomXPHM_setup_mode_array(LALDict *lalParams);
int XLALIMRPhenomXPCheckMassesAndSpins(REAL8 *m1, REAL8 *m2, REAL8 *chi1x, REAL8 *chi1y,
                                       REAL8 *chi1z, REAL8 *chi2x, REAL8 *chi2y, REAL8 *chi2z);
void IMRPhenomXHM_Initialize_QNMs(QNMFits *qnms);
void IMRPhenomXHM_FillAmpFitsArray(IMRPhenomXHMAmpCoefficients *pAmp);
void IMRPhenomXHM_FillPhaseFitsArray(IMRPhenomXHMPhaseCoefficients *pPhase);
void GetSpheroidalCoefficients(IMRPhenomXHMPhaseCoefficients *pPhase, IMRPhenomXPhaseCoefficients *pPhase22,
                               IMRPhenomXHMWaveformStruct *pWFHM, IMRPhenomXWaveformStruct *pWF22);

#include "fields_table.h"

/* struct kinds, in the order used by xphm_sizes and the field table */
enum { K_WF = 0, K_PREC, K_AMP22, K_PHASE22, K_HMWF, K_HMAMP, K_HMPHASE, N_KINDS };

#define N_HM 4 /* (2,1), (3,2), (3,3), (4,4), in LAL's loop order */
static const int HM_ELL[N_HM] = {2, 3, 3, 4};
static const int HM_EMM[N_HM] = {1, 2, 3, 4};

/* extras layout (doubles) */
enum {
  X_STATUS = 0,    /* 0 ok, else XLAL error number */
  X_LINB,          /* 22: time shift linb */
  X_PHIFREF,       /* 22: phifRef */
  X_AMP0_22,       /* 22: pWF->amp0 * pWF->ampNorm */
  X_ISTART,        /* first non-zero frequency index (size_t)(fMin/deltaF) */
  X_ISTOP,         /* one past the last: (size_t)(f_max_prime/deltaF) + 1 */
  X_HM_ACTIVE,     /* 4 entries: 1 if the mode is generated and non-zero */
  X_HM_AMP0 = X_HM_ACTIVE + N_HM, /* 4 entries: Amp0 with (-1)^l */
  X_SWAPPED = X_HM_AMP0 + N_HM,   /* 1 if LAL swapped the bodies */
  N_EXTRAS
};

int xphm_n_extras(void) { return N_EXTRAS; }
int xphm_n_hm(void) { return N_HM; }

void xphm_sizes(size_t *out)
{
  out[K_WF] = sizeof(IMRPhenomXWaveformStruct);
  out[K_PREC] = sizeof(IMRPhenomXPrecessionStruct);
  out[K_AMP22] = sizeof(IMRPhenomXAmpCoefficients);
  out[K_PHASE22] = sizeof(IMRPhenomXPhaseCoefficients);
  out[K_HMWF] = sizeof(IMRPhenomXHMWaveformStruct);
  out[K_HMAMP] = sizeof(IMRPhenomXHMAmpCoefficients);
  out[K_HMPHASE] = sizeof(IMRPhenomXHMPhaseCoefficients);
}

int xphm_n_fields(void) { return (int)(sizeof(XPHM_FIELDS) / sizeof(XPHM_FIELDS[0])); }

/* field i: kind, byte offset, byte size */
void xphm_field(int i, int *kind, size_t *offset, size_t *size)
{
  *kind = XPHM_FIELDS[i].kind;
  *offset = XPHM_FIELDS[i].offset;
  *size = XPHM_FIELDS[i].size;
}

static void set_lal_flags(LALDict *d, int prec_version)
{
  XLALSimInspiralWaveformParamsInsertPhenomXPrecVersion(d, prec_version);
  XLALSimInspiralWaveformParamsInsertPhenomXHMThresholdMband(d, 0.0);
  XLALSimInspiralWaveformParamsInsertPhenomXPHMThresholdMband(d, 0.0);
}

/*
 * in: m1_SI, m2_SI, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z, distance [m],
 *     inclination, phiRef, f_min, f_max, deltaF, fRef_In
 * Buffers: wf, prec, amp22, phase22 for the 22 mode; per HM mode (N_HM each,
 * contiguous) hmwf, hmamp, hmphase, plus the mode-local 22 coefficient structs
 * hmamp22 and hmphase22 that SpheroidalToSpherical reads for the (3,2) mode.
 */
int xphm_setup(const double *in, int prec_version, char *wf, char *prec, char *amp22, char *phase22,
               char *hmwf, char *hmamp, char *hmphase, char *hmamp22, char *hmphase22, double *extras)
{
  size_t sz[N_KINDS];
  xphm_sizes(sz);
  memset(extras, 0, N_EXTRAS * sizeof(double));

  REAL8 m1_SI = in[0], m2_SI = in[1];
  REAL8 chi1x = in[2], chi1y = in[3], chi1z = in[4];
  REAL8 chi2x = in[5], chi2y = in[6], chi2z = in[7];
  REAL8 distance = in[8], inclination = in[9], phiRef = in[10];
  REAL8 f_min = in[11], f_max = in[12], deltaF = in[13], fRef_In = in[14];

  XLALClearErrno();
  int status;

  /* --- XLALSimIMRPhenomXPHM --- */
  const REAL8 m1_SI_init = m1_SI, m2_SI_init = m2_SI;
  const REAL8 chi1z_init = chi1z, chi2z_init = chi2z;
  status = XLALIMRPhenomXPCheckMassesAndSpins(&m1_SI, &m2_SI, &chi1x, &chi1y, &chi1z, &chi2x, &chi2y, &chi2z);
  if (status != XLAL_SUCCESS) goto fail;
  extras[X_SWAPPED] = (m1_SI != m1_SI_init) ? 1.0 : 0.0;

  REAL8 fRef = (fRef_In == 0.0) ? f_min : fRef_In;

  LALDict *lalParams_aux = XLALCreateDict();
  set_lal_flags(lalParams_aux, prec_version);

  IMRPhenomX_Initialize_Powers(&powers_of_lalpi, LAL_PI);

  IMRPhenomXWaveformStruct *pWF = (IMRPhenomXWaveformStruct *)wf;
  memset(pWF, 0, sz[K_WF]);
  status = IMRPhenomXSetWaveformVariables(pWF, m1_SI_init, m2_SI_init, chi1z_init, chi2z_init, deltaF, fRef,
                                          phiRef, f_min, f_max, distance, inclination, lalParams_aux, 0);
  if (status != XLAL_SUCCESS) { XLALDestroyDict(lalParams_aux); goto fail; }

  lalParams_aux = IMRPhenomXPHM_setup_mode_array(lalParams_aux);

  IMRPhenomXPrecessionStruct *pPrec = (IMRPhenomXPrecessionStruct *)prec;
  memset(pPrec, 0, sz[K_PREC]);
  status = IMRPhenomXGetAndSetPrecessionVariables(pWF, pPrec, m1_SI, m2_SI, chi1x, chi1y, chi1z, chi2x, chi2y,
                                                  chi2z, lalParams_aux, 0);
  if (status != XLAL_SUCCESS) { XLALDestroyDict(lalParams_aux); goto fail; }

  /* --- IMRPhenomXPHM_hplushcross --- */
  if (pWF->f_max_prime <= pWF->fMin) { XLALDestroyDict(lalParams_aux); status = XLAL_EDOM; goto fail; }
  IMRPhenomX_Initialize_Powers(&powers_of_lalpiHM, LAL_PI);

  /* SetupWFArrays for a uniform grid */
  extras[X_ISTART] = (double)(size_t)(pWF->fMin / pWF->deltaF);
  extras[X_ISTOP] = (double)((size_t)(pWF->f_max_prime / pWF->deltaF) + 1);

  /* --- (2,2): IMRPhenomXASGenerateFD --- */
  IMRPhenomX_Initialize_Powers(&powers_of_lalpi, LAL_PI);
  IMRPhenomXAmpCoefficients *pAmp22 = (IMRPhenomXAmpCoefficients *)amp22;
  IMRPhenomXPhaseCoefficients *pPhase22 = (IMRPhenomXPhaseCoefficients *)phase22;
  memset(pAmp22, 0, sz[K_AMP22]);
  memset(pPhase22, 0, sz[K_PHASE22]);
  status = IMRPhenomXGetAmplitudeCoefficients(pWF, pAmp22);
  if (status != XLAL_SUCCESS) { XLALDestroyDict(lalParams_aux); goto fail; }
  status = IMRPhenomXGetPhaseCoefficients(pWF, pPhase22);
  if (status != XLAL_SUCCESS) { XLALDestroyDict(lalParams_aux); goto fail; }
  IMRPhenomX_UsefulPowers powers_of_MfRef;
  IMRPhenomX_Initialize_Powers(&powers_of_MfRef, pWF->MfRef);
  REAL8 lina = 0;
  IMRPhenomX_Phase_22_ConnectionCoefficients(pWF, pPhase22);
  double linb = IMRPhenomX_TimeShift_22(pPhase22, pWF);
  double phiTfRef = 0.;
  REAL8 inveta = (1.0 / pWF->eta);
  double phifRef = -(inveta * IMRPhenomX_Phase_22(pWF->MfRef, &powers_of_MfRef, pPhase22, pWF) + phiTfRef +
                     linb * pWF->MfRef + lina) + 2.0 * pWF->phi0 + LAL_PI_4;
  pWF->phifRef = phifRef;
  extras[X_LINB] = linb;
  extras[X_PHIFREF] = phifRef;
  extras[X_AMP0_22] = pWF->amp0 * pWF->ampNorm;

  /* --- higher modes: IMRPhenomXHMGenerateFDOneMode --- */
  for (int j = 0; j < N_HM; j++) {
    int ell = HM_ELL[j], emm = HM_EMM[j];
    char *bwf = hmwf + j * sz[K_HMWF];
    char *bamp = hmamp + j * sz[K_HMAMP];
    char *bphase = hmphase + j * sz[K_HMPHASE];
    char *bamp22 = hmamp22 + j * sz[K_AMP22];
    char *bphase22 = hmphase22 + j * sz[K_PHASE22];
    memset(bwf, 0, sz[K_HMWF]);
    memset(bamp, 0, sz[K_HMAMP]);
    memset(bphase, 0, sz[K_HMPHASE]);
    memset(bamp22, 0, sz[K_AMP22]);
    memset(bphase22, 0, sz[K_PHASE22]);

    if (XLALSimInspiralModeArrayIsModeActive(XLALSimInspiralWaveformParamsLookupModeArray(lalParams_aux), ell,
                                             emm) != 1)
      continue;
    /* IMRPhenomXPHM_hplushcross skips odd modes of equal-mass, equal-spin binaries */
    if ((pWF->q == 1) && (pWF->chi1L == pWF->chi2L) && (emm % 2 != 0)) continue;

    QNMFits qnms;
    IMRPhenomXHM_Initialize_QNMs(&qnms);
    IMRPhenomXHMWaveformStruct *pWFHM = (IMRPhenomXHMWaveformStruct *)bwf;
    IMRPhenomXHM_SetHMWaveformVariables(ell, emm, pWFHM, pWF, &qnms, lalParams_aux);
    if (pWFHM->Ampzero != 0) continue;

    IMRPhenomXAmpCoefficients *pAmp22m = (IMRPhenomXAmpCoefficients *)bamp22;
    IMRPhenomXPhaseCoefficients *pPhase22m = (IMRPhenomXPhaseCoefficients *)bphase22;
    IMRPhenomXGetPhaseCoefficients(pWF, pPhase22m);
    IMRPhenomXHMAmpCoefficients *pAmp = (IMRPhenomXHMAmpCoefficients *)bamp;
    IMRPhenomXHMPhaseCoefficients *pPhase = (IMRPhenomXHMPhaseCoefficients *)bphase;
    IMRPhenomXHM_FillAmpFitsArray(pAmp);
    IMRPhenomXHM_FillPhaseFitsArray(pPhase);
    if (pWFHM->MixingOn == 1) {
      GetSpheroidalCoefficients(pPhase, pPhase22m, pWFHM, pWF);
      IMRPhenomXGetAmplitudeCoefficients(pWF, pAmp22m);
    }
    IMRPhenomXHM_GetAmplitudeCoefficients(pAmp, pPhase, pAmp22m, pPhase22m, pWFHM, pWF);
    IMRPhenomXHM_GetPhaseCoefficients(pAmp, pPhase, pAmp22m, pPhase22m, pWFHM, pWF, lalParams_aux);
    if (XLALGetBaseErrno() != 0) { XLALDestroyDict(lalParams_aux); status = XLALGetBaseErrno(); goto fail; }

    REAL8 Amp0 = pWF->amp0;
    if (ell % 2 != 0) Amp0 = -Amp0;
    extras[X_HM_ACTIVE + j] = 1.0;
    extras[X_HM_AMP0 + j] = Amp0;
  }

  XLALDestroyDict(lalParams_aux);
  if (XLALGetBaseErrno() != 0) { status = XLALGetBaseErrno(); goto fail; }
  extras[X_STATUS] = 0.0;
  return 0;

fail:
  extras[X_STATUS] = (double)(status ? status : XLAL_EFUNC);
  XLALClearErrno();
  return 1;
}

/* ------------- SimInspiralFD conditioning (generate_conditioned_fd_waveform_from_fd) ------------- */
/*
 * in:  m1_SI, m2_SI, s1z, s2z, f_min, f_max, deltaF, f_ref
 * out: fstart (passed to the XPHM generator as f_min), f_min (after the ISCO cap),
 *      k0, k1 (taper bins), tshift, epoch seconds, epoch nanoseconds (of the returned
 *      series: -1/deltaF from SetupWFArrays plus tshift), f_ref
 */
void xphm_condition(const double *in, double *out)
{
  const double extra_time_fraction = 0.1;
  double m1 = in[0], m2 = in[1], s1z = in[2], s2z = in[3];
  double f_min = in[4], f_max = in[5], deltaF = in[6], f_ref = in[7];
  double f_nyquist, deltaT, fisco, tchirp, tmerge, s, fstart, tshift;
  size_t n, k0, k1;
  int chirplen_exp;

  if (f_ref == 0.0) f_ref = f_min;
  f_nyquist = f_max;
  if (deltaF != 0) {
    n = round(f_max / deltaF);
    if ((n & (n - 1))) {
      frexp(n, &chirplen_exp);
      f_nyquist = ldexp(1.0, chirplen_exp) * deltaF;
    }
  }
  deltaT = 0.5 / f_nyquist;
  fisco = 1.0 / (pow(9.0, 1.5) * LAL_PI * (m1 + m2) * LAL_MTSUN_SI / LAL_MSUN_SI);
  if (f_min > fisco) f_min = fisco;
  tchirp = XLALSimInspiralChirpTimeBound(f_min, m1, m2, s1z, s2z);
  s = XLALSimInspiralFinalBlackHoleSpinBound(s1z, s2z);
  tmerge = XLALSimInspiralMergeTimeBound(m1, m2) + XLALSimInspiralRingdownTimeBound(m1 + m2, s);
  fstart = XLALSimInspiralChirpStartFrequencyBound((1.0 + extra_time_fraction) * tchirp, m1, m2);
  k0 = round(fstart / deltaF);
  k1 = round(f_min / deltaF);
  tshift = round(tmerge / deltaT) * deltaT;
  LIGOTimeGPS ep = {0, 0};
  XLALGPSAdd(&ep, -1. / deltaF);
  XLALGPSAdd(&ep, tshift);
  out[0] = fstart;
  out[1] = f_min;
  out[2] = (double)k0;
  out[3] = (double)k1;
  out[4] = tshift;
  out[5] = (double)ep.gpsSeconds;
  out[6] = (double)ep.gpsNanoSeconds;
  out[7] = f_ref;
}

/* ---------------- reference evaluations (tests / debugging) ---------------- */

/* MSA Euler angles (alpha, epsilon, cos beta) before offsets, at velocities v */
void xphm_ref_msa(char *wf, char *prec, const double *v, int n, double *out)
{
  IMRPhenomXWaveformStruct *pWF = (IMRPhenomXWaveformStruct *)wf;
  IMRPhenomXPrecessionStruct *pPrec = (IMRPhenomXPrecessionStruct *)prec;
  for (int i = 0; i < n; i++) {
    vector a = IMRPhenomX_Return_phi_zeta_costhetaL_MSA(v[i], pWF, pPrec);
    out[3 * i] = a.x;
    out[3 * i + 1] = a.y;
    out[3 * i + 2] = a.z;
  }
}

/* 22 amplitude/phase exactly as the XAS loop: amp without Amp0 and f^-7/6, phi with 1/eta, linb, phifRef */
void xphm_ref_22(char *wf, char *amp22, char *phase22, double linb, double phifRef, const double *Mf, int n,
                 double *amp, double *phi)
{
  IMRPhenomXWaveformStruct *pWF = (IMRPhenomXWaveformStruct *)wf;
  IMRPhenomXAmpCoefficients *pAmp22 = (IMRPhenomXAmpCoefficients *)amp22;
  IMRPhenomXPhaseCoefficients *pPhase22 = (IMRPhenomXPhaseCoefficients *)phase22;
  IMRPhenomX_Initialize_Powers(&powers_of_lalpi, LAL_PI);
  for (int i = 0; i < n; i++) {
    IMRPhenomX_UsefulPowers p;
    IMRPhenomX_Initialize_Powers(&p, Mf[i]);
    amp[i] = IMRPhenomX_Amplitude_22(Mf[i], &p, pAmp22, pWF);
    phi[i] = (1.0 / pWF->eta) * IMRPhenomX_Phase_22(Mf[i], &p, pPhase22, pWF) + linb * Mf[i] + phifRef;
  }
}

/* one HM mode: amplitude (NR units) and phase as IMRPhenomXHMGenerateFDOneMode */
void xphm_ref_hm(char *wf, char *hmwf, char *hmamp, char *hmphase, char *hmamp22, char *hmphase22,
                 const double *Mf, int n, double *amp, double *phi)
{
  IMRPhenomXWaveformStruct *pWF = (IMRPhenomXWaveformStruct *)wf;
  IMRPhenomXHMWaveformStruct *pWFHM = (IMRPhenomXHMWaveformStruct *)hmwf;
  IMRPhenomXHMAmpCoefficients *pAmp = (IMRPhenomXHMAmpCoefficients *)hmamp;
  IMRPhenomXHMPhaseCoefficients *pPhase = (IMRPhenomXHMPhaseCoefficients *)hmphase;
  IMRPhenomXAmpCoefficients *pAmp22 = (IMRPhenomXAmpCoefficients *)hmamp22;
  IMRPhenomXPhaseCoefficients *pPhase22 = (IMRPhenomXPhaseCoefficients *)hmphase22;
  IMRPhenomX_Initialize_Powers(&powers_of_lalpi, LAL_PI);
  IMRPhenomX_Initialize_Powers(&powers_of_lalpiHM, LAL_PI);
  for (int i = 0; i < n; i++) {
    IMRPhenomX_UsefulPowers p;
    IMRPhenomX_Initialize_Powers(&p, Mf[i]);
    if (pWFHM->MixingOn == 1) {
      amp[i] = IMRPhenomXHM_Amplitude_ModeMixing(&p, pAmp, pPhase, pWFHM, pAmp22, pPhase22, pWF);
      phi[i] = IMRPhenomXHM_Phase_ModeMixing(&p, pAmp, pPhase, pWFHM, pAmp22, pPhase22, pWF);
    } else {
      amp[i] = IMRPhenomXHM_Amplitude_noModeMixing(&p, pAmp, pWFHM);
      phi[i] = IMRPhenomXHM_Phase_noModeMixing(&p, pPhase, pWFHM, pWF);
    }
  }
}

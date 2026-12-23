/*----------------------------------------------------------------------
  PuReMD - Purdue ReaxFF Molecular Dynamics Program

  Smooth (energy conserving) ReaxFF variants, control keyword reaxff_smooth:

    0  canonical ReaxFF, as published and as implemented in PuReMD and LAMMPS (default)
    1  tapered ReaxFF of Furman and Wales, J. Phys. Chem. Lett. 10, 7215 (2019):
       a seventh order switch (zero first to third derivatives at both ends) multiplies
       the uncorrected bond orders (from the bond order cutoff c to 4 c), the valence
       angle, penalty and coalition terms and the torsion and conjugation terms (bond
       orders from thb_cut to 4 thb_cut), and the hydrogen bond term (X-H bond order
       from 0.01 to 0.04, H...Z distance from 0.9 hbond_cut to hbond_cut); the hard
       coded thresholds (bond order products in angles and torsions, 1e-10 clipping of
       corrected bond orders) are removed.  The printed polarization energy includes the
       factor C_ELE / (EV_to_KCALpMOL * KCALpMOL_to_EV), which makes the printed total
       the quantity that the dynamics conserve (the charges minimize an energy whose
       Coulomb constant is 14.40 * 23.02 = 331.488, the forces use C_ELE = 332.0638).
       Two force terms are made the exact gradient of the energy: the over/under
       coordination term uses the derivative of the lone pair correction that its
       energy uses (zero for atoms heavier than 21 amu, whose correction is constant;
       canonical ReaxFF uses dDelta_lp of the neighbor), and a sigma bond order
       clipped at zero gives no sigma bond force.
    2  as 1, plus the functions of Furman and Wales, J. Chem. Phys. 153, 021102 (2020):
       smooth lone pair count, fifth order SBO2 switch and torsion with the cubed
       product of the bending sines.  The formulas follow Fig. 1 of the paper and
       Furman's Fortran code (github.com/df398/flocky, iLP = 6, iSBO2 = 1): the printed
       Eqs. 1b, 3a, 3b and 5c contain misprints.  Lone pair parameters are those of
       Fig. 1 (lambda 0.8, switches -2.3..-1.5 and 1.5..2.3; the Fortran uses 0.95,
       -2.2..-2.0 and 2.0..2.2); the SBO2 switch runs from 0 to 2 as in the Fortran
       (the limits -0.2 and 2.2 under Fig. 1 would leave jumps of 0.01 at 0 and 2).
       These functions change the potential of force fields fitted to canonical
       ReaxFF: the smooth lone pair count steps at even Delta_e, so a divalent O
       (Delta_e near -4) has 1.5 lone pairs instead of 2, and with the SBO2 switch the
       O-N-O equilibrium angle of a nitrate N moves from about 121 to 155-159 degrees
       (ffield.petn). Against option 1: PETN crystal of data/benchmarks (version
       3.8.5, ffield.budzien) angle energy +514,000 kcal/mol, potential +4.1 kcal/mol per atom; silica
       +0.24, bilayer -0.13, water -0.006 kcal/mol per atom.  Use
       option 2 only with a force field fitted with these functions and a start state
       equilibrated with option 2; with other force fields use option 1.

  This program is free software; you can redistribute it and/or
  modify it under the terms of the GNU General Public License as
  published by the Free Software Foundation; either version 2 of
  the License, or (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
  See the GNU General Public License for more details:
  <http://www.gnu.org/licenses/>.
  ----------------------------------------------------------------------*/

#ifndef __SMOOTH_H_
#define __SMOOTH_H_

#include "reax_types.h"


/* values of the control keyword reaxff_smooth */
#define REAXFF_SMOOTH_NONE (0)
#define REAXFF_SMOOTH_TAPER (1)
#define REAXFF_SMOOTH_TAPER_2020 (2)

/* bond order tapers run from the cutoff c to SMOOTH_BO_RANGE * c (2019 paper) */
#define SMOOTH_BO_RANGE (4.0)
/* distance taper of the hydrogen bond runs from SMOOTH_R_START * hbond_cut to hbond_cut */
#define SMOOTH_R_START (0.9)
/* lone pair count (2020 paper, Eq. 3 and Fig. 1): Fourier parameter lambda and
 * switching limits in Delta_e (electrons) */
#define SMOOTH_LP_LAMBDA (0.8)
#define SMOOTH_LP_L1 (-2.3)
#define SMOOTH_LP_L2 (-1.5)
#define SMOOTH_LP_R1 (1.5)
#define SMOOTH_LP_R2 (2.3)

/* printed at startup for reaxff_smooth 2 (MASTER_NODE) */
#define SMOOTH_2020_WARNING "[WARNING] reaxff_smooth = 2 uses the lone pair, SBO2 and torsion functions of Furman and Wales (2020), which change the potential of force fields fitted to canonical ReaxFF (PETN: +4 kcal/mol per atom). Use it with a force field fitted with these functions and a start state equilibrated with reaxff_smooth 2; with other force fields use reaxff_smooth 1\n"


/* Increasing seventh order switch: 0 for x <= xmin, 1 for x >= xmax,
 * 35 t^4 - 84 t^5 + 70 t^6 - 20 t^7 with t = (x - xmin) / (xmax - xmin) in between,
 * with zero first, second and third derivatives at both ends.
 * Returns the switch, its derivative with respect to x in dS. */
static inline GPU_HOST_DEVICE real Smooth_Switch7( real x, real xmin, real xmax,
        real * const dS )
{
    real t, t3, u;

    if ( x <= xmin )
    {
        *dS = 0.0;
        return 0.0;
    }
    else if ( x >= xmax )
    {
        *dS = 0.0;
        return 1.0;
    }

    t = (x - xmin) / (xmax - xmin);
    u = 1.0 - t;
    t3 = t * t * t;
    *dS = 140.0 * t3 * (u * u * u) / (xmax - xmin);

    return t3 * t * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)));
}


/* Bond order taper of the 2019 paper, from cut to SMOOTH_BO_RANGE * cut */
static inline GPU_HOST_DEVICE real Smooth_BO_Taper( real bo, real cut, real * const dS )
{
    return Smooth_Switch7( bo, cut, SMOOTH_BO_RANGE * cut, dS );
}


/* Distance taper of the 2019 paper: 1 below SMOOTH_R_START * rcut, 0 at rcut */
static inline GPU_HOST_DEVICE real Smooth_R_Taper( real r, real rcut, real * const dS )
{
    real S;

    S = Smooth_Switch7( r, SMOOTH_R_START * rcut, rcut, dS );
    *dS = -(*dS);

    return 1.0 - S;
}


/* Number of lone pairs as a smooth function of Delta_e (2020 paper, Eq. 3).
 * The canonical count is -int(Delta_e / 2) plus a Gaussian that joins the steps
 * on the negative side only.  The smooth count is the Fourier smoothed staircase
 *   n = -x/2 -+ 1/2 - atan(lambda sin(pi x) / (1 - lambda cos(pi x))) / pi,
 * (- for x < 0, + for x > 0) whose steps are centered at the even integers, switched
 * to zero between SMOOTH_LP_L1 and SMOOTH_LP_L2 and between SMOOTH_LP_R1 and SMOOTH_LP_R2,
 * and zero in between.  This follows Furman's Fortran (iLP = 6) with the parameters
 * of Fig. 1 of the paper.
 * Returns the count, d count / d Delta_e in dn. */
static inline GPU_HOST_DEVICE real Smooth_Lone_Pairs( real x, real * const dn )
{
    real s, c, den, A, dA, n, dndx, T, dT;
    const real lambda = SMOOTH_LP_LAMBDA;

    if ( x >= SMOOTH_LP_L2 && x < SMOOTH_LP_R1 )
    {
        *dn = 0.0;
        return 0.0;
    }

    s = SIN( PI * x );
    c = COS( PI * x );
    den = 1.0 - lambda * c;
    A = ATAN2( lambda * s, den ) / PI;
    dA = (lambda * c - lambda * lambda) / (1.0 - 2.0 * lambda * c + lambda * lambda);

    if ( x < 0.0 )
    {
        n = -0.5 * x - 0.5 - A;
        dndx = -0.5 - dA;

        if ( x >= SMOOTH_LP_L1 )
        {
            T = 1.0 - Smooth_Switch7( x, SMOOTH_LP_L1, SMOOTH_LP_L2, &dT );
            dT = -dT;
            dndx = dndx * T + n * dT;
            n *= T;
        }
    }
    else
    {
        n = -0.5 * x + 0.5 - A;
        dndx = -0.5 - dA;

        if ( x <= SMOOTH_LP_R2 )
        {
            T = Smooth_Switch7( x, SMOOTH_LP_R1, SMOOTH_LP_R2, &dT );
            dndx = dndx * T + n * dT;
            n *= T;
        }
    }

    *dn = dndx;

    return n;
}


/* SBO2 of the valence angle term (2020 paper, Eq. 5): 0 for SBO <= 0,
 * 2 * (10 t^3 - 15 t^4 + 6 t^5) with t = SBO / 2 for 0 < SBO < 2, 2 for SBO >= 2
 * (limits 0 and 2 as in Furman's Fortran, iSBO2 = 1; with the limits -0.2 and 2.2
 * quoted under Fig. 1 of the paper the function would jump by 0.01 at 0 and 2).
 * Returns SBO2, d SBO2 / d SBO in dSBO2. */
static inline GPU_HOST_DEVICE real Smooth_SBO2( real SBO, real * const dSBO2 )
{
    real t, u;

    if ( SBO <= 0.0 )
    {
        *dSBO2 = 0.0;
        return 0.0;
    }
    else if ( SBO >= 2.0 )
    {
        *dSBO2 = 0.0;
        return 2.0;
    }

    t = 0.5 * SBO;
    u = 1.0 - t;
    *dSBO2 = 30.0 * t * t * u * u;

    return 2.0 * t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
}


/* factor that makes the printed polarization energy consistent with the forces
 * (see the header comment) */
#define SMOOTH_EPOL_SCALE (C_ELE / (EV_to_KCALpMOL * KCALpMOL_to_EV))


#endif

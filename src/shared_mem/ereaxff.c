/*----------------------------------------------------------------------
  SerialReax - Reax Force Field Simulator

  Copyright (2010) Purdue University
  Hasan Metin Aktulga, haktulga@cs.purdue.edu
  Joseph Fogarty, jcfogart@mail.usf.edu
  Sagar Pandit, pandit@usf.edu
  Ananth Y Grama, ayg@cs.purdue.edu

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

/* eReaxFF: ReaxFF with explicit electrons and holes
 *
 *   M. M. Islam, G. Kolesov, T. Verstraelen, E. Kaxiras, A. C. T. van Duin,
 *   "eReaxFF: A Pseudoclassical Treatment of Explicit Electrons within
 *   Reactive Force Field Simulations", J. Chem. Theory Comput. 12 (2016) 3463
 *
 * An electron (element El) or a hole (element Ho) is a particle without bonds.
 * It takes part in the van der Waals and Coulomb interactions like an atom, and
 *
 *  - atom i holds the share exp(-p_el_share_i r_ik^2) of electron (hole) k.
 *    The sums of these shares change the valency and the number of valence
 *    electrons of atom i in the lone pair energy and in the over- and
 *    undercoordination energy (eReaxFF_Atom_Energy);
 *
 *  - electrons and holes interact with the cores of the atoms, and electrons
 *    with each other, as Gaussian charges (eReaxFF_Electron_Energy).
 *
 * The energies of the atoms depend on the position of electrons only through
 * the sums of the shares. The kernel for the atoms stores the derivatives with
 * respect to these sums (CdEl, CdHo), and one pass over the atom-electron pairs
 * turns them into forces (as CdDelta does for the bond orders). */

#include "ereaxff.h"

#include "bond_orders.h"
#include "ffield.h"
#include "init_md.h"
#include "list.h"
#include "vector.h"


/* a share below exp(-SHARE_EXP_MAX) = 1e-12 is left out */
#define SHARE_EXP_MAX (27.631021)


/* Parameters which the force field file does not contain
 *
 * core_charge: charge of the core seen by electrons and holes
 * valency_e, valency_h: change of the valency by one electron / hole
 * lp_e, lp_h: change of the number of valence electrons by one electron / hole
 * valency_max: value above which additional electrons decrease the valency
 *   (2 * valency_max - valency), 0.0 if there is no such value */
typedef struct
{
    const char *name;
    real core_charge;
    real valency_e;
    real valency_h;
    real lp_e;
    real lp_h;
    real valency_max;
} ereaxff_element;


static const ereaxff_element elements[] =
{
    { "C",   6.0, -1.0, -1.0, 1.0, -1.0, 0.0 },
    { "H",   1.0, -1.0, -1.0, 1.0, -1.0, 0.0 },
    { "O",   8.0, -1.0,  1.0, 1.0, -1.0, 0.0 },
    { "N",   7.0, -1.0,  1.0, 1.0, -1.0, 0.0 },
    { "F",   9.0, -1.0,  1.0, 1.0, -1.0, 0.0 },
    { "P",  15.0,  1.0,  1.0, 1.0, -1.0, 0.0 },
    { "B",   5.0,  1.0, -1.0, 1.0, -1.0, 4.0 },
    { "LI",  1.0,  1.0, -1.0, 1.0, -1.0, 1.0 },
    { "AL",  5.0, -1.0,  1.0, 1.0, -1.0, 0.0 },
    { "OS",  5.0, -1.0,  1.0, 1.0, -1.0, 0.0 },
    { "LV",  3.0,  1.0,  0.0, 1.0,  0.0, 0.0 },
    { "AV",  3.0,  1.0,  0.0, 1.0,  0.0, 0.0 },
    { "AG",  3.0,  0.0,  0.0, 0.0,  0.0, 0.0 },
    /* dummy atom */
    { "X",   0.0,  0.0,  0.0, 0.0,  0.0, 0.0 },
};


/* Set the parameters which the force field file does not contain
 *
 * NOTE: must be called after the force field and control files are parsed
 */
void Set_eReaxFF_Parameters( reax_system * const system,
        control_params const * const control )
{
    uint32_t i, j;
    single_body_parameters *sbp;

    for ( i = 0; i < system->reax_param.num_atom_types; ++i ) {
        sbp = &system->reax_param.sbp[i];

        sbp->el_particle = ATOM_P;
        sbp->el_is_valid = FALSE;
        sbp->el_core_charge = 0.0;
        sbp->el_valency_e = 0.0;
        sbp->el_valency_h = 0.0;
        sbp->el_lp_e = 0.0;
        sbp->el_lp_h = 0.0;
        sbp->el_valency_max = 0.0;

        if ( control->ereaxff == TRUE ) {
            /* names are in upper case, see Read_Force_Field */
            if ( strncmp( sbp->name, "EL", sizeof(sbp->name) ) == 0 ) {
                sbp->el_particle = ELECTRON_P;
                sbp->el_is_valid = TRUE;
            } else if ( strncmp( sbp->name, "HO", sizeof(sbp->name) ) == 0 ) {
                sbp->el_particle = HOLE_P;
                sbp->el_is_valid = TRUE;
            } else {
                for ( j = 0; j < sizeof(elements) / sizeof(elements[0]); ++j ) {
                    if ( strncmp( sbp->name, elements[j].name, sizeof(sbp->name) ) == 0 ) {
                        sbp->el_is_valid = TRUE;
                        sbp->el_core_charge = elements[j].core_charge;
                        sbp->el_valency_e = elements[j].valency_e;
                        sbp->el_valency_h = elements[j].valency_h;
                        sbp->el_lp_e = elements[j].lp_e;
                        sbp->el_lp_h = elements[j].lp_h;
                        sbp->el_valency_max = elements[j].valency_max;
                        break;
                    }
                }
            }
        }
    }

    if ( control->ereaxff == TRUE ) {
#if defined(QMMM)
        fprintf( stderr, "[ERROR] eReaxFF is not supported in QM/MM builds. Terminating...\n" );
        exit( INVALID_INPUT );
#endif

        if ( system->reax_param.gp.n_global < 38 || system->reax_param.gp.l[37] <= 0.0
                || system->reax_param.gp.l[37] > control->nonb_cut ) {
            fprintf( stderr, "[ERROR] eReaxFF needs a force field file with the electron taper radius\n"
                    "  [INFO] (general parameter 38, positive and not above the upper taper radius)."
                    " Terminating...\n" );
            exit( INVALID_INPUT );
        }
    }
}


/* Check the particles of the system against the force field variant
 *
 * NOTE: must be called after the geometry is set
 */
void Check_eReaxFF_System( reax_system const * const system,
        control_params const * const control )
{
    uint32_t i;
    single_body_parameters const *sbp;

    for ( i = 0; i < system->N; ++i ) {
        sbp = &system->reax_param.sbp[ system->atoms[i].type ];

        if ( control->ereaxff == FALSE ) {
            if ( strncmp( sbp->name, "EL", sizeof(sbp->name) ) == 0 ) {
                fprintf( stderr, "[ERROR] the system contains electrons (element El),"
                        " which need eReaxFF (keyword ereaxff 1). Terminating...\n" );
                exit( INVALID_INPUT );
            }
        } else if ( sbp->el_is_valid == FALSE ) {
            fprintf( stderr, "[ERROR] eReaxFF: no core charge and valency change for element %s\n"
                    "  [INFO] (add the element to the table in ereaxff.c). Terminating...\n",
                    sbp->name );
            exit( INVALID_INPUT );
        }
    }
}


/* Initialize the taper function for the interaction with electrons and holes */
void Init_eReaxFF_Taper( reax_system const * const system,
        static_storage * const workspace )
{
    Set_Taper_Coefficients( system->reax_param.gp.l[11], system->reax_param.gp.l[37],
            workspace->el_tap_coef, workspace->el_dtap_coef );
}


/* For a pair with one atom and one electron (hole), compute the share
 * of the electron (hole) on the atom
 *
 * i, j: particles of the pair
 * r_ij: distance
 * atom, part: atom and electron (hole) of the pair
 * share: share of the electron (hole) on the atom
 *
 * returns: TRUE if the atom holds a share, FALSE otherwise */
static inline bool Electron_Share( reax_system const * const system,
        uint32_t i, uint32_t j, real r_ij, uint32_t * const atom,
        uint32_t * const part, real * const share )
{
    bool ret;
    real a;
    single_body_parameters const *sbp_i, *sbp_j;

    ret = FALSE;
    sbp_i = &system->reax_param.sbp[ system->atoms[i].type ];
    sbp_j = &system->reax_param.sbp[ system->atoms[j].type ];

    if ( (sbp_i->el_particle == ATOM_P) != (sbp_j->el_particle == ATOM_P) ) {
        if ( sbp_i->el_particle == ATOM_P ) {
            *atom = i;
            *part = j;
            a = sbp_i->p_el_share;
        } else {
            *atom = j;
            *part = i;
            a = sbp_j->p_el_share;
        }

        if ( a > 0.0 && a * SQR( r_ij ) < SHARE_EXP_MAX ) {
            *share = EXP( -1.0 * a * SQR( r_ij ) );
            ret = TRUE;
        }
    }

    return ret;
}


/* Sum up the shares of electrons and holes for every atom */
static void Compute_Electron_Shares( reax_system const * const system,
        control_params const * const control, static_storage * const workspace,
        reax_list ** const lists )
{
    uint32_t i;
    reax_list *far_nbrs;

    far_nbrs = lists[FAR_NBRS];

#if defined(_OPENMP)
    #pragma omp parallel default(shared)
#endif
    {
        uint32_t j, pj, atom, part;
        real share;
        real *sum;
        far_neighbor_data *nbr_pj;

#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for ( i = 0; i < system->N; ++i ) {
            workspace->el_share[i] = 0.0;
            workspace->ho_share[i] = 0.0;
        }

#if defined(_OPENMP)
        #pragma omp for schedule(guided)
#endif
        for ( i = 0; i < system->N; ++i ) {
            for ( pj = Start_Index(i, far_nbrs); pj < End_Index(i, far_nbrs); ++pj ) {
                nbr_pj = &far_nbrs->far_nbr_list[pj];
                j = nbr_pj->nbr;

                if ( nbr_pj->d <= control->nonb_cut
                        && Electron_Share( system, i, j, nbr_pj->d,
                            &atom, &part, &share ) == TRUE ) {
                    sum = system->reax_param.sbp[ system->atoms[part].type ].el_particle
                        == ELECTRON_P ? workspace->el_share : workspace->ho_share;
#if defined(_OPENMP)
                    #pragma omp atomic
#endif
                    sum[atom] += share;
                }
            }
        }
    }
}


/* Compute lone pair, over- and undercoordination energies
 * with valencies changed by electrons and holes
 *
 * Differences to Atom_Energy, besides the electrons and holes:
 *  - the exponent in the lone pair energy is general parameter 14 (not 75)
 *  - lone pairs of neighbors are left out for elements with a mass
 *    above 31 (not 21) in the over- and undercoordination energies
 *  - no undercoordination energy for elements with negative p_ovun5
 *  - the C2 correction counts a C-C bond once for each of its atoms */
void eReaxFF_Atom_Energy( reax_system *system, control_params *control,
        simulation_data *data, static_storage *workspace, reax_list **lists,
        output_controls *out_control )
{
    real e_lp, e_ov, e_un;
    real p_lp1, p_lp3, p_lp4;
    real p_ovun3, p_ovun4, p_ovun6, p_ovun7, p_ovun8;
    /* corrected valency and its derivatives */
    real *val, *dval_e;
    /* lone pair deviation and its derivative with respect to the total bond order */
    real *dlp, *ddlp;
    /* deviation from the corrected valency, with damping by electrons */
    real *dov;
    /* damping factor, and (sum of p_el_ovun * BO) / (total bond order) */
    real *damp, *sum_damp;
    /* derivatives of the energy with respect to dlp, dov, and val */
    real *Cdlp, *Cdov, *Cval;
    real *buffer;
    reax_list *bonds;

    Compute_Electron_Shares( system, control, workspace, lists );

    bonds = lists[BONDS];
    p_lp1 = system->reax_param.gp.l[15];
    p_lp3 = system->reax_param.gp.l[5];
    p_lp4 = system->reax_param.gp.l[13];
    p_ovun3 = system->reax_param.gp.l[32];
    p_ovun4 = system->reax_param.gp.l[31];
    p_ovun6 = system->reax_param.gp.l[6];
    p_ovun7 = system->reax_param.gp.l[8];
    p_ovun8 = system->reax_param.gp.l[9];
    e_lp = 0.0;
    e_ov = 0.0;
    e_un = 0.0;

    buffer = workspace->el_buffer;
    val = &buffer[0];
    dval_e = &buffer[system->N];
    dlp = &buffer[2 * system->N];
    ddlp = &buffer[3 * system->N];
    dov = &buffer[4 * system->N];
    damp = &buffer[5 * system->N];
    sum_damp = &buffer[6 * system->N];
    Cdlp = &buffer[7 * system->N];
    Cdov = &buffer[8 * system->N];
    Cval = &buffer[9 * system->N];

#if defined(_OPENMP)
    #pragma omp parallel default(shared) reduction(+: e_lp, e_ov, e_un)
#endif
    {
        uint32_t i, j, pj, type_i, type_j;
        real val_e, vlpex, explp1, bo_i, dfvl;
        real expvd2, inv_expvd2, Di, vov3, deahu2dbo, deahu2dsbo;
        real sum_ovun1, sum_ovun2, exp_ovun1, inv_exp_ovun1, vov1;
        real exp_ovun2, inv_exp_ovun2, DlpVi;
        real exp_ovun2n, exp_ovun6, exp_ovun8, inv_exp_ovun2n, inv_exp_ovun8, e_unh;
        real CEover1, CEvov1, CEsum2;
        real CEval, CEval_e, CEn, CEsum_damp;
        single_body_parameters *sbp_i;
        two_body_parameters *twbp;
        bond_order_data *bo_ij;

        /* quantities per atom, and the lone pair energy */
#if defined(_OPENMP)
        #pragma omp for schedule(guided)
#endif
        for ( i = 0; i < system->N; ++i ) {
            type_i = system->atoms[i].type;
            sbp_i = &system->reax_param.sbp[ type_i ];
            bo_i = workspace->total_bond_order[i];

            /* valency and number of valence electrons with electrons and holes */
            val[i] = sbp_i->valency + sbp_i->el_valency_e * workspace->el_share[i];
            dval_e[i] = sbp_i->el_valency_e;
            if ( sbp_i->el_valency_max > 0.0 && val[i] > sbp_i->el_valency_max ) {
                val[i] = 2.0 * sbp_i->el_valency_max - val[i];
                dval_e[i] = -1.0 * sbp_i->el_valency_e;
            }
            val[i] += sbp_i->el_valency_h * workspace->ho_share[i];
            val_e = sbp_i->valency_e + sbp_i->el_lp_e * workspace->el_share[i]
                + sbp_i->el_lp_h * workspace->ho_share[i];

            /* deviation of the number of lone pairs from its optimum */
            vlpex = (bo_i - val_e) - 2.0 * (int32_t) ((bo_i - val_e) / 2.0);
            explp1 = EXP( -1.0 * p_lp1 * SQR(2.0 + vlpex) );
            dlp[i] = 0.5 * (val_e - val[i])
                - (explp1 - (int32_t) ((bo_i - val_e) / 2.0));
            ddlp[i] = 2.0 * p_lp1 * (2.0 + vlpex) * explp1;

            /* damping of the deviation from the valency */
            sum_damp[i] = 0.0;
            if ( bo_i > 0.0 ) {
                for ( pj = Start_Index(i, bonds); pj < End_Index(i, bonds); ++pj ) {
                    type_j = system->atoms[ bonds->bond_list[pj].nbr ].type;
                    sum_damp[i] += system->reax_param.tbp[IDX_TBP(type_i, type_j,
                            system->reax_param.num_atom_types)].p_el_ovun
                        * bonds->bond_list[pj].bo_data.BO;
                }
                sum_damp[i] /= bo_i;
            }
            damp[i] = EXP( -1.0 * sbp_i->p_el_ovun * sum_damp[i]
                    * (workspace->el_share[i] + workspace->ho_share[i]) );
            dov[i] = damp[i] * (bo_i - val[i]);

            /* lone pair energy */
            expvd2 = EXP( -1.0 * p_lp4 * dlp[i] );
            inv_expvd2 = 1.0 / (1.0 + expvd2);

            e_lp += sbp_i->p_lp2 * dlp[i] * inv_expvd2;

            Cdlp[i] = sbp_i->p_lp2 * inv_expvd2
                + p_lp4 * sbp_i->p_lp2 * dlp[i] * expvd2 * SQR(inv_expvd2);
            Cdov[i] = 0.0;
            Cval[i] = 0.0;

            /* correction for C2 */
            if ( p_lp3 > 0.001 && strncmp( sbp_i->name, "C", sizeof(sbp_i->name) ) == 0 ) {
                Di = workspace->Delta[i];

                for ( pj = Start_Index(i, bonds); pj < End_Index(i, bonds); ++pj ) {
                    type_j = system->atoms[ bonds->bond_list[pj].nbr ].type;

                    if ( type_j == type_i ) {
                        bo_ij = &bonds->bond_list[pj].bo_data;
                        vov3 = bo_ij->BO - Di - 0.04 * FOURTH( Di );

                        if ( vov3 > 3.0 ) {
                            e_lp += p_lp3 * SQR(vov3 - 3.0);

                            deahu2dbo = 2.0 * p_lp3 * (vov3 - 3.0);
                            deahu2dsbo = 2.0 * p_lp3 * (vov3 - 3.0)
                                * (-1.0 - 0.16 * CUBE( Di ));

                            bo_ij->Cdbo += deahu2dbo;
                            workspace->CdDelta[i] += deahu2dsbo;
                        }
                    }
                }
            }
        }

        /* over- and undercoordination energies */
#if defined(_OPENMP)
        #pragma omp for schedule(guided)
#endif
        for ( i = 0; i < system->N; ++i ) {
            type_i = system->atoms[i].type;
            sbp_i = &system->reax_param.sbp[ type_i ];

            /* only for elements of the first rows */
            dfvl = sbp_i->mass > 31.0 ? 0.0 : 1.0;

            sum_ovun1 = 0.0;
            sum_ovun2 = 0.0;
            for ( pj = Start_Index(i, bonds); pj < End_Index(i, bonds); ++pj ) {
                j = bonds->bond_list[pj].nbr;
                type_j = system->atoms[j].type;
                bo_ij = &bonds->bond_list[pj].bo_data;
                twbp = &system->reax_param.tbp[IDX_TBP(type_i, type_j,
                        system->reax_param.num_atom_types)];

                sum_ovun1 += twbp->p_ovun1 * twbp->De_s * bo_ij->BO;
                sum_ovun2 += (dov[j] - (system->reax_param.sbp[ type_j ].mass > 31.0
                            ? 0.0 : dfvl * dlp[j])) * (bo_ij->BO_pi + bo_ij->BO_pi2);
            }

            exp_ovun1 = p_ovun3 * EXP( p_ovun4 * sum_ovun2 );
            inv_exp_ovun1 = 1.0 / (1.0 + exp_ovun1);
            vov1 = dov[i] - dfvl * dlp[i] * inv_exp_ovun1;

            /* overcoordination */
            exp_ovun2 = EXP( sbp_i->p_ovun2 * vov1 );
            inv_exp_ovun2 = 1.0 / (1.0 + exp_ovun2);
            DlpVi = 1.0 / (vov1 + val[i] + 1.0e-8);
            CEover1 = vov1 * DlpVi * inv_exp_ovun2;

            e_ov += sum_ovun1 * CEover1;

            CEvov1 = sum_ovun1 * DlpVi * inv_exp_ovun2
                * (1.0 - vov1 * (DlpVi + sbp_i->p_ovun2 * exp_ovun2 * inv_exp_ovun2));
            CEsum2 = 0.0;
            CEval = -1.0 * sum_ovun1 * CEover1 * DlpVi;

            /* undercoordination */
            if ( sbp_i->p_ovun5 >= 0.0 ) {
                exp_ovun2n = 1.0 / exp_ovun2;
                exp_ovun6 = EXP( p_ovun6 * vov1 );
                exp_ovun8 = p_ovun7 * EXP( p_ovun8 * sum_ovun2 );
                inv_exp_ovun2n = 1.0 / (1.0 + exp_ovun2n);
                inv_exp_ovun8 = 1.0 / (1.0 + exp_ovun8);

                e_unh = -1.0 * sbp_i->p_ovun5 * (1.0 - exp_ovun6)
                    * inv_exp_ovun2n * inv_exp_ovun8;
                e_un += e_unh;

                CEvov1 += inv_exp_ovun2n * (sbp_i->p_ovun5 * p_ovun6 * exp_ovun6 * inv_exp_ovun8
                        + sbp_i->p_ovun2 * e_unh * exp_ovun2n);
                CEsum2 -= e_unh * p_ovun8 * exp_ovun8 * inv_exp_ovun8;
            }

            CEsum2 += CEvov1 * dfvl * dlp[i] * p_ovun4 * exp_ovun1 * SQR(inv_exp_ovun1);

            /* derivatives with respect to the quantities of atom i ... */
#if defined(_OPENMP)
            #pragma omp atomic
#endif
            Cdov[i] += CEvov1;
#if defined(_OPENMP)
            #pragma omp atomic
#endif
            Cdlp[i] -= CEvov1 * dfvl * inv_exp_ovun1;
            Cval[i] = CEval;

            /* ... of its neighbors, and with respect to the bond orders */
            for ( pj = Start_Index(i, bonds); pj < End_Index(i, bonds); ++pj ) {
                j = bonds->bond_list[pj].nbr;
                type_j = system->atoms[j].type;
                bo_ij = &bonds->bond_list[pj].bo_data;
                twbp = &system->reax_param.tbp[IDX_TBP(type_i, type_j,
                        system->reax_param.num_atom_types)];

                bo_ij->Cdbo += CEover1 * twbp->p_ovun1 * twbp->De_s;
#if defined(_OPENMP)
                #pragma omp atomic
#endif
                Cdov[j] += CEsum2 * (bo_ij->BO_pi + bo_ij->BO_pi2);
                bo_ij->Cdbopi += CEsum2 * dov[j];
                bo_ij->Cdbopi2 += CEsum2 * dov[j];

                if ( system->reax_param.sbp[ type_j ].mass <= 31.0 ) {
#if defined(_OPENMP)
                    #pragma omp atomic
#endif
                    Cdlp[j] -= CEsum2 * dfvl * (bo_ij->BO_pi + bo_ij->BO_pi2);
                    bo_ij->Cdbopi -= CEsum2 * dfvl * dlp[j];
                    bo_ij->Cdbopi2 -= CEsum2 * dfvl * dlp[j];
                }
            }
        }

        /* derivatives with respect to the total bond orders,
         * the bond orders in the damping factor, and the electron (hole) shares */
#if defined(_OPENMP)
        #pragma omp for schedule(guided)
#endif
        for ( i = 0; i < system->N; ++i ) {
            type_i = system->atoms[i].type;
            sbp_i = &system->reax_param.sbp[ type_i ];
            bo_i = workspace->total_bond_order[i];

            CEn = -1.0 * Cdov[i] * dov[i] * sbp_i->p_el_ovun;
            CEsum_damp = CEn * (workspace->el_share[i] + workspace->ho_share[i]);
            CEn *= sum_damp[i];
            CEval = Cval[i] - Cdov[i] * damp[i] - 0.5 * Cdlp[i];
            CEval_e = Cdlp[i] * (0.5 - ddlp[i]);

            workspace->CdDelta[i] += Cdov[i] * damp[i] + Cdlp[i] * ddlp[i];

            if ( bo_i > 0.0 && CEsum_damp != 0.0 ) {
                workspace->CdDelta[i] -= CEsum_damp * sum_damp[i] / bo_i;

                for ( pj = Start_Index(i, bonds); pj < End_Index(i, bonds); ++pj ) {
                    type_j = system->atoms[ bonds->bond_list[pj].nbr ].type;
                    bonds->bond_list[pj].bo_data.Cdbo += CEsum_damp
                        * system->reax_param.tbp[IDX_TBP(type_i, type_j,
                                system->reax_param.num_atom_types)].p_el_ovun / bo_i;
                }
            }

            workspace->CdEl[i] = CEval * dval_e[i] + CEval_e * sbp_i->el_lp_e + CEn;
            workspace->CdHo[i] = CEval * sbp_i->el_valency_h + CEval_e * sbp_i->el_lp_h + CEn;
        }
    }

    data->E_Lp = e_lp;
    data->E_Ov = e_ov;
    data->E_Un = e_un;
}


/* Compute the energy between electrons (holes) and the cores of the atoms and
 * between electrons, and the forces from this energy and from the shares
 * (the energy of the shares is part of eReaxFF_Atom_Energy)
 *
 * NOTE: must be called after eReaxFF_Atom_Energy */
void eReaxFF_Electron_Energy( reax_system *system, control_params *control,
        simulation_data *data, static_storage *workspace,
        reax_list **lists, output_controls *out_control )
{
    uint32_t i;
    real e_el, r_cut;
    reax_list *far_nbrs;

    far_nbrs = lists[FAR_NBRS];
    r_cut = system->reax_param.gp.l[37];
    e_el = 0.0;

#if defined(_OPENMP)
    #pragma omp parallel default(shared) reduction(+: e_el)
#endif
    {
        uint32_t j, k, pj, atom, part;
        real self_coef, r_ij, share, CEel, coef, a, e_base, de_base, tap, dtap;
        rvec force, x_i, x_j;
        rtensor press;
        single_body_parameters *sbp_i, *sbp_j, *sbp_a;
        far_neighbor_data *nbr_pj;
#if defined(_OPENMP)
        int32_t tid;

        tid = omp_get_thread_num( );
#endif

#if defined(_OPENMP)
        #pragma omp for schedule(guided)
#endif
        for ( i = 0; i < system->N; ++i ) {
            sbp_i = &system->reax_param.sbp[ system->atoms[i].type ];

            if ( control->ensemble == sNPT || control->ensemble == iNPT
                    || control->ensemble == aNPT || control->compute_pressure == TRUE ) {
                rvec_iMultiply( x_i, system->atoms[i].rel_map, system->box.box_norms );
                rvec_Add( x_i, system->atoms[i].x );
            }

            for ( pj = Start_Index(i, far_nbrs); pj < End_Index(i, far_nbrs); ++pj ) {
                nbr_pj = &far_nbrs->far_nbr_list[pj];
                j = nbr_pj->nbr;
                sbp_j = &system->reax_param.sbp[ system->atoms[j].type ];
                r_ij = nbr_pj->d;

                if ( r_ij > control->nonb_cut
                        || (sbp_i->el_particle == ATOM_P && sbp_j->el_particle == ATOM_P) ) {
                    continue;
                }

                CEel = 0.0;

                /* electron or hole on an atom: forces from the share */
                if ( Electron_Share( system, i, j, r_ij, &atom, &part, &share ) == TRUE ) {
                    CEel += (system->reax_param.sbp[ system->atoms[part].type ].el_particle
                            == ELECTRON_P ? workspace->CdEl[atom] : workspace->CdHo[atom])
                        * -2.0 * system->reax_param.sbp[ system->atoms[atom].type ].p_el_share
                        * r_ij * share;
                }

                if ( r_ij <= r_cut ) {
                    /* coef: prefactor, a: square root of the Gaussian exponent */
                    if ( sbp_i->el_particle == ATOM_P || sbp_j->el_particle == ATOM_P ) {
                        sbp_a = sbp_i->el_particle == ATOM_P ? sbp_i : sbp_j;
                        coef = -1.0 * C_ELE * sbp_a->p_el_beta * sbp_a->el_core_charge;
                        a = SQRT( 2.0 * sbp_a->p_el_alpha );
                    } else if ( sbp_i->el_particle == ELECTRON_P
                            && sbp_j->el_particle == ELECTRON_P ) {
                        coef = C_ELE * sbp_i->p_el_beta;
                        a = SQRT( sbp_i->p_el_alpha );
                    } else {
                        /* no such term between holes, and between electrons and holes */
                        coef = 0.0;
                        a = 0.0;
                    }

                    if ( coef != 0.0 ) {
                        self_coef = (i == j) ? 0.5 : 1.0;

                        tap = workspace->el_tap_coef[7];
                        for ( k = 7; k > 0; --k ) {
                            tap = tap * r_ij + workspace->el_tap_coef[k - 1];
                        }
                        dtap = workspace->el_dtap_coef[6];
                        for ( k = 6; k > 0; --k ) {
                            dtap = dtap * r_ij + workspace->el_dtap_coef[k - 1];
                        }

                        e_base = coef * erf( a * r_ij ) / r_ij;
                        de_base = (coef * 2.0 * a / SQRT( PI ) * EXP( -1.0 * SQR( a * r_ij ) )
                                - e_base) / r_ij;

                        e_el += self_coef * e_base * tap;
                        CEel += self_coef * (de_base * tap + e_base * dtap);
                    }
                }

                if ( CEel != 0.0 ) {
                    rvec_Scale( force, -1.0 * CEel / r_ij, nbr_pj->dvec );
#if !defined(_OPENMP)
                    rvec_Add( system->atoms[i].f, force );
                    rvec_ScaledAdd( system->atoms[j].f, -1.0, force );
#else
                    rvec_Add( workspace->f_local[tid * system->N + i], force );
                    rvec_ScaledAdd( workspace->f_local[tid * system->N + j], -1.0, force );
#endif

                    if ( control->ensemble == sNPT || control->ensemble == iNPT
                            || control->ensemble == aNPT || control->compute_pressure == TRUE ) {
                        /* for pressure coupling, terms not related to bond order
                         * derivatives are added directly into pressure vector/tensor */
                        rvec_OuterProduct( press, force, x_i );
#if !defined(_OPENMP)
                        rtensor_Add( data->press, press );
#else
                        rtensor_Add( data->press_local[tid], press );
#endif

                        rvec_Sum( x_j, x_i, nbr_pj->dvec );
                        rvec_Scale( force, -1.0, force );
                        rvec_OuterProduct( press, force, x_j );
#if !defined(_OPENMP)
                        rtensor_Add( data->press, press );
#else
                        rtensor_Add( data->press_local[tid], press );
#endif
                    }
                }
            }
        }
    }

    data->E_Elec = e_el;
}

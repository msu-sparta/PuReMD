/*----------------------------------------------------------------------
  PuReMD - Purdue ReaxFF Molecular Dynamics Program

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

/* eReaxFF: ReaxFF with explicit electrons and holes (host part: parameters and checks;
 * the energies and forces are computed in cuda/gpu_ereaxff.cu)
 *
 *   M. M. Islam, G. Kolesov, T. Verstraelen, E. Kaxiras, A. C. T. van Duin,
 *   "eReaxFF: A Pseudoclassical Treatment of Explicit Electrons within
 *   Reactive Force Field Simulations", J. Chem. Theory Comput. 12 (2016) 3463 */

#if (defined(HAVE_CONFIG_H) && !defined(__CONFIG_H_))
  #define __CONFIG_H_
  #include "../common/include/config.h"
#endif

#include "ereaxff.h"

#include "comm_tools.h"
#include "smooth.h"


/* Parameters which the force field file does not contain
 * (same table as in shared_mem/ereaxff.c)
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
 * NOTE: must be called after the force field and control files are parsed, on all ranks
 */
void Set_eReaxFF_Parameters( reax_system * const system,
        control_params const * const control )
{
    int i;
    size_t j;
    single_body_parameters *sbp;

    for ( i = 0; i < system->reax_param.num_atom_types; ++i )
    {
        sbp = &system->reax_param.sbp[i];

        sbp->el_particle = ATOM_P;
        sbp->el_is_valid = FALSE;
        sbp->el_core_charge = 0.0;
        sbp->el_valency_e = 0.0;
        sbp->el_valency_h = 0.0;
        sbp->el_lp_e = 0.0;
        sbp->el_lp_h = 0.0;
        sbp->el_valency_max = 0.0;

        if ( control->ereaxff == TRUE )
        {
            /* names are in upper case, see Read_Force_Field_File */
            if ( strncmp( sbp->name, "EL", sizeof(sbp->name) ) == 0 )
            {
                sbp->el_particle = ELECTRON_P;
                sbp->el_is_valid = TRUE;
            }
            else if ( strncmp( sbp->name, "HO", sizeof(sbp->name) ) == 0 )
            {
                sbp->el_particle = HOLE_P;
                sbp->el_is_valid = TRUE;
            }
            else
            {
                for ( j = 0; j < sizeof(elements) / sizeof(elements[0]); ++j )
                {
                    if ( strncmp( sbp->name, elements[j].name, sizeof(sbp->name) ) == 0 )
                    {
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

    if ( control->ereaxff == TRUE )
    {
        if ( system->reax_param.gp.n_global < 38 || system->reax_param.gp.l[37] <= 0.0
                || system->reax_param.gp.l[37] > control->nonb_cut )
        {
            Input_Error( system->my_rank, "eReaxFF needs a force field file with the electron taper"
                    " radius (general parameter 38, positive and not above the upper taper radius)" );
        }

        if ( control->reaxff_smooth >= REAXFF_SMOOTH_TAPER_2020 )
        {
            Input_Error( system->my_rank, "eReaxFF is implemented for reaxff_smooth 0 and 1 only" );
        }
    }
}


/* Charge of an electron or a hole (0.0 for atoms) */
real Particle_Charge( reax_system const * const system,
        control_params const * const control, int type )
{
    real ret;

    ret = 0.0;
    if ( control->ereaxff == TRUE )
    {
        switch ( system->reax_param.sbp[type].el_particle )
        {
            case ELECTRON_P:
                ret = -1.0;
                break;
            case HOLE_P:
                ret = 1.0;
                break;
            default:
                break;
        }
    }

    return ret;
}


/* Check the particles of the system against the force field variant
 * and the charge method
 *
 * NOTE: must be called after the geometry is set, on all ranks
 */
void Check_eReaxFF_System( reax_system const * const system,
        control_params const * const control )
{
    int i, ret, type;
    int flags[3], all[3];
    single_body_parameters const *sbp;

    /* electrons without eReaxFF, type (+ 1) of an element without parameters,
     * and electrons or holes in the system */
    flags[0] = 0;
    flags[1] = 0;
    flags[2] = 0;

    for ( i = 0; i < system->n; ++i )
    {
        type = system->my_atoms[i].type;
        sbp = &system->reax_param.sbp[type];

        if ( control->ereaxff == FALSE )
        {
            if ( strncmp( sbp->name, "EL", sizeof(sbp->name) ) == 0 )
            {
                flags[0] = 1;
            }
        }
        else if ( sbp->el_is_valid == FALSE )
        {
            flags[1] = type + 1;
        }
        else if ( sbp->el_particle != ATOM_P )
        {
            flags[2] = 1;
        }
    }

    ret = MPI_Allreduce( flags, all, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    if ( all[0] > 0 )
    {
        Input_Error( system->my_rank, "the system contains electrons (element El),"
                " which need eReaxFF (keyword ereaxff 1)" );
    }

    if ( all[1] > 0 )
    {
        Input_Error( system->my_rank, "eReaxFF: no core charge and valency change for element %s"
                " (add the element to the table in ereaxff.c)",
                system->reax_param.sbp[all[1] - 1].name );
    }

    if ( all[2] > 0 && control->charge_method != ACKS2_CM
            && control->charge_method != FIXED_CM )
    {
        Input_Error( system->my_rank, "eReaxFF: the charges of electrons and holes are constant,"
                " which needs charge_method 2 (ACKS2) or 3 (fixed charges)" );
    }
}

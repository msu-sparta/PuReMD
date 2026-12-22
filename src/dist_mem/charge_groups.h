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

#ifndef __CHARGE_GROUPS_H_
#define __CHARGE_GROUPS_H_

#include "reax_types.h"


#ifdef __cplusplus
extern "C" {
#endif

void Add_Charge_Constraint( reax_system * const, int, int, real );

int Gather_Charge_Constraints( reax_system const * const,
        control_params const * const, int ** const, real ** const );

void Set_Fixed_Charges( reax_system * const, control_params const * const );

void Init_Charge_Groups( reax_system * const, control_params const * const );

void Finalize_Charge_Groups( reax_system * const );

#ifdef __cplusplus
}
#endif


#endif

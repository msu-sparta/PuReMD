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

#ifndef __FFIELD_H_
#define __FFIELD_H_

#include "reax_types.h"


/* Indexing routines for two, three, hydrogen, and four body parameters */
#define IDX_TBP(i, j, n) (((i) * (n)) + (j))
#define IDX_THBP(i, j, k, n) (((i) * (n) * (n)) + ((j) * (n)) + (k))
#define IDX_HBP(i, j, k, n) (((i) * (n) * (n)) + ((j) * (n)) + (k))
#define IDX_FBP(i, j, k, l, n) (((i) * (n) * (n) * (n)) + ((j) * (n) * (n)) + ((k) * (n)) + (l))


void Read_Force_Field( const char * const, reax_system * const,
        reax_interaction * const );

void Set_Valency_Parameters( reax_interaction * const, bool );


#endif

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

/* eReaxFF element table, shared by the serial program (shared_mem/ereaxff.c) and
 * the distributed-memory programs (dist_mem/ereaxff.c). Include it after the
 * program's reax_types.h, which defines real. */

#ifndef __EREAXFF_ELEMENTS_H_
#define __EREAXFF_ELEMENTS_H_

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

#endif

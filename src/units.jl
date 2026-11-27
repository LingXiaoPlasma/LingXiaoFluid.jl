# Consistent physical unit systems for LingXiaoFluid.jl (delegated to LingXiaoBase)
#
# Physical SI constants are imported from PlasmaPopulations in LingXiaoFluid.jl,
# and unit systems (NormalizedUnits, MhdUnits, PlanetaryMhdUnits, to_code, to_physical)
# live in LingXiaoBase.jl.

const _MP_SI = MP_SI
const _ME_SI = ME_SI
const _E_SI = E_SI
const _KB_SI = KB_SI
const _C_SI = C_SI
const _MU0_SI = MU0_SI
const _RE_SI = 6.371e6             # Earth radius [m]

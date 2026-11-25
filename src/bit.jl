# Status bitmasks for cell_status matching FLX include/core/CellStatus.h and LingXiaoPIC.jl src/bit.jl

"""
    Bit

Status bitmask flags and bitwise helper functions for cell-centered (`cell_status`)
`iMultiFab` masks on a `FluidGrid`. Bit positions 0–9 match `LingXiaoPIC.Bit` identically so
fluid and PIC solvers can share a single grid and cell status mask.
"""
module Bit

export iLevBny_, iDomainBny_, iLevEdge_, iDomainEdge_, iNew_,
    iOwner_, iRefined_, iRefinedNeighbour_, iBody_, iBodyInterior_,
    iPicActive_, iPicBuffer_,
    set_bit, remove_bit, check_bit,
    is_lev_boundary, is_domain_boundary, is_lev_edge, is_domain_edge,
    is_new, is_owner, is_refined, is_refined_neighbour,
    is_body, is_body_interior, is_pic_active, is_pic_buffer,
    is_leaf, is_true_leaf,
    set_lev_boundary, set_domain_boundary, set_lev_edge, set_domain_edge,
    set_new, remove_new, set_owner, remove_owner,
    set_refined, set_refined_neighbour, set_body, set_body_interior,
    set_pic_active, remove_pic_active, set_pic_buffer, remove_pic_buffer

# Shared with FLEKS.Bit (positions 0..9)
const iLevBny_ = Int32(0)
const iDomainBny_ = Int32(1)
const iLevEdge_ = Int32(2)
const iDomainEdge_ = Int32(3)
const iNew_ = Int32(4)
const iOwner_ = Int32(5)
const iRefined_ = Int32(6)
const iRefinedNeighbour_ = Int32(7)
const iBody_ = Int32(8)
const iBodyInterior_ = Int32(9)

# FLX-specific flags for MHD-PIC coupling (positions 16..17)
const iPicActive_ = Int32(16)
const iPicBuffer_ = Int32(17)

@inline set_bit(status::Int32, bit::Int32)::Int32 = status | (Int32(1) << bit)
@inline remove_bit(status::Int32, bit::Int32)::Int32 = status & ~(Int32(1) << bit)
@inline check_bit(status::Int32, bit::Int32)::Bool = (status & (Int32(1) << bit)) != Int32(0)

@inline is_lev_boundary(s::Int32)::Bool = check_bit(s, iLevBny_)
@inline is_domain_boundary(s::Int32)::Bool = check_bit(s, iDomainBny_)
@inline is_lev_edge(s::Int32)::Bool = check_bit(s, iLevEdge_)
@inline is_domain_edge(s::Int32)::Bool = check_bit(s, iDomainEdge_)
@inline is_new(s::Int32)::Bool = check_bit(s, iNew_)
@inline is_owner(s::Int32)::Bool = check_bit(s, iOwner_)
@inline is_refined(s::Int32)::Bool = check_bit(s, iRefined_)
@inline is_refined_neighbour(s::Int32)::Bool = check_bit(s, iRefinedNeighbour_)
@inline is_body(s::Int32)::Bool = check_bit(s, iBody_)
@inline is_body_interior(s::Int32)::Bool = check_bit(s, iBodyInterior_)
@inline is_pic_active(s::Int32)::Bool = check_bit(s, iPicActive_)
@inline is_pic_buffer(s::Int32)::Bool = check_bit(s, iPicBuffer_)

@inline is_leaf(s::Int32)::Bool = !is_lev_boundary(s) && !is_refined(s)
@inline is_true_leaf(s::Int32)::Bool = is_leaf(s) && !is_body(s)

@inline set_lev_boundary(s::Int32)::Int32 = set_bit(s, iLevBny_)
@inline set_domain_boundary(s::Int32)::Int32 = set_bit(s, iDomainBny_)
@inline set_lev_edge(s::Int32)::Int32 = set_bit(s, iLevEdge_)
@inline set_domain_edge(s::Int32)::Int32 = set_bit(s, iDomainEdge_)
@inline set_new(s::Int32)::Int32 = set_bit(s, iNew_)
@inline remove_new(s::Int32)::Int32 = remove_bit(s, iNew_)
@inline set_owner(s::Int32)::Int32 = set_bit(s, iOwner_)
@inline remove_owner(s::Int32)::Int32 = remove_bit(s, iOwner_)
@inline set_refined(s::Int32)::Int32 = set_bit(s, iRefined_)
@inline set_refined_neighbour(s::Int32)::Int32 = set_bit(s, iRefinedNeighbour_)
@inline set_body(s::Int32)::Int32 = set_bit(s, iBody_)
@inline set_body_interior(s::Int32)::Int32 = set_bit(s, iBodyInterior_)
@inline set_pic_active(s::Int32)::Int32 = set_bit(s, iPicActive_)
@inline remove_pic_active(s::Int32)::Int32 = remove_bit(s, iPicActive_)
@inline set_pic_buffer(s::Int32)::Int32 = set_bit(s, iPicBuffer_)
@inline remove_pic_buffer(s::Int32)::Int32 = remove_bit(s, iPicBuffer_)

end # module Bit
